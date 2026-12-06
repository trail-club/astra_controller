import serial
import threading
import numpy as np
import struct
import time
import sys

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class LiftController:
    COMM_LEN = 2 + 16
    COMM_HEAD = 0x5A
    COMM_TYPE_PING = 0x00
    COMM_TYPE_PONG = 0x01
    COMM_TYPE_CTRL = 0x02
    COMM_TYPE_FEEDBACK = 0x03
    COMM_TYPE_HOME = 0x04
    COMM_TYPE_PARAM = 0x05

    # AstraLiftController with command homing (COMM_TYPE_HOME): FEEDBACK [1]
    STATE_UNHOMED = 0
    STATE_HOMING = 1
    STATE_HOMED = 2
    STATE_FAULT = 3
    STATE_NAMES = {0: "unhomed", 1: "homing", 2: "homed", 3: "fault"}
    FAULT_NAMES = {0: "none", 1: "home not found", 2: "sensor blocked away from home"}

    STEPPER_PULSE_PER_REV = 800 # pulse/rev
    RAIL_MM_PER_REV = 75 # mm/rev
    RAIL_MAX_LENGTH_MM = 1190
    STEPPER_MAX_PULSE = (RAIL_MAX_LENGTH_MM / RAIL_MM_PER_REV * STEPPER_PULSE_PER_REV) # 80000

    @staticmethod
    def to_si_unit(x):
        return x / LiftController.STEPPER_PULSE_PER_REV * LiftController.RAIL_MM_PER_REV / 1000

    @staticmethod
    def to_raw_unit(x):
        return int(x * 1000 / LiftController.RAIL_MM_PER_REV * LiftController.STEPPER_PULSE_PER_REV)

    def __init__(self, name):
        logger.info(f"Using device {name}")

        self.state_cb = None
        self.pong_cb = None

        self.ser = serial.Serial(name, 921600, timeout=None)
        # self.ser.rts = False

        self.lock = threading.Lock()

        self.last_position = None
        self.last_velocity = None
        self.last_effort = None
        self.last_time = None

        self.write_lock = threading.Lock()
        
        self.error_cb = None

        # Board status. The firmware without command homing homes at boot and
        # sends only the position, so it is reported as homed (legacy).
        self.legacy = False
        self.state = self.STATE_UNHOMED
        self.fault = 0
        self.sensor_low = False
        self.sensor_blocked = False
        self.home_trigger = 0
        self.spikes = 0
        self.longest_spike_us = 0
        self.speed_mm = None
        self.accel_mm = None
        self.feedback_count = 0
        self.param_event = threading.Event()
        self.not_homed_reported = False

        self.quit = threading.Event()

        self.t = threading.Thread(target=self.recv_thread, daemon=True)
        self.t.start()

        while self.last_position is None: # wait for init done
            time.sleep(0.1)

        # Only the command-homing firmware answers COMM_TYPE_PARAM.
        if self.set_param(0, 0) is None:
            self.legacy = True
            self.state = self.STATE_HOMED
            logger.info("No PARAM reply: firmware homes at boot (legacy protocol)")
        else:
            logger.info(f"Board state {self.state_name()}, speed {self.speed_mm} mm/s, acceleration {self.accel_mm} mm/s^2")

    def recv_thread(self):
        try:
            while not self.quit.is_set():
                data = self.ser.read(1)
                if not (data[0] == self.COMM_HEAD): # 逐步同步
                    sys.stdout.buffer.write(data)
                    sys.stdout.flush()
                    continue

                data += self.ser.read(self.COMM_LEN - 1)
                assert(len(data) == self.COMM_LEN)

                if data[1] == self.COMM_TYPE_PONG:
                    if self.pong_cb is not None:
                        self.pong_cb(struct.unpack('>xxHHHHHHxxxx', data))
                elif data[1] == self.COMM_TYPE_PARAM:
                    self.speed_mm, self.accel_mm = struct.unpack('>xxIIxxxxxxxx', data)
                    self.param_event.set()
                elif data[1] == self.COMM_TYPE_FEEDBACK:
                    raw, status, spikes, longest = struct.unpack('>xxiIII', data)
                    position = self.to_si_unit(raw)
                    this_time = time.time()
                    with self.lock:
                        if not self.legacy:
                            self.state = status & 3
                            self.sensor_low = bool(status & 4)
                            self.sensor_blocked = bool(status & 8)
                            self.fault = (status >> 4) & 15
                            self.home_trigger = struct.unpack('>h', struct.pack('>H', status >> 16))[0]
                            self.spikes = spikes
                            self.longest_spike_us = longest
                        self.feedback_count += 1
                        if self.last_time is None:
                            self.last_position = position
                            self.last_velocity = 0
                            self.last_effort = 0
                            self.last_time = this_time - 1 # in case of dividing 0
                        delta_time = this_time - self.last_time
                        velocity = (position - self.last_position) / delta_time
                        effort = (velocity - self.last_velocity) / delta_time # without bias (gravity) and mass
                        self.last_position = position
                        self.last_velocity = velocity
                        self.last_effort = effort
                        self.last_time = this_time
                        if self.state_cb is not None:
                            self.state_cb(self.last_position, self.last_velocity, self.last_effort, self.last_time)
                else:
                    # sys.stdout.buffer.write(data)
                    # sys.stdout.flush()
                    pass
        finally:
            logger.info("thread exiting")

    def get_pos(self): # 一帧可能会被用多次，但是绝对不会卡住
        with self.lock:
            return self.last_position, self.last_velocity, self.last_effort, self.last_time

    def homed(self):
        return self.state == self.STATE_HOMED

    def state_name(self):
        name = self.STATE_NAMES[self.state]
        if self.state == self.STATE_FAULT:
            name += f" ({self.FAULT_NAMES.get(self.fault, self.fault)})"
        return name

    def set_param(self, speed_mm, accel_mm, timeout=0.5):
        """Lower the board's max speed (mm/s) / acceleration (mm/s^2) until its reset; 0 keeps a value.

        Returns the values in effect, or None without a reply (legacy firmware).
        """
        for _ in range(3):
            self.param_event.clear()
            self.write(struct.pack('>BBIIxxxxxxxx', self.COMM_HEAD, self.COMM_TYPE_PARAM, int(speed_mm), int(accel_mm)))
            if self.param_event.wait(timeout):
                return self.speed_mm, self.accel_mm
        return None

    def home(self, timeout=30.0):
        """Home on the sensor (blocking). Returns (ok, message)."""
        if self.legacy:
            return False, "legacy firmware homes only at boot"
        with self.lock:
            count = self.feedback_count
        self.write(struct.pack('>BBxxxxxxxxxxxxxxxx', self.COMM_HEAD, self.COMM_TYPE_HOME))
        started = False
        end = time.time() + timeout
        while time.time() < end:
            time.sleep(0.01)
            with self.lock:
                if self.feedback_count == count:
                    continue
                count = self.feedback_count
                state = self.state
            if state == self.STATE_HOMING:
                started = True
            elif started and state == self.STATE_HOMED:
                return True, f"homed; sensor at counted {self.home_trigger} pulses ({self.to_si_unit(self.home_trigger) * 1000:+.1f} mm)"
            elif started and state == self.STATE_FAULT:
                return False, f"homing failed: {self.state_name()}"
        return False, f"homing did not finish in {timeout:.0f} s: {self.state_name()}"

    def write(self, encoded_data):
        with self.write_lock:
            self.ser.write(encoded_data)

    def set_pos(self, pos):
        if not (0 <= pos <= self.RAIL_MAX_LENGTH_MM / 1000):
            logger.error(f"Joint #{1} reach limit, min: {0}, max: {self.RAIL_MAX_LENGTH_MM / 1000}, current pos: {pos}")
            if self.error_cb is not None:
                self.error_cb(f"Joint #{1} reach limit")
        elif not self.homed():
            if not self.not_homed_reported: # once per episode, commands come at 50 Hz
                self.not_homed_reported = True
                logger.warning(f"Lift is {self.state_name()}: home it before position commands")
                if self.error_cb is not None:
                    self.error_cb(f"Lift not homed ({self.state_name()})")
        else:
            self.not_homed_reported = False
            self.write(struct.pack('>BBIxxxxxxxxxxxx', self.COMM_HEAD, self.COMM_TYPE_CTRL, self.to_raw_unit(pos)))

    def stop(self):
        if not self.quit.is_set():
            self.quit.set()
            self.ser.close()

    def __del__(self):
        self.stop()
