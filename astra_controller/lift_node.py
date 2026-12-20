import rclpy
import rclpy.node
import rclpy.qos
import rclpy.action
import rclpy.executors
import rclpy.callback_groups

import sensor_msgs.msg
import astra_controller_interfaces.msg
import std_msgs.msg
import std_srvs.srv
import diagnostic_msgs.msg

from .lift_controller import LiftController

def main(args=None):
    rclpy.init(args=args)

    node = rclpy.node.Node('lift_node')

    logger = node.get_logger()

    node.declare_parameter('device', '/dev/tty_puppet_lift_right')
    node.declare_parameter('joint_names', [ "joint_r1" ])
    # AstraLiftController with command homing: it does not home at boot and
    # ignores position commands until homed (the `home` service).
    node.declare_parameter('home_on_start', False)
    # Lower the board's max speed (mm/s) / acceleration (mm/s^2); 0 keeps the
    # firmware's 300 / 100.
    node.declare_parameter('speed_mm_s', 0)
    node.declare_parameter('accel_mm_s2', 0)

    device = node.get_parameter('device').value
    joint_names = node.get_parameter('joint_names').value

    assert len(joint_names) == 1

    lift_controller = LiftController(device)

    if not lift_controller.legacy:
        speed = node.get_parameter('speed_mm_s').value
        accel = node.get_parameter('accel_mm_s2').value
        if speed or accel:
            applied = lift_controller.set_param(speed, accel)
            logger.info(f"Board speed {applied[0]} mm/s, acceleration {applied[1]} mm/s^2")

    # Joint states only while homed: an unhomed position means nothing.
    joint_state_publisher = node.create_publisher(sensor_msgs.msg.JointState, "joint_states", 10)
    def cb(position, velocity, effort, this_time):
        if not lift_controller.homed():
            return
        msg = sensor_msgs.msg.JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = joint_names
        msg.position = [ float(position) ]
        msg.velocity = [ float(velocity) ]
        msg.effort = [ float(effort) ]
        joint_state_publisher.publish(msg)
    lift_controller.state_cb = cb

    error_publisher = node.create_publisher(std_msgs.msg.String, 'error', 10)
    def cb(data):
        error_publisher.publish(std_msgs.msg.String(data=data))
    lift_controller.error_cb = cb

    def cb(msg: astra_controller_interfaces.msg.JointCommand):
        assert msg.name == joint_names
        lift_controller.set_pos(msg.position_cmd[0])
    node.create_subscription(astra_controller_interfaces.msg.JointCommand, 'joint_command', cb, rclpy.qos.qos_profile_sensor_data)

    status_publisher = node.create_publisher(diagnostic_msgs.msg.DiagnosticStatus, 'status', 10)
    last_state = [ None ]
    def publish_status():
        c = lift_controller
        state = c.state_name()
        if state != last_state[0]:
            logger.info(f"Lift {state}")
            if c.state == c.STATE_FAULT:
                error_publisher.publish(std_msgs.msg.String(data=f"Lift {state}"))
            last_state[0] = state
        msg = diagnostic_msgs.msg.DiagnosticStatus()
        msg.name = node.get_fully_qualified_name()
        msg.hardware_id = device
        msg.level = {
            c.STATE_HOMED: diagnostic_msgs.msg.DiagnosticStatus.OK,
            c.STATE_FAULT: diagnostic_msgs.msg.DiagnosticStatus.ERROR,
        }.get(c.state, diagnostic_msgs.msg.DiagnosticStatus.WARN)
        msg.message = state
        position = c.get_pos()[0]
        values = {
            'state': state,
            'position_m': f"{position:.4f}",
            'sensor_low': str(c.sensor_low),
            'sensor_blocked': str(c.sensor_blocked),
            'home_trigger_pulse': str(c.home_trigger),
            'noise_spikes': str(c.spikes),
            'longest_spike_us': str(c.longest_spike_us),
            'speed_mm_s': str(c.speed_mm),
            'accel_mm_s2': str(c.accel_mm),
            'legacy_firmware': str(c.legacy),
        }
        msg.values = [ diagnostic_msgs.msg.KeyValue(key=k, value=v) for k, v in values.items() ]
        status_publisher.publish(msg)
    node.create_timer(0.5, publish_status)

    # Blocks for the whole homing: its own group under the multi-threaded
    # executor keeps the status and commands running.
    def home(request, response):
        logger.info("Homing")
        response.success, response.message = lift_controller.home()
        # One call site per severity: rclpy refuses a severity change at one.
        if response.success:
            logger.info(response.message)
        else:
            logger.error(response.message)
        return response
    node.create_service(std_srvs.srv.Trigger, 'home', home, callback_group=rclpy.callback_groups.MutuallyExclusiveCallbackGroup())

    if node.get_parameter('home_on_start').value and not lift_controller.legacy:
        logger.info("Homing on start")
        ok, message = lift_controller.home()
        if ok:
            logger.info(message)
        else:
            logger.error(message)

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    node.destroy_node()
    rclpy.try_shutdown()

if __name__ == '__main__':
    main()
