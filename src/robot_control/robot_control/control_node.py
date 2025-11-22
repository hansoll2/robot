import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


class PIDController:
    def __init__(self, kp: float, ki: float, kd: float):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0

    def compute(self, target: float, current: float, dt: float) -> float:
        error = target - current

        if dt <= 0:
            return self.kp * error

        self.integral += error * dt
        derivative = (error - self.prev_error) / dt

        output = self.kp * error + self.ki * self.integral + self.kd * derivative

        self.prev_error = error
        return output


class PIDControlNode(Node):
    def __init__(self):
        super().__init__('pid_control_node')

        self.kp = 1.0
        self.ki = 0.0
        self.kd = 0.1
        self.pid = PIDController(self.kp, self.ki, self.kd)

        self.target_linear_x = 0.0
        self.target_angular_z = 0.0

        self.current_linear_x = 0.0

        self.cmd_in_sub = self.create_subscription(
            Twist, '/raw_cmd_vel', self.cmd_in_callback, 10
        )

        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10
        )

        self.cmd_out_pub = self.create_publisher(
            Twist, '/cmd_vel', 10
        )

        self.last_time = self.get_clock().now()
        self.timer = self.create_timer(0.02, self.control_loop)  # 50Hz

        self.get_logger().info("PID Control Node started")

    def cmd_in_callback(self, msg: Twist):
        self.target_linear_x = msg.linear.x
        self.target_angular_z = msg.angular.z

    def odom_callback(self, msg: Odometry):
        self.current_linear_x = msg.twist.twist.linear.x

    def control_loop(self):
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now

        linear_output = self.pid.compute(
            self.target_linear_x,
            self.current_linear_x,
            dt
        )

        cmd_msg = Twist()
        cmd_msg.linear.x = float(linear_output)
        cmd_msg.angular.z = float(self.target_angular_z)

        self.cmd_out_pub.publish(cmd_msg)


def main(args=None):
    rclpy.init(args=args)
    node = PIDControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == '__main__':
    main()
