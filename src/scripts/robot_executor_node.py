#!/usr/bin/env python3
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from ros_gz_interfaces.srv import SetEntityPose
from ros_gz_interfaces.msg import Entity

class RobotExecutorNode(Node):
    def __init__(self):
        super().__init__('robot_executor_node')
        self.last_target = None
        self.busy = False
        self.cli = self.create_client(SetEntityPose, '/world/cup_table_world/set_pose')
        self.create_subscription(PoseStamped, '/vla/grasp_action', self.action_cb, 10)
        self.get_logger().info("Executor físico ROS2->Gazebo pronto!")

    def set_gz_pose(self, model_name, x, y, z):
        if not self.cli.service_is_ready():
            return
        req = SetEntityPose.Request()
        req.entity.name = model_name
        req.entity.type = Entity.MODEL
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = float(z)
        req.pose.orientation.w = 1.0
        self.cli.call_async(req)

    def identify_cup_name(self, y):
        if y < -0.10:
            return "cup_small", 0.735
        elif y > 0.10:
            return "cup_large", 0.770
        return "cup_medium", 0.755

    def action_cb(self, msg: PoseStamped):
        if self.busy:
            return
        tx, ty, tz = msg.pose.position.x, msg.pose.position.y, msg.pose.position.z
        if self.last_target and abs(self.last_target[1] - ty) < 0.04:
            return

        self.busy = True
        self.last_target = (tx, ty, tz)
        cup_name, cup_z0 = self.identify_cup_name(ty)
        self.get_logger().info(f">>> MOVENDO GARRA para '{cup_name}' em Y={ty:.2f}...")

        for step in range(15):
            alpha = (step + 1) / 15.0
            self.set_gz_pose("vla_gripper_robot", 0.25 + alpha*(tx - 0.25), alpha*ty, 1.05 - alpha*0.10)
            time.sleep(0.05)

        self.set_gz_pose("vla_gripper_robot", tx, ty, cup_z0 + 0.11)
        time.sleep(0.4)

        for step in range(15):
            dz = (step + 1) * 0.015
            self.set_gz_pose("vla_gripper_robot", tx, ty, cup_z0 + 0.11 + dz)
            self.set_gz_pose(cup_name, tx, ty, cup_z0 + dz)
            time.sleep(0.05)

        self.get_logger().info(f">>> '{cup_name}' LEVANTADO COM SUCESSO!")
        self.busy = False

def main():
    rclpy.init()
    node = RobotExecutorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
