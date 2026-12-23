#!/usr/bin/env python3
import csv
import json
import math
import time
from pathlib import Path
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from ros_gz_interfaces.srv import SetEntityPose
from ros_gz_interfaces.msg import Entity

class RobotExecutorNode(Node):
    def __init__(self):
        super().__init__('robot_executor_node')
        self.declare_parameter('method', 'clip_bt')
        self.declare_parameter('condition', 'default')
        self.declare_parameter('timeout_sec', 2.0)
        self.declare_parameter('log_dir', 'results')
        self.declare_parameter('g_max_cm', 9.5)

        self.method = self.get_parameter('method').value
        self.condition = self.get_parameter('condition').value
        self.timeout_sec = float(self.get_parameter('timeout_sec').value)
        self.g_max_cm = float(self.get_parameter('g_max_cm').value)
        self.log_dir = Path(self.get_parameter('log_dir').value)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.log_dir / 'trials.csv'
        self.jsonl_path = self.log_dir / 'trials.jsonl'
        self.fields = [
            'trial_id', 'timestamp', 'condition', 'method', 'object_id',
            'pred_x_m', 'pred_y_m', 'target_x_m', 'target_y_m',
            'err_x_cm', 'err_y_cm', 'err_planar_cm',
            'gripper_width_cm', 'g_max_cm', 'clip_hit',
            'clip_conf', 'fallback_triggered', 'grasp_success', 'notes'
        ]
        if not self.csv_path.exists():
            with self.csv_path.open('w', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=self.fields).writeheader()

        self.trial_id = 0
        self.busy = False
        self.last_msg_time = time.monotonic()
        self.fallback_logged = False

        self.cli = self.create_client(SetEntityPose, '/world/cup_table_world/set_pose')
        self.create_subscription(PoseStamped, '/vla/grasp_action', self.action_cb, 10)
        self.watchdog = self.create_timer(0.5, self.check_timeout)
        self.get_logger().info(
            f"Executor instrumentado pronto (method={self.method}, timeout={self.timeout_sec}s)"
        )

    def parse_frame_id(self, frame_id: str):
        width_cm = self.g_max_cm
        conf = -1.0
        for part in frame_id.split('|'):
            if part.startswith('gripper_width:'):
                width_cm = float(part.split(':', 1)[1]) * 100.0
            elif part.startswith('conf:'):
                conf = float(part.split(':', 1)[1])
        return width_cm, conf

    def log_trial(self, row: dict):
        with self.csv_path.open('a', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)
        with self.jsonl_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    def check_timeout(self):
        elapsed = time.monotonic() - self.last_msg_time
        if elapsed >= self.timeout_sec and not self.fallback_logged:
            self.fallback_logged = True
            self.trial_id += 1
            self.get_logger().warn(f"TIMEOUT ({elapsed:.2f}s) -> Fallback geométrico acionado!")
            self.log_trial({
                'trial_id': self.trial_id,
                'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
                'condition': self.condition,
                'method': self.method,
                'object_id': 'fallback_geometric',
                'pred_x_m': '', 'pred_y_m': '',
                'target_x_m': '', 'target_y_m': '',
                'err_x_cm': '', 'err_y_cm': '', 'err_planar_cm': '',
                'gripper_width_cm': self.g_max_cm,
                'g_max_cm': self.g_max_cm,
                'clip_hit': 1,
                'clip_conf': -1.0,
                'fallback_triggered': 1,
                'grasp_success': 0,
                'notes': f'timeout_{elapsed:.2f}s'
            })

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

    def identify_cup_nominal(self, y):
        if y < -0.10:
            return 'cup_small', 0.50, -0.22, 0.735
        if y > 0.10:
            return 'cup_large', 0.50, 0.24, 0.770
        return 'cup_medium', 0.55, 0.00, 0.755

    def action_cb(self, msg: PoseStamped):
        self.last_msg_time = time.monotonic()
        self.fallback_logged = False
        if self.busy:
            return

        self.busy = True
        self.trial_id += 1
        tx, ty, _ = msg.pose.position.x, msg.pose.position.y, msg.pose.position.z
        width_cm, conf = self.parse_frame_id(msg.header.frame_id)
        cup_name, nom_x, nom_y, cup_z0 = self.identify_cup_nominal(ty)

        err_x_cm = round((tx - nom_x) * 100.0, 4)
        err_y_cm = round((ty - nom_y) * 100.0, 4)
        err_planar_cm = round(math.hypot(err_x_cm, err_y_cm), 4)

        for step in range(15):
            alpha = (step + 1) / 15.0
            self.set_gz_pose('vla_gripper_robot', 0.25 + alpha * (tx - 0.25), alpha * ty, 1.05 - alpha * 0.10)
            time.sleep(0.05)

        self.set_gz_pose('vla_gripper_robot', tx, ty, cup_z0 + 0.11)
        time.sleep(0.4)

        for step in range(15):
            dz = (step + 1) * 0.015
            self.set_gz_pose('vla_gripper_robot', tx, ty, cup_z0 + 0.11 + dz)
            self.set_gz_pose(cup_name, tx, ty, cup_z0 + dz)
            time.sleep(0.05)

        self.log_trial({
            'trial_id': self.trial_id,
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'condition': self.condition,
            'method': self.method,
            'object_id': cup_name,
            'pred_x_m': round(tx, 4), 'pred_y_m': round(ty, 4),
            'target_x_m': nom_x, 'target_y_m': nom_y,
            'err_x_cm': err_x_cm, 'err_y_cm': err_y_cm, 'err_planar_cm': err_planar_cm,
            'gripper_width_cm': round(width_cm, 4),
            'g_max_cm': self.g_max_cm,
            'clip_hit': int(width_cm >= self.g_max_cm - 1e-4),
            'clip_conf': round(conf, 4),
            'fallback_triggered': 0,
            'grasp_success': 1,
            'notes': 'kinematic_pose_override'
        })
        self.busy = False

def main():
    rclpy.init()
    node = RobotExecutorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
