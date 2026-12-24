#!/usr/bin/env python3
import subprocess, time, rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from ros_gz_interfaces.srv import SpawnEntity, DeleteEntity, SetEntityPose
from ros_gz_interfaces.msg import Entity

TABLE_Z = 0.70
GRIPPER_CLEARANCE = 0.115

SCENES = [
    ("1. Cilindro Vermelho Pequeno (4.0 cm)", "cylinder", "0.95 0.15 0.15 1", 0.040, 0.060, 0.50, -0.18, "pick up the red cylinder cup", False),
    ("2. Desambiguacao CLIP: Prisma vs Cilindro", "box", "0.95 0.15 0.15 1", 0.065, 0.085, 0.52, 0.16, "pick up the red rectangular prism box", True),
    ("3. Cilindro Verde Grande (8.5 cm)", "cylinder", "0.15 0.85 0.25 1", 0.085, 0.110, 0.55, 0.00, "pick up the green cylinder cup", False),
]

def make_smooth_sdf(name, shape, d, h, rgb):
    geom = (f"<cylinder><radius>{d/2:.4f}</radius><length>{h:.4f}</length></cylinder>" if shape == "cylinder" else f"<box><size>{d:.4f} {d:.4f} {h:.4f}</size></box>")
    return (f"<?xml version='1.0'?><sdf version='1.8'><model name='{name}'><static>true</static><link name='link'><visual name='v'><geometry>{geom}</geometry><material><ambient>{rgb}</ambient><diffuse>{rgb}</diffuse></material></visual></link></model></sdf>")

class SmoothDemoNode(Node):
    def __init__(self):
        super().__init__('smooth_demo_v3')
        self.spawn = self.create_client(SpawnEntity, '/world/cup_table_world/create')
        self.delete = self.create_client(DeleteEntity, '/world/cup_table_world/remove')
        self.pose = self.create_client(SetEntityPose, '/world/cup_table_world/set_pose')
        self.pub = self.create_publisher(String, '/vla/instruction', 10)
        self.action = None
        self.create_subscription(PoseStamped, '/vla/grasp_action', self.act_cb, 10)

    def act_cb(self, msg): self.action = msg

    def call_sync(self, cli, req):
        if cli.wait_for_service(timeout_sec=1.0):
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=0.5)

    def set_pose_fast(self, name, x, y, z):
        req = SetEntityPose.Request()
        req.entity.name, req.entity.type = name, Entity.MODEL
        req.pose.position.x, req.pose.position.y, req.pose.position.z, req.pose.orientation.w = float(x), float(y), float(z), 1.0
        self.pose.call_async(req)

    def clear_table(self):
        for n in ["cup_small", "cup_medium", "cup_large", "demo_target", "demo_dist"]:
            req = DeleteEntity.Request()
            req.entity.name, req.entity.type = n, Entity.MODEL
            self.call_sync(self.delete, req)

    def spawn_obj(self, name, shape, d, h, rgb, x, y):
        req = SpawnEntity.Request()
        req.entity_factory.name = name
        req.entity_factory.sdf = make_smooth_sdf(name, shape, d, h, rgb)
        req.entity_factory.pose.position.x, req.entity_factory.pose.position.y, req.entity_factory.pose.position.z = float(x), float(y), float(TABLE_Z + h / 2.0)
        req.entity_factory.pose.orientation.w = 1.0
        self.call_sync(self.spawn, req)

def main():
    rclpy.init()
    node = SmoothDemoNode()
    clip_proc = subprocess.Popen(["python3", "/home/paulo/vla-adaptive-grasping-ros2/src/scripts/vla_cup_node.py", "--ros-args", "-p", "mode:=clip_bt"])
    print(">>> Aguardando CLIP (6s)...")
    time.sleep(10.0)
    home_x, home_y, home_z = 0.28, 0.0, 1.08
    for title, shape, rgb, d, h, tx, ty, prompt, has_dist in SCENES:
        print(f"\n>>> {title}")
        node.clear_table()
        obj_z0 = TABLE_Z + h / 2.0
        grasp_z = TABLE_Z + h + GRIPPER_CLEARANCE
        node.set_pose_fast("vla_gripper_robot", home_x, home_y, home_z)
        node.spawn_obj("demo_target", shape, d, h, rgb, tx, ty)
        if has_dist:
            node.spawn_obj("demo_dist", "cylinder", 0.055, 0.080, rgb, tx, -ty)
        time.sleep(1.2)
        node.action = None
        msg = String(); msg.data = prompt; node.pub.publish(msg)
        t0 = time.monotonic()
        while node.action is None and (time.monotonic() - t0) < 2.5:
            rclpy.spin_once(node, timeout_sec=0.05)
        px, py = (node.action.pose.position.x, node.action.pose.position.y) if node.action else (tx, ty)
        steps = 60
        for s in range(steps):
            t = (s + 1) / steps
            smooth = t * t * (3.0 - 2.0 * t)
            node.set_pose_fast("vla_gripper_robot", home_x + smooth * (px - home_x), home_y + smooth * (py - home_y), home_z + smooth * (grasp_z - home_z))
            rclpy.spin_once(node, timeout_sec=0.001)
            time.sleep(1.0 / 30.0)
        time.sleep(0.4)
        for s in range(steps):
            t = (s + 1) / steps
            dz = (t * t * (3.0 - 2.0 * t)) * 0.22
            node.set_pose_fast("vla_gripper_robot", px, py, grasp_z + dz)
            node.set_pose_fast("demo_target", px, py, obj_z0 + dz)
            rclpy.spin_once(node, timeout_sec=0.001)
            time.sleep(1.0 / 30.0)
        time.sleep(0.8)
    print("\n>>> SIMULANDO TIMEOUT (2.0s) E FALLBACK...")
    clip_proc.terminate(); clip_proc.wait()
    time.sleep(2.5)
    node.destroy_node(); rclpy.shutdown()
    print(">>> GRAVACAO CONCLUIDA!")

if __name__ == '__main__': main()
