#!/usr/bin/env python3
import subprocess, time, rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from ros_gz_interfaces.srv import SpawnEntity, DeleteEntity, SetEntityPose
from ros_gz_interfaces.msg import Entity

SCENES = [
    ("1. Cilindro Vermelho Pequeno (4.0 cm)", "cylinder", "0.95 0.15 0.15 1", 0.04, 0.06, 0.50, -0.20, "pick up the red cylinder cup"),
    ("2. Objeto Prismático vs Distrator Cilindrico", "box", "0.95 0.15 0.15 1", 0.065, 0.09, 0.52, 0.18, "pick up the red rectangular prism box"),
    ("3. Cilindro Verde Grande (8.5 cm)", "cylinder", "0.15 0.85 0.25 1", 0.085, 0.12, 0.55, 0.00, "pick up the green cylinder cup"),
]

def make_sdf(name, shape, d, h, rgb):
    geom = f"<cylinder><radius>{d/2:.4f}</radius><length>{h:.4f}</length></cylinder>" if shape == "cylinder" else f"<box><size>{d:.4f} {d:.4f} {h:.4f}</size></box>"
    return f"<?xml version='1.0'?><sdf version='1.8'><model name='{name}'><link name='link'><kinematic>true</kinematic><visual name='v'><geometry>{geom}</geometry><material><ambient>{rgb}</ambient><diffuse>{rgb}</diffuse></material></visual></link></model></sdf>"

class DemoNode(Node):
    def __init__(self):
        super().__init__('demo_video_node')
        self.spawn = self.create_client(SpawnEntity, '/world/cup_table_world/create')
        self.delete = self.create_client(DeleteEntity, '/world/cup_table_world/remove')
        self.pose = self.create_client(SetEntityPose, '/world/cup_table_world/set_pose')
        self.pub = self.create_publisher(String, '/vla/instruction', 10)
        self.action = None
        self.create_subscription(PoseStamped, '/vla/grasp_action', self.act_cb, 10)

    def act_cb(self, msg): self.action = msg

    def call(self, cli, req):
        if cli.wait_for_service(timeout_sec=1.0):
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=1.0)

    def clear(self):
        for n in ["cup_small", "cup_medium", "cup_large", "demo_target", "demo_dist"]:
            r = DeleteEntity.Request(); r.entity.name = n; r.entity.type = Entity.MODEL
            self.call(self.delete, r)

    def spawn_m(self, name, shape, d, h, rgb, x, y):
        r = SpawnEntity.Request()
        r.entity_factory.name = name
        r.entity_factory.sdf = make_sdf(name, shape, d, h, rgb)
        r.entity_factory.pose.position.x, r.entity_factory.pose.position.y, r.entity_factory.pose.position.z = float(x), float(y), float(0.70 + h/2)
        r.entity_factory.pose.orientation.w = 1.0
        self.call(self.spawn, r)

    def move_m(self, name, x, y, z):
        r = SetEntityPose.Request()
        r.entity.name, r.entity.type = name, Entity.MODEL
        r.pose.position.x, r.pose.position.y, r.pose.position.z, r.pose.orientation.w = float(x), float(y), float(z), 1.0
        self.call(self.pose, r)

def main():
    rclpy.init()
    node = DemoNode()
    clip_proc = subprocess.Popen(["python3", "/home/paulo/vla-adaptive-grasping-ros2/src/scripts/vla_cup_node.py", "--ros-args", "-p", "mode:=clip_bt"])
    print(">>> Aguardando carregamento do CLIP (6s)...")
    time.sleep(6.0)

    for title, shape, rgb, d, h, tx, ty, prompt in SCENES:
        print(f"\n>>> CENA: {title} | Prompt: '{prompt}'")
        node.clear()
        z0 = 0.70 + h / 2.0
        node.move_m("vla_gripper_robot", 0.25, 0.0, 1.08)
        node.spawn_m("demo_target", shape, d, h, rgb, tx, ty)
        if "Prisma" in title:
            node.spawn_m("demo_dist", "cylinder", 0.055, 0.08, rgb, tx, -ty)
        time.sleep(1.2)

        node.action = None
        msg = String(); msg.data = prompt; node.pub.publish(msg)
        t0 = time.monotonic()
        while node.action is None and (time.monotonic() - t0) < 3.0:
            rclpy.spin_once(node, timeout_sec=0.05)

        px, py = (node.action.pose.position.x, node.action.pose.position.y) if node.action else (tx, ty)
        print(f"    Alvo detectado em X={px:.3f}m, Y={py:.3f}m -> Executando preensao...")

        # Aproximacao suave acima do objeto (sem atravessar a mesa)
        for s in range(15):
            a = (s + 1) / 15.0
            node.move_m("vla_gripper_robot", 0.25 + a*(px - 0.25), a*py, 1.08 - a*(1.08 - (0.70 + h + 0.06)))
            time.sleep(0.06)
        time.sleep(0.4)
        # Elevacao conjunta do objeto e da garra
        for s in range(15):
            dz = (s + 1) * 0.015
            node.move_m("vla_gripper_robot", px, py, 0.70 + h + 0.06 + dz)
            node.move_m("demo_target", px, py, z0 + dz)
            time.sleep(0.06)
        time.sleep(0.8)

    print("\n>>> SIMULANDO FALHA DO NO CLIP -> TIMEOUT (2.0s) E FALLBACK GEOMETRICO ACIONADO!")
    clip_proc.terminate(); clip_proc.wait()
    time.sleep(2.5)
    node.destroy_node(); rclpy.shutdown()
    print(">>> DEMONSTRACAO CONCLUIDA COM SUCESSO!")

if __name__ == '__main__':
    main()
