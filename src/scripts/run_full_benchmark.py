#!/usr/bin/env python3
import csv, json, math, random, subprocess, time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from ros_gz_interfaces.srv import SpawnEntity, DeleteEntity
from ros_gz_interfaces.msg import Entity

OBJECTS_SPEC = [
    {"id": "cyl_30mm", "shape": "cylinder", "color": "red",   "rgb": "0.95 0.15 0.15 1", "diam_cm": 3.0,  "height_m": 0.06, "prompt": "pick up the red cylinder cup"},
    {"id": "cyl_40mm", "shape": "cylinder", "color": "blue",  "rgb": "0.15 0.55 0.95 1", "diam_cm": 4.0,  "height_m": 0.07, "prompt": "pick up the blue cylinder cup"},
    {"id": "cyl_50mm", "shape": "cylinder", "color": "green", "rgb": "0.15 0.85 0.25 1", "diam_cm": 5.0,  "height_m": 0.08, "prompt": "pick up the green cylinder cup"},
    {"id": "cyl_60mm", "shape": "cylinder", "color": "red",   "rgb": "0.95 0.15 0.15 1", "diam_cm": 6.0,  "height_m": 0.09, "prompt": "pick up the red cylinder cup"},
    {"id": "cyl_70mm", "shape": "cylinder", "color": "blue",  "rgb": "0.15 0.55 0.95 1", "diam_cm": 7.0,  "height_m": 0.10, "prompt": "pick up the blue cylinder cup"},
    {"id": "cyl_80mm", "shape": "cylinder", "color": "green", "rgb": "0.15 0.85 0.25 1", "diam_cm": 8.0,  "height_m": 0.11, "prompt": "pick up the green cylinder cup"},
    {"id": "cyl_90mm", "shape": "cylinder", "color": "red",   "rgb": "0.95 0.15 0.15 1", "diam_cm": 9.0,  "height_m": 0.12, "prompt": "pick up the red cylinder cup"},
    {"id": "cyl_100mm","shape": "cylinder", "color": "blue",  "rgb": "0.15 0.55 0.95 1", "diam_cm": 10.0, "height_m": 0.13, "prompt": "pick up the blue cylinder cup"},
    {"id": "prism_65mm","shape": "box",     "color": "red",   "rgb": "0.95 0.15 0.15 1", "diam_cm": 6.5,  "height_m": 0.09, "prompt": "pick up the red rectangular prism box"},
]

METHODS = ["fixed_min", "fixed_max", "lookup_table", "color_ablation", "clip_bt", "oracle"]
TRIALS_PER_METHOD = 30
G_MAX_CM = 9.5

def wilson_ci(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)

def build_sdf(name, shape, diam_cm, height_m, rgb):
    r, w = (diam_cm / 100.0) / 2.0, diam_cm / 100.0
    geom = f"<cylinder><radius>{r:.4f}</radius><length>{height_m:.4f}</length></cylinder>" if shape == "cylinder" else f"<box><size>{w:.4f} {w:.4f} {height_m:.4f}</size></box>"
    return f"<?xml version='1.0'?><sdf version='1.8'><model name='{name}'><link name='link'><kinematic>true</kinematic><visual name='v'><geometry>{geom}</geometry><material><ambient>{rgb}</ambient><diffuse>{rgb}</diffuse></material></visual><collision name='c'><geometry>{geom}</geometry></collision></link></model></sdf>"

class BenchmarkRunner(Node):
    def __init__(self):
        super().__init__('benchmark_runner')
        self.spawn_cli = self.create_client(SpawnEntity, '/world/cup_table_world/create')
        self.del_cli = self.create_client(DeleteEntity, '/world/cup_table_world/remove')
        self.instr_pub = self.create_publisher(String, '/vla/instruction', 10)
        self.latest_action = None
        self.create_subscription(PoseStamped, '/vla/grasp_action', self.action_cb, 10)

    def action_cb(self, msg): self.latest_action = msg

    def call_srv(self, client, req, timeout=2.0):
        if not client.wait_for_service(timeout_sec=timeout): return None
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result()

    def clear_default_cups(self):
        for name in ["cup_small", "cup_medium", "cup_large", "target_obj", "distractor_obj"]:
            req = DeleteEntity.Request()
            req.entity.name, req.entity.type = name, Entity.MODEL
            self.call_srv(self.del_cli, req, timeout=0.5)

    def spawn_obj(self, name, spec, x, y):
        req = SpawnEntity.Request()
        req.entity_factory.name = name
        req.entity_factory.sdf = build_sdf(name, spec["shape"], spec["diam_cm"], spec["height_m"], spec["rgb"])
        req.entity_factory.pose.position.x, req.entity_factory.pose.position.y = float(x), float(y)
        req.entity_factory.pose.position.z = float(0.70 + spec["height_m"] / 2.0)
        req.entity_factory.pose.orientation.w = 1.0
        self.call_srv(self.spawn_cli, req, timeout=1.0)

def main():
    rclpy.init()
    runner = BenchmarkRunner()
    rng = random.Random(42)
    out_dir = Path('/home/paulo/vla-adaptive-grasping-ros2/results')
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'benchmark_full_trials.csv'
    fields = ['trial_id','method','condition','object_id','shape','diameter_cm','target_x_m','target_y_m','pred_x_m','pred_y_m','err_x_cm','err_y_cm','err_planar_cm','gripper_width_cm','lateral_clearance_cm','semantic_hit','grasp_success','failure_reason','latency_ms','cpu_pct','clip_conf']
    rows, trial_counter = [], 0

    for method in METHODS:
        proc = None
        if method != "oracle":
            proc = subprocess.Popen(["python3", "/home/paulo/vla-adaptive-grasping-ros2/src/scripts/vla_cup_node.py", "--ros-args", "-p", f"mode:={method}", "-p", "noise_std:=8.0", "-p", "brightness_delta:=10.0"])
            time.sleep(4.0 if method == "clip_bt" else 1.5)

        for t in range(TRIALS_PER_METHOD):
            trial_counter += 1
            spec = OBJECTS_SPEC[t % len(OBJECTS_SPEC)]
            dist_spec = {**spec, "shape": ("box" if spec["shape"] == "cylinder" else "cylinder"), "diam_cm": 5.5}
            tx, ty = round(rng.uniform(0.44, 0.64), 4), round(rng.uniform(-0.26, 0.26), 4)
            dy = round(-ty if abs(ty) > 0.12 else (ty + 0.20 if ty < 0 else ty - 0.20), 4)

            runner.clear_default_cups()
            runner.spawn_obj("target_obj", spec, tx, ty)
            runner.spawn_obj("distractor_obj", dist_spec, tx, dy)
            time.sleep(0.35)

            if method == "oracle":
                px, py, width_cm, lat_ms, cpu_pct, conf = tx, ty, min(spec["diam_cm"] + 0.8, G_MAX_CM), 0.05, 0.5, 1.0
            else:
                runner.latest_action = None
                msg = String(); msg.data = spec["prompt"]; runner.instr_pub.publish(msg)
                t_wait = time.monotonic()
                while runner.latest_action is None and (time.monotonic() - t_wait) < 2.0:
                    rclpy.spin_once(runner, timeout_sec=0.05)
                act = runner.latest_action
                if act is None:
                    px, py, width_cm, lat_ms, cpu_pct, conf = 0.52, 0.0, G_MAX_CM, 2000.0, 0.0, 0.0
                else:
                    px, py = act.pose.position.x, act.pose.position.y
                    meta = dict(p.split(":", 1) for p in act.header.frame_id.split("|") if ":" in p)
                    width_cm, lat_ms, cpu_pct, conf = float(meta.get("gripper_width", 0.095))*100.0, float(meta.get("lat_ms", 0.0)), float(meta.get("cpu_pct", 0.0)), float(meta.get("conf", 0.0))

            semantic_hit = int(math.hypot(px - tx, py - ty) <= math.hypot(px - tx, py - dy))
            err_x_cm, err_y_cm = round((px - tx)*100.0, 3), round((py - ty)*100.0, 3)
            err_planar_cm = round(math.hypot(err_x_cm, err_y_cm), 3)
            clearance_side_cm = round((width_cm - spec["diam_cm"]) / 2.0, 3)

            if not semantic_hit: success, reason = 0, "wrong_object_distractor"
            elif spec["diam_cm"] > G_MAX_CM or width_cm <= spec["diam_cm"] + 0.15: success, reason = 0, "aperture_too_small_or_exceeds_gmax"
            elif abs(err_y_cm) > max(0.35, clearance_side_cm) or abs(err_x_cm) > 1.8: success, reason = 0, "lateral_pose_error_exceeded_tolerance"
            else: success, reason = 1, "ok"

            rows.append({'trial_id': trial_counter, 'method': method, 'condition': 'random_distractor_noise', 'object_id': spec['id'], 'shape': spec['shape'], 'diameter_cm': spec['diam_cm'], 'target_x_m': tx, 'target_y_m': ty, 'pred_x_m': round(px, 4), 'pred_y_m': round(py, 4), 'err_x_cm': err_x_cm, 'err_y_cm': err_y_cm, 'err_planar_cm': err_planar_cm, 'gripper_width_cm': round(width_cm, 3), 'lateral_clearance_cm': clearance_side_cm, 'semantic_hit': semantic_hit, 'grasp_success': success, 'failure_reason': reason, 'latency_ms': round(lat_ms, 2), 'cpu_pct': round(cpu_pct, 1), 'clip_conf': round(conf, 4)})

        if proc is not None: proc.terminate(); proc.wait()

    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    print("\n=== RESUMO ESTATISTICO (30 ENSAIOS POR METODO) ===")
    summary = {}
    for method in METHODS:
        sub = [r for r in rows if r['method'] == method]
        k_succ, k_sem = sum(r['grasp_success'] for r in sub), sum(r['semantic_hit'] for r in sub)
        ci_low, ci_high = wilson_ci(k_succ, len(sub))
        mean_err, std_err = np.mean([r['err_planar_cm'] for r in sub]), np.std([r['err_planar_cm'] for r in sub])
        mean_lat, mean_cpu = np.mean([r['latency_ms'] for r in sub]), np.mean([r['cpu_pct'] for r in sub])
        summary[method] = {"success_n": f"{k_succ}/{len(sub)}", "success_pct": round(100.0*k_succ/len(sub), 1), "wilson_95_ci": [round(ci_low, 1), round(ci_high, 1)], "semantic_acc_pct": round(100.0*k_sem/len(sub), 1), "err_planar_cm": f"{mean_err:.2f} +/- {std_err:.2f}", "latency_ms": round(mean_lat, 1), "cpu_pct": round(mean_cpu, 1)}
        print(f"{method:15s} | Exito: {k_succ:2d}/30 ({100*k_succ/30:5.1f}%, IC95% [{ci_low:.1f}%, {ci_high:.1f}%]) | Semantica: {100*k_sem/30:5.1f}% | Erro: {mean_err:.2f}+/-{std_err:.2f} cm | Lat: {mean_lat:.1f} ms")

    with (out_dir / 'summary_stats.json').open('w', encoding='utf-8') as f: json.dump(summary, f, indent=2)
    runner.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
