#!/usr/bin/env python3
import csv
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import DeleteEntity, SetEntityPose, SpawnEntity
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TABLE_Z = 0.70
G_MIN_CM = 3.5
G_MAX_CM = 9.5
NUM_TRIALS = 30

METHODS = [
    "fixed_min",
    "fixed_max",
    "lookup_table",
    "contour_shape",
    "color_ablation",
    "clip_fixed_max",
    "clip_bt",
    "oracle",
]

COLORS = {
    "red": ("0.92 0.14 0.14 1", [([0, 110, 70], [10, 255, 255]), ([170, 110, 70], [180, 255, 255])]),
    "green": ("0.14 0.80 0.22 1", [([36, 90, 70], [85, 255, 255])]),
    "blue": ("0.14 0.35 0.92 1", [([95, 100, 70], [135, 255, 255])]),
}

SHAPES = ["cylinder", "box"]


def generate_paired_scenes(n_trials: int = NUM_TRIALS):
    scenes = []
    for idx in range(1, n_trials + 1):
        rng = random.Random(1000 + idx)
        color = rng.choice(list(COLORS.keys()))
        shape = rng.choice(SHAPES)
        if idx % 10 == 0:
            diameter_cm = 10.0
            shape = "cylinder"
        else:
            diameter_cm = round(rng.uniform(4.0, 8.8), 2)
        height_cm = round(rng.uniform(6.5, 12.5), 2)

        tx = round(rng.uniform(0.44, 0.58), 3)
        ty = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.11, 0.20), 3)

        dist_shape = "box" if shape == "cylinder" else "cylinder"
        dist_diam_cm = round(rng.uniform(4.5, 8.2), 2)
        dist_height_cm = round(rng.uniform(6.5, 11.5), 2)
        dx = round(rng.uniform(0.44, 0.58), 3)
        dy = round(-ty + rng.uniform(-0.03, 0.03), 3)

        noun = "cylinder cup" if shape == "cylinder" else "rectangular prism box"
        prompt = f"pick up the {color} {noun}"

        scenes.append({
            "trial_idx": idx,
            "seed": 1000 + idx,
            "color": color,
            "shape": shape,
            "diameter_cm": diameter_cm,
            "height_cm": height_cm,
            "target_x_m": tx,
            "target_y_m": ty,
            "dist_shape": dist_shape,
            "dist_diam_cm": dist_diam_cm,
            "dist_height_cm": dist_height_cm,
            "dist_x_m": dx,
            "dist_y_m": dy,
            "prompt": prompt,
        })
    return scenes


def build_sdf(name: str, shape: str, diam_cm: float, height_cm: float, rgba: str) -> str:
    d_m = diam_cm / 100.0
    h_m = height_cm / 100.0
    if shape == "cylinder":
        geom = f"<cylinder><radius>{d_m / 2.0:.4f}</radius><length>{h_m:.4f}</length></cylinder>"
    else:
        geom = f"<box><size>{d_m:.4f} {d_m:.4f} {h_m:.4f}</size></box>"
    return (
        f"<?xml version='1.0'?><sdf version='1.8'><model name='{name}'>"
        f"<static>true</static><link name='link'><visual name='v'>"
        f"<geometry>{geom}</geometry><material><ambient>{rgba}</ambient>"
        f"<diffuse>{rgba}</diffuse></material></visual></link></model></sdf>"
    )


def project_pixel_to_world(u: float, v: float, img_w: int = 640, img_h: int = 480):
    cx, cy = img_w / 2.0, img_h / 2.0
    x_m = 0.50 - ((v - cy) / img_h) * 0.34
    y_m = -((u - cx) / img_w) * 0.52
    return float(x_m), float(y_m)


def estimate_width_cm(bbox_w_px: float, x_m: float, img_w: int = 640) -> float:
    fov_h = 1.047
    slant = math.sqrt(x_m ** 2 + 0.52 ** 2)
    width_m = (bbox_w_px / img_w) * (2.0 * slant * math.tan(fov_h / 2.0))
    return float(np.clip(width_m * 100.0 + 0.8, G_MIN_CM, G_MAX_CM))


def evaluate_geometric_feasibility(scene: dict, pred_x: float, pred_y: float, g_cmd_cm: float):
    tx, ty = scene["target_x_m"], scene["target_y_m"]
    dx, dy = scene["dist_x_m"], scene["dist_y_m"]
    d_cm = scene["diameter_cm"]

    err_x_cm = abs(pred_x - tx) * 100.0
    err_y_cm = abs(pred_y - ty) * 100.0
    err_planar_cm = math.hypot(err_x_cm, err_y_cm)

    dist_to_target = math.hypot(pred_x - tx, pred_y - ty)
    dist_to_distractor = math.hypot(pred_x - dx, pred_y - dy)
    target_side_hit = 1 if dist_to_target < dist_to_distractor else 0

    lateral_clearance_cm = round((g_cmd_cm - d_cm) / 2.0, 2)

    if not target_side_hit:
        return 0, 0, err_x_cm, err_y_cm, err_planar_cm, lateral_clearance_cm, "wrong_object_distractor"
    if d_cm > G_MAX_CM or g_cmd_cm < (d_cm + 0.15):
        return target_side_hit, 0, err_x_cm, err_y_cm, err_planar_cm, lateral_clearance_cm, "aperture_too_small_or_exceeds_gmax"
    if err_y_cm > (g_cmd_cm - d_cm) / 2.0 or err_x_cm > 2.2:
        return target_side_hit, 0, err_x_cm, err_y_cm, err_planar_cm, lateral_clearance_cm, "lateral_pose_error_exceeded_tolerance"

    return target_side_hit, 1, err_x_cm, err_y_cm, err_planar_cm, lateral_clearance_cm, "ok"


class BenchmarkHarness(Node):
    def __init__(self):
        super().__init__("paired_benchmark_harness")
        self.bridge = CvBridge()
        self.latest_img = None
        self.clip_action = None

        self.create_subscription(Image, "/camera/image_raw", self.img_cb, 10)
        self.create_subscription(PoseStamped, "/vla/grasp_action", self.act_cb, 10)
        self.pub_instr = self.create_publisher(String, "/vla/instruction", 10)

        self.cli_spawn = self.create_client(SpawnEntity, "/world/cup_table_world/create")
        self.cli_del = self.create_client(DeleteEntity, "/world/cup_table_world/remove")
        self.cli_pose = self.create_client(SetEntityPose, "/world/cup_table_world/set_pose")

    def img_cb(self, msg: Image):
        self.latest_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def act_cb(self, msg: PoseStamped):
        self.clip_action = msg

    def call_srv(self, cli, req):
        if cli.wait_for_service(timeout_sec=1.5):
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=1.0)

    def clear_scene(self):
        for name in ["cup_small", "cup_medium", "cup_large", "bench_target", "bench_distractor"]:
            req = DeleteEntity.Request()
            req.entity.name = name
            req.entity.type = Entity.MODEL
            self.call_srv(self.cli_del, req)

    def spawn_scene(self, scene: dict):
        self.clear_scene()
        rgba = COLORS[scene["color"]][0]

        for name, shp, diam, hgt, px, py in [
            ("bench_target", scene["shape"], scene["diameter_cm"], scene["height_cm"], scene["target_x_m"], scene["target_y_m"]),
            ("bench_distractor", scene["dist_shape"], scene["dist_diam_cm"], scene["dist_height_cm"], scene["dist_x_m"], scene["dist_y_m"]),
        ]:
            req = SpawnEntity.Request()
            req.entity_factory.name = name
            req.entity_factory.sdf = build_sdf(name, shp, diam, hgt, rgba)
            req.entity_factory.pose.position.x = float(px)
            req.entity_factory.pose.position.y = float(py)
            req.entity_factory.pose.position.z = float(TABLE_Z + (hgt / 100.0) / 2.0)
            req.entity_factory.pose.orientation.w = 1.0
            self.call_srv(self.cli_spawn, req)

        for _ in range(8):
            rclpy.spin_once(self, timeout_sec=0.04)

    def detect_hsv_proposals(self, bgr: np.ndarray, color: str, seed: int):
        rng = np.random.default_rng(seed)
        noisy = np.clip(bgr.astype(np.float32) + rng.normal(0.0, 8.0, bgr.shape) + 10.0, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(noisy, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low, high in COLORS[color][1]:
            mask |= cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        proposals = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 120:
                continue
            perim = cv2.arcLength(cnt, True)
            circularity = (4.0 * math.pi * area / (perim ** 2)) if perim > 0 else 0.0
            x, y, w, h = cv2.boundingRect(cnt)
            proposals.append({
                "bbox": (x, y, w, h),
                "area": area,
                "circularity": circularity,
                "cx": x + w / 2.0,
                "cy": y + h / 2.0,
            })
        return proposals

    def run_single_trial(self, method: str, scene: dict, clip_proc=None):
        if method == "oracle":
            t0 = time.perf_counter()
            pred_x, pred_y = scene["target_x_m"], scene["target_y_m"]
            g_cmd = float(np.clip(scene["diameter_cm"] + 0.8, G_MIN_CM, G_MAX_CM))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return pred_x, pred_y, g_cmd, lat_ms, 0.5, 1.0

        self.spawn_scene(scene)
        while self.latest_img is None:
            rclpy.spin_once(self, timeout_sec=0.05)

        proc = psutil.Process(clip_proc.pid) if clip_proc else psutil.Process(os.getpid())
        proc.cpu_percent(interval=None)
        t0 = time.perf_counter()

        if method in ("clip_bt", "clip_fixed_max"):
            self.clip_action = None
            msg = String()
            msg.data = scene["prompt"]
            self.pub_instr.publish(msg)

            while self.clip_action is None and (time.perf_counter() - t0) < 2.0:
                rclpy.spin_once(self, timeout_sec=0.01)

            lat_ms = (time.perf_counter() - t0) * 1000.0
            cpu_pct = proc.cpu_percent(interval=None)
            if self.clip_action is not None:
                pred_x = float(self.clip_action.pose.position.x)
                pred_y = float(self.clip_action.pose.position.y)
                g_cmd = G_MAX_CM if method == "clip_fixed_max" else float(np.clip(self.clip_action.pose.position.z * 100.0, G_MIN_CM, G_MAX_CM))
                conf = 0.78
            else:
                pred_x, pred_y, g_cmd, conf = 0.50, 0.0, G_MAX_CM, 0.0
            return pred_x, pred_y, g_cmd, lat_ms, cpu_pct, conf

        proposals = self.detect_hsv_proposals(self.latest_img, scene["color"], scene["seed"])
        if not proposals:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return 0.50, 0.0, G_MAX_CM, lat_ms, proc.cpu_percent(interval=None), 0.0

        if method == "contour_shape":
            want_cyl = scene["shape"] == "cylinder"
            chosen = max(proposals, key=lambda p: p["circularity"] if want_cyl else -p["circularity"])
            conf = float(np.clip(chosen["circularity"], 0.0, 1.0))
        else:
            chosen = max(proposals, key=lambda p: p["area"])
            conf = 0.50

        pred_x, pred_y = project_pixel_to_world(chosen["cx"], chosen["cy"])
        if method == "fixed_min":
            g_cmd = 6.5
        elif method == "fixed_max":
            g_cmd = 9.5
        elif method == "lookup_table":
            g_cmd = {"red": 6.5, "green": 8.0, "blue": 9.0}[scene["color"]]
        else:
            g_cmd = estimate_width_cm(chosen["bbox"][2], pred_x)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        cpu_pct = proc.cpu_percent(interval=None)
        return pred_x, pred_y, g_cmd, lat_ms, cpu_pct, conf


def compute_wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1)


def main():
    rclpy.init()
    node = BenchmarkHarness()
    scenes = generate_paired_scenes(NUM_TRIALS)

    print(">>> Iniciando no CLIP ViT-B/32 para ensaios pareados...")
    clip_proc = subprocess.Popen([
        "python3", str(ROOT_DIR / "src/scripts/vla_cup_node.py"),
        "--ros-args", "-p", "mode:=clip_bt"
    ])
    time.sleep(8.0)

    node.spawn_scene(scenes[0])
    time.sleep(1.0)

    csv_path = RESULTS_DIR / "benchmark_full_trials.csv"
    fieldnames = [
        "trial_id", "paired_seed", "method", "condition", "object_id", "shape", "diameter_cm",
        "target_x_m", "target_y_m", "pred_x_m", "pred_y_m", "err_x_cm", "err_y_cm",
        "err_planar_cm", "gripper_width_cm", "lateral_clearance_cm", "semantic_hit",
        "grasp_success", "failure_reason", "latency_ms", "cpu_pct", "clip_conf"
    ]

    all_rows = []
    trial_counter = 0

    for method in METHODS:
        print(f"\n=== Executando metodo: {method} (30 ensaios pareados) ===")
        for scene in scenes:
            trial_counter += 1
            pred_x, pred_y, g_cmd, lat_ms, cpu_pct, conf = node.run_single_trial(
                method, scene, clip_proc if method in ("clip_bt", "clip_fixed_max") else None
            )
            sem_hit, grasp_ok, ex, ey, ep, clear_cm, reason = evaluate_geometric_feasibility(
                scene, pred_x, pred_y, g_cmd
            )
            row = {
                "trial_id": trial_counter,
                "paired_seed": scene["seed"],
                "method": method,
                "condition": "paired_distractor_noise",
                "object_id": f"{scene['color']}_{scene['shape']}_{scene['diameter_cm']:.1f}cm",
                "shape": scene["shape"],
                "diameter_cm": scene["diameter_cm"],
                "target_x_m": scene["target_x_m"],
                "target_y_m": scene["target_y_m"],
                "pred_x_m": round(pred_x, 4),
                "pred_y_m": round(pred_y, 4),
                "err_x_cm": round(ex, 2),
                "err_y_cm": round(ey, 2),
                "err_planar_cm": round(ep, 2),
                "gripper_width_cm": round(g_cmd, 2),
                "lateral_clearance_cm": clear_cm,
                "semantic_hit": sem_hit,
                "grasp_success": grasp_ok,
                "failure_reason": reason,
                "latency_ms": round(lat_ms, 2),
                "cpu_pct": round(cpu_pct, 1),
                "clip_conf": round(conf, 3),
            }
            all_rows.append(row)
            print(f"[{trial_counter:3d}/240] {method:14s} | seed={scene['seed']} | hit={sem_hit} | ok={grasp_ok} | err={ep:5.2f}cm | lat={lat_ms:6.1f}ms")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    stats = {}
    for method in METHODS:
        sub = [r for r in all_rows if r["method"] == method]
        n = len(sub)
        k = sum(int(r["grasp_success"]) for r in sub)
        sem = sum(int(r["semantic_hit"]) for r in sub)
        ci_low, ci_high = compute_wilson_ci(k, n)
        sem_errs = [float(r["err_planar_cm"]) for r in sub if int(r["semantic_hit"]) == 1]
        lats = [float(r["latency_ms"]) for r in sub]
        cpus = [float(r["cpu_pct"]) for r in sub]

        stats[method] = {
            "n": n,
            "geometric_grasp_feasibility_success": k,
            "geometric_grasp_feasibility_rate_pct": round(100.0 * k / n, 1),
            "wilson_95_ci_pct": [ci_low, ci_high],
            "target_side_hit_count": sem,
            "target_side_hit_rate_pct": round(100.0 * sem / n, 1),
            "conditional_feasibility_given_hit_pct": round(100.0 * k / sem, 1) if sem else 0.0,
            "planar_error_given_hit_mean_cm": round(float(np.mean(sem_errs)), 2) if sem_errs else 0.0,
            "planar_error_given_hit_std_cm": round(float(np.std(sem_errs)), 2) if sem_errs else 0.0,
            "latency_mean_ms": round(float(np.mean(lats)), 1),
            "latency_median_ms": round(float(np.median(lats)), 1),
            "cpu_mean_pct": round(float(np.mean(cpus)), 1),
        }

    with open(RESULTS_DIR / "summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    clip_proc.terminate()
    clip_proc.wait()
    node.destroy_node()
    rclpy.shutdown()
    print(f"\n>>> BENCHMARK CONCLUIDO! {len(all_rows)} ensaios salvos em {csv_path}")


if __name__ == "__main__":
    main()
