# CLIP-Guided Zero-Shot Perception for Adaptive Grasping in Behavior Trees (ROS 2)

Modular perception-action architecture in ROS 2 Jazzy and Gazebo Harmonic coupling zero-shot vision-language grounding (`openai/clip-vit-base-patch32`) with a reactive Behavior Tree and continuous parallel-jaw aperture control.

The perception node receives an RGB image and a natural-language instruction, ranks same-color candidate proposals with CLIP, estimates the planar target position through a **first-order small-angle planar projection**, and commands a continuous gripper aperture. A watchdog triggers a deterministic maximum-aperture contingency primitive (`9.5 cm`) if perception does not respond within `2.0 s`.

## Repository Structure

```text
config/
  cup_table_world.sdf          Gazebo Harmonic benchtop manipulation world
src/scripts/
  vla_cup_node.py              On-demand CLIP perception and planar projection
  robot_executor_node.py       Behavior Tree executor with 2.0 s timeout contingency
  run_full_benchmark.py        Automated 240-trial paired-seed benchmark and ablation suite
  demo_video_v3.py             Multi-object grasping and timeout contingency demonstration
  vla_gui_panel.py             Interactive GUI panel for manual instruction testing
results/
  benchmark_full_trials.csv    Raw per-trial benchmark logs (N = 240, 30 paired scenes x 8 methods)
  trials.csv                   Fault-injection and timeout-contingency logs
  summary_stats.json           Aggregated metrics and 95% Wilson confidence intervals
Media/
  video.mp4                    Simulation demonstration video
iniciar_demo.sh                Convenience launcher script for Gazebo, bridge, and demo
requirements.txt               Pinned Python dependencies
```

## Requirements

**Tested environment:**
- **OS:** Ubuntu 24.04.3 LTS
- **Middleware & Simulator:** ROS 2 Jazzy, Gazebo Harmonic (`gz-sim`)
- **Python:** 3.12.3
- **CPU:** 12th Gen Intel(R) Core(TM) i7-1255U (10 cores / 12 threads)
- **RAM:** 15.3 GB
- **GPU:** Not required (CPU-only execution)

**Install the pinned Python dependencies (with ROS 2 system packages enabled so `rclpy` and `cv_bridge` remain accessible):**
```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** The CLIP checkpoint `openai/clip-vit-base-patch32` is downloaded automatically by Hugging Face Transformers on first execution. Internet access is required for the first run unless the model is already cached locally.

## Quick Start: Reproducing the N = 240 Paired Benchmark

You can launch the full interactive demonstration stack at once with:
```bash
./iniciar_demo.sh
```

Or open three terminals from the repository root directory to reproduce the systematic benchmark:

**Terminal 1: Start Gazebo**
```bash
source /opt/ros/jazzy/setup.bash
gz sim -r config/cup_table_world.sdf
```

**Terminal 2: Start the ROS 2–Gazebo bridge**
```bash
source /opt/ros/jazzy/setup.bash
ros2 run ros_gz_bridge parameter_bridge \
  /camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image \
  /world/cup_table_world/create@ros_gz_interfaces/srv/SpawnEntity \
  /world/cup_table_world/remove@ros_gz_interfaces/srv/DeleteEntity \
  /world/cup_table_world/set_pose@ros_gz_interfaces/srv/SetEntityPose
```

**Terminal 3: Run the paired-seed benchmark**
```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
python3 src/scripts/run_full_benchmark.py
```

> **Warning:** Running `run_full_benchmark.py` overwrites the published `results/benchmark_full_trials.csv` and `results/summary_stats.json` files with newly generated logs.

The benchmark evaluates **eight methods** across **30 identical paired random scenes** (`paired_seed` `1001`–`1030`, `N = 240` trials total):
- `fixed_min`: selects the largest HSV proposal and commands a fixed `6.5 cm` aperture.
- `fixed_max`: selects the largest HSV proposal and commands a fixed `9.5 cm` aperture.
- `lookup_table`: selects the largest HSV proposal and maps object color to discrete apertures (`6.5 cm`, `8.0 cm`, or `9.0 cm`).
- `contour_shape`: ranks same-color HSV proposals using 2D isoperimetric circularity ($C = 4\pi A / P^2$, selecting highest circularity for cylinders and lowest for rectangular prisms) with continuous width sizing.
- `color_ablation`: selects the largest same-color HSV proposal without CLIP and applies continuous width sizing.
- `clip_fixed_max`: uses the same CLIP ViT-B/32 candidate ranking and planar projection as `clip_bt`, but locks the gripper aperture at `9.5 cm` (ablation control isolating continuous aperture sizing).
- `clip_bt`: proposed CLIP-guided candidate ranking, planar projection, and continuous gripper aperture control (`3.5`–`9.5 cm`).
- `oracle`: uses ground-truth target pose and diameter (bypassing the ROS 2 image pipeline) as an analytical physical upper bound (`90.0%`, limited only by the `10.0 cm` oversized cylinders).

## Timeout and Fault-Injection Logs

`results/trials.csv` contains execution records obtained when the perception node was terminated or failed to respond within the configured `2.0 s` watchdog limit (observed onset `2.02–2.47 s` under `0.5 s` polling). In these events, the executor records `fallback_triggered = 1` and commands the **maximum gripper aperture** (`9.5 cm`) at the workspace center to prevent executor deadlock.

To reproduce the multi-object demonstration and automated timeout contingency sequence (with Gazebo and `ros_gz_bridge` running):
```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
python3 src/scripts/demo_video_v3.py
```

To test manual fault injection during standalone execution with `robot_executor_node.py`, terminate the perception node while active:
```bash
pkill -f vla_cup_node.py
```

## Results Files

### `results/benchmark_full_trials.csv`
One row per benchmark trial, with **240 rows** in total (`30` paired scenes × `8` methods). Main fields:
- `trial_id`: global trial identifier (`1` to `240`)
- `paired_seed`: deterministic scene seed (`1001` to `1030`) shared across all eight methods
- `method`: evaluated method (`fixed_min`, `fixed_max`, `lookup_table`, `contour_shape`, `color_ablation`, `clip_fixed_max`, `clip_bt`, `oracle`)
- `condition`: experimental perturbation condition (`paired_distractor_noise`)
- `object_id`, `shape`, `diameter_cm`: target identifier, geometry (`cylinder` or `box`), and characteristic width (`cm`)
- `target_x_m`, `target_y_m`: ground-truth planar target position (`m`)
- `pred_x_m`, `pred_y_m`: predicted planar grasp position (`m`)
- `err_x_cm`, `err_y_cm`, `err_planar_cm`: planar localization errors (`cm`)
- `gripper_width_cm`: commanded gripper aperture (`3.5` to `9.5 cm`)
- `lateral_clearance_cm`: geometric clearance $(g_{\text{cmd}} - d) / 2$ between fingers and object (`cm`)
- `target_side_hit`: whether the predicted planar position was closer to the instructed target than to the same-color distractor (`1` or `0`)
- `grasp_success`: whether all analytical geometric grasp-feasibility criteria were satisfied (`1` or `0`), achieving `33.3%` (`10/30`) for `clip_bt` (`275.6 ms` mean / `216.2 ms` median latency; `719.7%` multicore CPU across 12 logical threads)
- `failure_reason`: recorded outcome (`ok`, `wrong_object_distractor`, `lateral_pose_error_exceeded_tolerance`, `aperture_too_small_or_exceeds_gmax`)
- `latency_ms`: perception cycle latency (`ms`)
- `cpu_pct`: measured process CPU utilization (`%`, summed across 12 logical threads)
- `clip_conf`: candidate-relative CLIP softmax score over the available proposals (or circularity score in `contour_shape`)

### `results/trials.csv`
Execution and fault-injection records, including timeout events (`timeout_2.02s` to `timeout_2.47s`), `fallback_triggered` activation, commanded aperture (`9.5 cm`), and final trial status.

### `results/summary_stats.json`
Aggregated geometric grasp-feasibility rates, target-side hit rates, conditional feasibility, planar error, latency (mean and median), CPU utilization, and 95% Wilson confidence intervals across all eight methods.

## Notes on Evaluation
- **Metric Separation:** Target-side selection (`target_side_hit`) and geometric grasp feasibility (`grasp_success`) are reported separately. A `target_side_hit` indicates that the predicted pose lies closer to the instructed target than to the distractor; it does not, by itself, establish crop identity or a successful physical grasp.
- **Analytical Geometric Feasibility Criteria:** In the `N = 240` benchmark, `grasp_success = 1` requires: (i) `target_side_hit = 1`, (ii) sufficient aperture margin $g_{\text{cmd}} \ge d + 0.15\text{ cm}$ within $g_{\max} = 9.5\text{ cm}$, and (iii) lateral and longitudinal alignment $|e_y| \le (g_{\text{cmd}} - d)/2$ and $|e_x| \le 2.2\text{ cm}$. Full kinematic lift trajectories in Gazebo are demonstrated separately in `robot_executor_node.py` and `demo_video_v3.py`.
- **Scene Perturbations:** Each paired scene randomizes object diameter (`4.0`–`8.8 cm`, plus `10.0 cm` oversized cylinders in 10% of trials to evaluate mechanical saturation beyond $g_{\max}$), geometry (`cylinder` vs. `box`), workspace coordinates, a same-color opposite-geometry distractor, Gaussian image noise ($\sigma = 8.0$), and brightness offset ($+10.0$).

## Licenses
- **Repository Source Code:** MIT License
- **OpenAI CLIP (`openai/clip-vit-base-patch32`):** MIT License
- **Scene-Aware Robot Behavior Tree Planner & BehaviorTree.CPP (architectural reference):** MIT License

Please consult the original repositories for complete third-party license texts.
