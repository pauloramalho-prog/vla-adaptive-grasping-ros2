# CLIP-Guided Zero-Shot Perception for Adaptive Grasping in Behavior Trees (ROS 2)

Modular perception-action architecture in ROS 2 Jazzy and Gazebo Harmonic coupling zero-shot vision-language grounding (`openai/clip-vit-base-patch32`) with a reactive Behavior Tree and continuous parallel-jaw aperture control.

The perception node receives an RGB image and a natural-language instruction, ranks same-color candidate objects with CLIP, estimates the planar target position through calibrated perspective projection, and commands a continuous gripper aperture. A watchdog triggers a deterministic geometric fallback if perception does not respond within 2.0 s.

## Repository Structure

```text
config/
  cup_table_world.sdf          Gazebo Harmonic benchtop manipulation world
src/scripts/
  vla_cup_node.py              On-demand CLIP perception and perspective projection
  robot_executor_node.py       Behavior Tree executor with 2.0 s timeout fallback
  run_full_benchmark.py        Automated 240-trial benchmark and ablation suite
  demo_video_v3.py             Multi-object grasping and timeout demonstration
results/
  benchmark_full_trials.csv    Raw per-trial benchmark logs (N = 240)
  trials.csv                   Fault-injection and timeout-fallback logs
  summary_stats.json           Aggregated metrics and 95% Wilson confidence intervals
Media/
  video.mp4                    Simulation demonstration video
iniciar_demo.sh                Automated launch script for Gazebo, bridge, and demo
requirements.txt               Pinned Python dependencies
```

## Requirements

**Tested environment:**
- **OS:** Ubuntu 24.04.5 LTS
- **Middleware & Simulator:** ROS 2 Jazzy, Gazebo Harmonic (`gz-sim`)
- **Python:** 3.12.3
- **CPU:** 12th Gen Intel(R) Core(TM) i7-1255U (10 cores / 12 threads)
- **RAM:** 15.3 GB
- **GPU:** Not required (CPU-only execution)

**Install the pinned Python dependencies:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** The CLIP checkpoint `openai/clip-vit-base-patch32` is downloaded automatically by Hugging Face Transformers on first execution. Internet access is required for the first run unless the model is already cached locally.

## Quick Start: Reproducing the N = 240 Benchmark

Open three terminals from the repository root directory:

**Terminal 1: Start Gazebo**
```bash
gz sim -r config/cup_table_world.sdf
```

**Terminal 2: Start the ROS 2–Gazebo bridge**
```bash
ros2 run ros_gz_bridge parameter_bridge \
  /camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image \
  /world/cup_table_world/create@ros_gz_interfaces/srv/SpawnEntity \
  /world/cup_table_world/remove@ros_gz_interfaces/srv/DeleteEntity \
  /world/cup_table_world/set_pose@ros_gz_interfaces/srv/SetEntityPose
```

**Terminal 3: Run the benchmark**
```bash
source .venv/bin/activate
python3 src/scripts/run_full_benchmark.py
```

The benchmark evaluates eight methods across 30 paired random scenes each (`N = 240` total):
- `fixed_min`: fixed 6.5 cm aperture
- `fixed_max`: fixed 9.5 cm aperture
- `lookup_table`: discrete color-to-aperture table
- `contour_shape`: 2D contour circularity baseline ($4\pi A / P^2$)
- `color_ablation`: HSV color matching without CLIP
- `clip_fixed_max`: CLIP-guided selection with fixed 9.5 cm aperture (ablation control)
- `clip_bt`: proposed CLIP-guided method
- `oracle`: exact target pose and diameter, used as a physical upper bound

The generated per-trial results are written to `results/benchmark_full_trials.csv` and `results/summary_stats.json`.

## Timeout and Fault-Injection Logs

`results/trials.csv` contains execution records obtained when the perception node was terminated or failed to respond within the 2.0 s watchdog limit. In these events, the executor records `fallback_triggered = 1` and commands the maximum safe gripper aperture of `9.5 cm`.

To reproduce the demonstration and automated timeout contingency sequence (with Gazebo and `ros_gz_bridge` running):
```bash
source .venv/bin/activate
python3 src/scripts/demo_video_v3.py
```

To test manual fault injection during standalone execution with `robot_executor_node.py`, terminate the perception node while active:
```bash
pkill -f vla_cup_node.py
```

## Results Files

### `results/benchmark_full_trials.csv`
One row per benchmark trial, with 240 rows in total. Main fields:
- `trial_id`: global trial identifier (1 to 240)
- `method`: evaluated method (`fixed_min`, `fixed_max`, `lookup_table`, `color_ablation`, `clip_bt`, `oracle`)
- `condition`: experimental perturbation condition (`random_distractor_noise`)
- `object_id`, `shape`, `diameter_cm`: target identifier, geometry (`cylinder` or `box`), and characteristic width
- `target_x_m`, `target_y_m`: ground-truth planar target position (m)
- `pred_x_m`, `pred_y_m`: predicted planar grasp position (m)
- `err_x_cm`, `err_y_cm`, `err_planar_cm`: planar localization errors (cm)
- `gripper_width_cm`: commanded gripper aperture (`3.5` to `9.5` cm)
- `lateral_clearance_cm`: geometric clearance between fingers and object
- `semantic_hit`: whether the predicted position was closer to the target than to the distractor (`1` or `0`)
- `grasp_success`: whether all geometric grasp-feasibility criteria were satisfied (steady-state CLIP latency: 893.6 ms mean / 887.0 ms median; 629.7% CPU) (`1` or `0`)
- `failure_reason`: recorded outcome (`ok`, `wrong_object_distractor`, `lateral_pose_error_exceeded_tolerance`, `aperture_too_small_or_exceeds_gmax`)
- `latency_ms`: perception cycle latency (ms)
- `cpu_pct`: measured process CPU utilization (%)
- `clip_conf`: semantic-selection confidence score

### `results/trials.csv`
Execution and fault-injection records, including timeout events (`timeout_2.02s` to `timeout_2.47s`), `fallback_triggered` activation, commanded aperture (`9.5 cm`), and final trial status.

### `results/summary_stats.json`
Aggregated success rates, semantic accuracy, conditional success, planar error, latency, CPU utilization, and 95% Wilson confidence intervals.

## Notes on Evaluation
- Semantic selection (`semantic_hit`) and grasp feasibility (`grasp_success`) are reported separately. A semantic hit indicates that the selected object was the instructed target; it does not, by itself, indicate a successful physical grasp.
- Systematic benchmark trials (`N = 240`) evaluate geometric grasp feasibility analytically from estimated poses and gripper tolerances, whereas full kinematic lift trajectories in Gazebo are executed in `robot_executor_node.py` and `demo_video_v3.py`.
- The benchmark varies object diameter and geometry, target position, same-color distractors, Gaussian image noise (`sigma = 8.0`), and brightness (`+10.0`). The 10.0 cm cylinder intentionally exceeds the 9.5 cm maximum gripper aperture.

## Licenses
- **OpenAI CLIP (`openai/clip-vit-base-patch32`):** MIT License
- **BehaviorTree.CPP:** MIT License
- **Scene-Aware Robot Behavior Tree Planner:** MIT License

Please consult the original repositories for the complete license texts.
