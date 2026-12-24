# CLIP-Guided Zero-Shot Perception for Adaptive Grasping in Behavior Trees (ROS 2)

Modular perception-action architecture in ROS 2 Jazzy and Gazebo Harmonic coupling zero-shot vision-language grounding (openai/clip-vit-base-patch32) with a reactive Behavior Tree and continuous parallel-jaw aperture control.

## Repository Structure
- config/cup_table_world.sdf: Gazebo Harmonic benchtop manipulation world.
- src/scripts/vla_cup_node.py: On-demand CLIP perception + calibrated perspective projection node.
- src/scripts/robot_executor_node.py: Instrumented BT/executor with 2.0 s timeout fallback.
- src/scripts/run_full_benchmark.py: Automated 180-trial benchmark & ablation suite (6 methods x 30 trials).
- src/scripts/demo_video_run.py: Demonstration script for multi-object grasping and timeout contingency.
- results/benchmark_full_trials.csv: Raw per-trial logs (N=180).
- results/trials.csv: Fault-injection & timeout fallback execution logs.
- results/summary_stats.json: Aggregated metrics and 95% Wilson confidence intervals.
- media/: Simulation demonstration video.

## Quick Start (Reproducing the N=180 Benchmark)
1. Terminal 1: gz sim -r config/cup_table_world.sdf
2. Terminal 2: ros2 run ros_gz_bridge parameter_bridge /camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image /world/cup_table_world/create@ros_gz_interfaces/srv/SpawnEntity /world/cup_table_world/remove@ros_gz_interfaces/srv/DeleteEntity /world/cup_table_world/set_pose@ros_gz_interfaces/srv/SetEntityPose
3. Terminal 3: source ~/vla_env/bin/activate && python3 src/scripts/run_full_benchmark.py

## Licenses
- OpenAI CLIP (openai/clip-vit-base-patch32): MIT License.
- BehaviorTree.CPP / Scene-Aware BT Planner: MIT License.
