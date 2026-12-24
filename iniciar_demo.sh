#!/bin/bash
pkill -9 -f "gz sim|ruby|parameter_bridge|vla_cup_node|demo_video_v3" 2>/dev/null
sleep 1

source /opt/ros/jazzy/setup.bash
source .venv/bin/activate

gz sim -r ./config/cup_table_world.sdf &
GZ_PID=$!
sleep 5

ros2 run ros_gz_bridge parameter_bridge \
  /camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image \
  /world/cup_table_world/create@ros_gz_interfaces/srv/SpawnEntity \
  /world/cup_table_world/remove@ros_gz_interfaces/srv/DeleteEntity \
  /world/cup_table_world/set_pose@ros_gz_interfaces/srv/SetEntityPose &
BRIDGE_PID=$!
sleep 2

python3 ./src/scripts/demo_video_v3.py

echo "Simulacao concluida! Feche o Gazebo ou pressione Enter para encerrar tudo."
read -r
kill $BRIDGE_PID $GZ_PID 2>/dev/null
