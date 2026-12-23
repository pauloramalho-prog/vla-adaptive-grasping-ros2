# Manipulação Robótica Adaptativa com Política Vision-Language-Action (VLA) no ROS 2 Jazzy

Projeto Final da disciplina **ESP004 — Sistemas Autônomos Robóticos** (PPGESP / IFBA — Vitória da Conquista, BA).

**Autores:**
* Paulo Mauricio Pereira Ramalho (`paulo.ramalho@ifba.edu.br`)
* Prof. Dr. José Alberto Díaz Amado (`jose_diaz@ifba.edu.br`)
* Prof. Dr. João Erivando Soares Marques (`erivando@ifba.edu.br`)

---

## 1. Descrição do Projeto
Extensão arquitetural do *Scene-Aware Robot Behavior Tree Planner* (`tasqsym`) no middleware **ROS 2 Jazzy**, integrando uma política leve *Vision-Language-Action* (VLA) baseada no encoder **CLIP** (executada em CPU) à habilidade de preensão (`Pick`). O sistema estima a pose 3D e ajusta proporcionalmente a abertura da garra para recipientes de dimensões variadas no **Gazebo Harmonic**, mantendo contingência (*fallback*) geométrica e preservando o tópico `/camera/image_raw` (15 Hz) para os nós `VisualCheck` do VLM.

---

## 2. Vídeo de Demonstração
* Arquivo disponível em `media/ESP004_Ramalho_Demo.mp4`.

---

## 3. Requisitos e Dependências
* **Sistema Operacional:** Ubuntu 24.04 LTS
* **Middleware:** ROS 2 Jazzy Jalisco
* **Simulador:** Gazebo Harmonic (`ros-jazzy-ros-gz`)
* **Python 3.12+** com as bibliotecas listadas em `requirements.txt`.

---

## 4. Instalação e Compilação

```bash
mkdir -p ~/robo_vla_ws/src
cd ~/robo_vla_ws/src
git clone https://github.com
cd ~/robo_vla_ws/src/vla-adaptive-grasping-ros2
pip install -r requirements.txt
cd ~/robo_vla_ws
colcon build --symlink-install
source install/setup.bash
```

---

## 5. Como Executar a Demonstração

1. **Terminal 1 — Simulador Gazebo Harmonic:**
   ```bash
   gz sim ~/vla-adaptive-grasping-ros2/config/cup_table_world.sdf
   ```

2. **Terminal 2 — Nó de inferência VLA (CLIP):**
   ```bash
   source ~/robo_vla_ws/install/setup.bash
   python3 ~/vla-adaptive-grasping-ros2/src/scripts/vla_cup_node.py
   ```

3. **Terminal 3 — Interface Gráfica de Seleção:**
   ```bash
   source ~/robo_vla_ws/install/setup.bash
   python3 ~/vla-adaptive-grasping-ros2/src/scripts/vla_gui_panel.py
   ```

---

## 6. Código de Terceiros e Contribuição Própria
* **Base de Terceiros:** *Scene-Aware Robot BT Planner* e *Robotics Task Sequencer System (`tasqsym`)* — Microsoft Corporation (Licença MIT) e modelo *CLIP* (OpenAI / Hugging Face, Licença MIT).
* **Contribuição Própria:** Nó de inferência VLA em CPU (`vla_cup_node.py`), executor robótico adaptativo (`robot_executor_node.py`), painel GUI (`vla_gui_panel.py`), refatoração da habilidade `Pick` com fallback geométrico e mundo Gazebo (`cup_table_world.sdf`).

1. Terminal 1: gz sim -r config/cup_table_world.sdf
2. Terminal 2: ros2 run ros_gz_bridge parameter_bridge /camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image /world/cup_table_world/create@ros_gz_interfaces/srv/SpawnEntity /world/cup_table_world/remove@ros_gz_interfaces/srv/DeleteEntity /world/cup_table_world/set_pose@ros_gz_interfaces/srv/SetEntityPose
3. Terminal 3: source ~/vla_env/bin/activate && python3 src/scripts/run_full_benchmark.py

## Licenses
- OpenAI CLIP (openai/clip-vit-base-patch32): MIT License.
- BehaviorTree.CPP / Scene-Aware BT Planner: MIT License.
