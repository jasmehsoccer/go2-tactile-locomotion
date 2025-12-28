# Isaac-Wild-Go2

![PyTorch](https://img.shields.io/badge/PyTorch-3.2.6-red?logo=pytorch)
![Tensorflow](https://img.shields.io/badge/Tensorflow-2.11.0-orange?logo=tensorflow)
![IsaacGym](https://img.shields.io/badge/IsaacGym-Preview4-darkgrey?logo=isaacgym)
![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Linux](https://img.shields.io/badge/Linux-22.04-yellow?logo=linux)

---

This repo implements the **Runtime Learning Framework** on the Unitree-Go2 robot for the wild environments in Nivida
IsaacGym. In this framework, a closed-loop system is established for the quadruped robot by incorporating the *Sensing*,
*Navigation-Planning*, and *Locomotion Control* modules.
<p align="center">
 <img src="./docs/runtime-learning.png" height="460" alt="scene"/> 
 <br><b>Fig 1. Runtime Learning Framework -- A Close-loop System for the Quadruped Robot</b>
</p>

## 💡 User Guide

### ⚙️ Dependencies

* *Python - 3.8* (required, not 3.9+)
* *PyTorch - 2.1.2*
* *Isaac Gym - Preview 4* (required)
* *NVIDIA GPU* with CUDA support
* *Linux OS* (Ubuntu 20.04/22.04 recommended)

### 🔨 Quick Setup

**For detailed step-by-step instructions, see [SETUP_INSTRUCTIONS.md](SETUP_INSTRUCTIONS.md)**

#### Automated Setup (Recommended)

```bash
# Make setup script executable
chmod +x setup.sh

# Run automated setup
bash setup.sh
```

#### Manual Setup

1. **Install system dependencies:**
   ```bash
   sudo apt update
   sudo apt install -y build-essential cmake git libboost-all-dev liblcm-dev
   ```

2. **Download and install IsaacGym Preview 4:**
   - Download from: https://developer.nvidia.com/isaac-gym
   - Extract to project root: `tar -xzf IsaacGym_Preview_4_Package.tar.gz`
   - Install: `cd isaacgym/python && pip install -e .`

3. **Create conda environment:**
   ```bash
   conda env create -f environment.yml
   conda activate isaac-wild
   ```

4. **Install Python packages:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Install RSL-RL:**
   ```bash
   cd extern/rsl_rl && pip install -e . && cd ../..
   ```

6. **Fix NumPy compatibility:**
   ```bash
   python fix_numpy_compatibility.py
   ```

7. **Set environment variables:**
   ```bash
   export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl
   ```

8. **Run training:**
   ```bash
   python src/scripts/train.py \
       --config=src/configs/wild_env_config.py \
       --num_envs=1 \
       --use_gpu=True \
       --show_gui=False \
       --logdir=logs \
       --experiment_name=tactile_sensing_training
   ```

**See [SETUP_INSTRUCTIONS.md](SETUP_INSTRUCTIONS.md) for complete setup guide with troubleshooting.**

## Runtime Learning in the Wild

---

[//]: # (<p align="center">)
[//]: # ( <img src="./docs/scene.png" alt="rlm"/> )

### 📍 Navigation

**Map Generation Pipeline:** Exterioception (Depth) ➡ BEV Map ➡ Occupancy Map ➡ Cost Map

| BEV Map                                      | Occupancy Map                                      | Cost Map                                     |
|----------------------------------------------|----------------------------------------------------|----------------------------------------------|
| <img src="./docs/bev_map.png" height="330"/> | <img src="./docs/occupancy_map.png" height="330"/> | <img src="./docs/costmap.png" height="330"/> |

The quadruped robot navigates through the wild environment alongside all the waypoints:

```bash
python -m src.scripts.play --use_gpu=True --show_gui=True --num_envs=1
```

| Navigate in the Wild          | RGB Camera Image                           | Depth Camera Image                          |
|-------------------------------|--------------------------------------------|---------------------------------------------|
| <img src="./docs/nav.gif" alt="rlm"/> | <img src="./docs/nav_rgb.gif"  alt="rlm"/> | <img src="./docs/nav_depth.gif" alt="rlm"/> |

### 🦿 Locomotion

---


The locomotion control module provides real-time response in safety-critical systems, effectively
handling unforeseen incidents arising from unknown environments.


#### 1️⃣ Safety Assurance (Runtime Learning)

---

A key objective of this framework is to ensure the robot's safety during runtime learning, achieved through a
hybrid control system with a switching mechanism design:

🔹 when the robot base turns **Blue** ➡️ robot is controlled by **HP-Student**.

🔺 when the robot base turns **Red** ➡️ robot is controller by **HA-Teacher**.

| With Runtime-Learning Framework                         | Without the Framework                                 |
   |---------------------------------------------------------|-------------------------------------------------------|
| <img src="./docs/with-rlm.gif" height="245" alt="rlm"/> | <img src="./docs/wo-rlm.gif" height="245" alt="rlm"/> |

#### ️2️⃣ **Compare with Other Model-based Controller**

---

HA-Teacher is a real-time, physics-based safety controller utilizing a dynamic model (**Real-Time Patch**), holding
superior performance compared to safety controllers that rely on time-invariant (e.g., **Fixed**) models. The comparison
on wild, uneven terrain is demonstrated:

| Real-Time Patch (under random push)                         | Fixed Robot Model                                          |
|-------------------------------------------------------------|------------------------------------------------------------|
| <img src="./docs/rlm_go2_push.gif" height="245" alt="rlm"/> | <img src="./docs/fixed_model.gif" height="245" alt="rlm"/> |


## ⏳ To Do ##

<!-- * [x] Add BEV map to the repo -->
<!-- * [x] Fast Marching Method (FMM) implementation -->

* [ ] Code Refactorization
* [ ] Incorporate more challenging scenarios
    * [x] Dense forests (sandy terrain, trees)
    * [ ] inclined staircases, and rainy conditions
* [ ] Go2 real robot deployment
    * [ ] Gazebo real-time testing
    * [ ] ROS/ROS2 integration
* [ ] Restructure the code as FSM and add teleoperation (optional)
* [ ] Migration to Isaac-Lab

---

## 🏷️ Misc

---

- In order to plot the latest saved trajectory, run command `python -m src.utils.plot_trajectory`

---

## 📝 Citation

Please star or cite below papers if you find this repo helpful 🙏

```
@misc{cai2025runtimelearningquadrupedrobots,
      title={Runtime Learning of Quadruped Robots in Wild Environments}, 
      author={Yihao Cai and Yanbing Mao and Lui Sha and Hongpeng Cao and Marco Caccamo},
      year={2025},
      eprint={2503.04794},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2503.04794}, 
}
```

```
@article{10.1145/3744351,
author = {Cai, Yihao and Mao, Yanbing and Sha, Lui and Cao, Hongpeng and Caccamo, Marco},
title = {Runtime Learning Machine},
year = {2025},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
issn = {2378-962X},
url = {https://doi.org/10.1145/3744351},
doi = {10.1145/3744351},
journal = {ACM Trans. Cyber-Phys. Syst.},
keywords = {Runtime Learning, Safety, Phy-DRL, Real-time Patch, Unknown Unknowns, Sim2Real Gap}
}
```

---

## 🎉 Acknowledgments

Special thanks to the contributions from these repos:

- [rsl\_rl](https://github.com/leggedrobotics/rsl_rl.git): Template for standard Reinforcement Learning algorithms.
- [legged\_gym](https://github.com/leggedrobotics/legged_gym): Collection of simulation environments for legged robots.
- [cajun](https://github.com/yxyang/cajun): Some baseline code for model-based control of legged robots.
- [navigation-locomotion](https://github.com/MarkFzp/navigation-locomotion): Fast-Marching-Method and Motion Planning
