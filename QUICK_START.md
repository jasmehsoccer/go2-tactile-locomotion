# Quick Start Guide

This is a condensed guide for users who are familiar with IsaacGym and Python environments. For detailed instructions, see [SETUP_INSTRUCTIONS.md](SETUP_INSTRUCTIONS.md).

## Prerequisites Checklist

- [ ] Linux OS (Ubuntu 20.04/22.04)
- [ ] NVIDIA GPU with CUDA
- [ ] Python 3.8 (not 3.9+)
- [ ] Conda/Miniconda installed
- [ ] IsaacGym Preview 4 downloaded

## 5-Minute Setup

```bash
# 1. Install system dependencies
sudo apt install -y build-essential cmake git libboost-all-dev liblcm-dev

# 2. Extract IsaacGym (if you have it)
tar -xzf IsaacGym_Preview_4_Package.tar.gz

# 3. Create environment and install
conda env create -f environment.yml
conda activate isaac-wild
pip install -r requirements.txt

# 4. Install IsaacGym
cd isaacgym/python && pip install -e . && cd ../..

# 5. Install RSL-RL
cd extern/rsl_rl && pip install -e . && cd ../..

# 6. Fix NumPy compatibility
python fix_numpy_compatibility.py

# 7. Set PYTHONPATH
export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl
```

## Run Training

```bash
# Activate environment
conda activate isaac-wild

# Set PYTHONPATH
export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl

# Run training
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --show_gui=False \
    --logdir=logs \
    --experiment_name=my_training
```

## Common Commands

**Training with GUI (to watch robot):**
```bash
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --show_gui=True \
    --logdir=logs
```

**Training with HA-Teacher safety controller:**
```bash
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --enable_ha_teacher=True \
    --logdir=logs
```

**Resume from checkpoint:**
```bash
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --load_checkpoint=logs/experiment_name/timestamp/model_1000.pt \
    --logdir=logs
```

## Troubleshooting

**"ModuleNotFoundError: No module named 'isaacgym'"**
- Make sure IsaacGym is extracted in project root
- Run: `cd isaacgym/python && pip install -e .`

**"AttributeError: module 'numpy' has no attribute 'float'"**
- Run: `python fix_numpy_compatibility.py`

**"CUDA out of memory"**
- Reduce `--num_envs` to 1
- Close other GPU applications

**"ImportError: PyTorch was imported before isaacgym"**
- This is handled automatically in the code, but ensure `isaacgym` imports before `torch`

For more help, see [SETUP_INSTRUCTIONS.md](SETUP_INSTRUCTIONS.md).

