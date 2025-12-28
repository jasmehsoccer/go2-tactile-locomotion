# Setup Documentation Overview

This project has been prepared for deployment on IsaacGym. Below is an overview of the setup documentation files.

## Documentation Files

### 1. **SETUP_INSTRUCTIONS.md** (Start Here!)
**Complete step-by-step setup guide**

This is the main setup document with:
- Detailed prerequisites
- Step-by-step installation instructions
- Troubleshooting section
- Common issues and solutions
- Training command examples

**Use this if:** You're setting up for the first time or need detailed instructions.

### 2. **QUICK_START.md**
**Condensed setup guide for experienced users**

Quick reference with:
- Essential commands only
- 5-minute setup guide
- Common training commands
- Quick troubleshooting

**Use this if:** You're familiar with IsaacGym and just need a quick reference.

### 3. **SETUP_CHECKLIST.md**
**Interactive checklist for setup verification**

Useful for:
- Tracking setup progress
- Ensuring nothing is missed
- Verification steps
- Troubleshooting checklist

**Use this if:** You want to ensure all steps are completed correctly.

### 4. **setup.sh**
**Automated setup script**

Bash script that automates:
- System dependency installation
- Conda environment creation
- Python package installation
- IsaacGym installation
- NumPy compatibility fix
- Environment variable setup
- Installation verification

**Use this if:** You want automated setup (recommended for first-time setup).

**Usage:**
```bash
chmod +x setup.sh
bash setup.sh
```

### 5. **fix_numpy_compatibility.py**
**NumPy compatibility fix script**

Fixes the deprecated `np.float` issue in IsaacGym that causes errors with newer NumPy versions.

**Usage:**
```bash
python fix_numpy_compatibility.py
```

## Recommended Setup Path

### For First-Time Setup:

1. **Read** `SETUP_INSTRUCTIONS.md` to understand the process
2. **Use** `setup.sh` for automated setup (or follow manual steps)
3. **Check** `SETUP_CHECKLIST.md` to verify completion
4. **Reference** `QUICK_START.md` for quick commands

### For Experienced Users:

1. **Use** `setup.sh` for automated setup
2. **Reference** `QUICK_START.md` for commands

## Key Requirements

Before starting setup, ensure you have:

- ✅ **Linux OS** (Ubuntu 20.04/22.04)
- ✅ **NVIDIA GPU** with CUDA
- ✅ **Python 3.8** (not 3.9+)
- ✅ **IsaacGym Preview 4** downloaded
- ✅ **Conda/Miniconda** installed
- ✅ **Internet connection**

## Quick Setup Commands

```bash
# 1. Install system dependencies
sudo apt install -y build-essential cmake git libboost-all-dev liblcm-dev

# 2. Extract IsaacGym (if you have it)
tar -xzf IsaacGym_Preview_4_Package.tar.gz

# 3. Run automated setup
bash setup.sh

# OR follow manual steps in SETUP_INSTRUCTIONS.md
```

## Training Command

After setup is complete:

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
    --experiment_name=tactile_sensing_training
```

## Project Structure

```
isaac-wild-go2-4/
├── SETUP_INSTRUCTIONS.md      # Main setup guide
├── QUICK_START.md             # Quick reference
├── SETUP_CHECKLIST.md         # Setup checklist
├── SETUP_README.md            # This file
├── setup.sh                   # Automated setup script
├── fix_numpy_compatibility.py # NumPy fix script
├── README.md                  # Project overview
├── environment.yml            # Conda environment
├── requirements.txt           # Python dependencies
├── src/                       # Source code
├── extern/                    # External libraries
├── resources/                 # Robot assets
└── logs/                      # Training outputs (created during training)
```

## Getting Help

1. **Setup Issues:** See troubleshooting in `SETUP_INSTRUCTIONS.md`
2. **Quick Reference:** Check `QUICK_START.md`
3. **Verification:** Use `SETUP_CHECKLIST.md`
4. **Common Errors:** See "Common Issues" section in `SETUP_INSTRUCTIONS.md`

## Important Notes

- ⚠️ **Python 3.8 is required** - IsaacGym Preview 4 doesn't work with Python 3.9+
- ⚠️ **IsaacGym Preview 4** is required - newer versions may not be compatible
- ⚠️ **GPU is highly recommended** - CPU-only mode is very slow
- ⚠️ **First run may be slow** - IsaacGym compiles shaders on first use

## Next Steps

After successful setup:

1. Run a test training with `--show_gui=True` to verify everything works
2. Check training logs in `logs/` directory
3. Review training videos (if enabled)
4. Adjust hyperparameters in config files if needed
5. Start your full training run

Good luck with your setup!

