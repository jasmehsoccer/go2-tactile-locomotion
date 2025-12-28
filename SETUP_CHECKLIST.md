# Setup Checklist

Use this checklist to ensure all setup steps are completed correctly.

## Pre-Setup

- [ ] **System Requirements**
  - [ ] Linux OS (Ubuntu 20.04/22.04)
  - [ ] NVIDIA GPU available
  - [ ] CUDA drivers installed (`nvidia-smi` works)
  - [ ] At least 20GB free disk space
  - [ ] Internet connection available

- [ ] **Software Prerequisites**
  - [ ] Conda/Miniconda installed
  - [ ] Git installed
  - [ ] CMake installed
  - [ ] Python 3.8 available (check with `python3 --version`)

## Step 1: System Dependencies

- [ ] Run: `sudo apt update`
- [ ] Run: `sudo apt install -y build-essential cmake git libboost-all-dev liblcm-dev`
- [ ] Verify installation: `cmake --version` shows version

## Step 2: Repository

- [ ] Repository cloned or code available
- [ ] Navigate to project directory: `cd isaac-wild-go2-4`
- [ ] Verify project structure exists (check for `src/`, `extern/`, `resources/` directories)

## Step 3: IsaacGym

- [ ] IsaacGym Preview 4 downloaded from NVIDIA Developer Portal
- [ ] IsaacGym extracted to project root: `tar -xzf IsaacGym_Preview_4_Package.tar.gz`
- [ ] Verify `isaacgym/` directory exists in project root
- [ ] Install IsaacGym: `cd isaacgym/python && pip install -e .`
- [ ] Test IsaacGym: `cd examples && python 1080_balls_of_solitude.py`
  - [ ] Simulation window appears (or runs without errors)

## Step 4: Conda Environment

- [ ] Create environment: `conda env create -f environment.yml`
- [ ] Activate environment: `conda activate isaac-wild`
- [ ] Verify Python version: `python --version` shows 3.8.x
- [ ] If Python version is wrong, recreate environment with Python 3.8

## Step 5: Python Packages

- [ ] Install requirements: `pip install -r requirements.txt`
- [ ] Wait for installation to complete (10-15 minutes)
- [ ] Verify key packages:
  - [ ] `python -c "import torch; print(torch.__version__)"` works
  - [ ] `python -c "import cvxpy; print('OK')"` works
  - [ ] `python -c "import ml_collections; print('OK')"` works

## Step 6: RSL-RL

- [ ] Navigate: `cd extern/rsl_rl`
- [ ] Install: `pip install -e .`
- [ ] Return to root: `cd ../..`
- [ ] Verify: `python -c "from rsl_rl import runners; print('OK')"` works

## Step 7: NumPy Compatibility Fix

- [ ] Run fix script: `python fix_numpy_compatibility.py`
- [ ] OR manually fix: `sed -i 's/np\.float/float/g' isaacgym/python/isaacgym/torch_utils.py`
- [ ] Verify fix applied (script should report success)

## Step 8: Environment Variables

- [ ] Set PYTHONPATH for current session:
  ```bash
  export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl
  ```
- [ ] (Optional) Add to `~/.bashrc` for persistence:
  ```bash
  echo 'export PYTHONPATH="${PYTHONPATH}:$(pwd)"' >> ~/.bashrc
  echo 'export PYTHONPATH="${PYTHONPATH}:$(pwd)/extern/go2_sdk"' >> ~/.bashrc
  echo 'export PYTHONPATH="${PYTHONPATH}:$(pwd)/extern/rsl_rl"' >> ~/.bashrc
  source ~/.bashrc
  ```

## Step 9: Verification

- [ ] Run verification test:
  ```bash
  python -c "
  import isaacgym
  import torch
  import cvxpy
  import ml_collections
  print('All imports successful!')
  "
  ```
- [ ] If all imports work, proceed to training test

## Step 10: Test Training Run

- [ ] Activate environment: `conda activate isaac-wild`
- [ ] Set PYTHONPATH: `export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl`
- [ ] Run short test (with GUI to verify):
  ```bash
  python src/scripts/train.py \
      --config=src/configs/wild_env_config.py \
      --num_envs=1 \
      --use_gpu=True \
      --show_gui=True \
      --record_videos=False \
      --logdir=logs \
      --experiment_name=test_run
  ```
- [ ] Verify:
  - [ ] No import errors
  - [ ] Simulation window appears (if `--show_gui=True`)
  - [ ] Robot loads and simulation starts
  - [ ] Training begins (you see iteration numbers)

## Optional: Go2 SDK (Only for Real Robot)

- [ ] Navigate: `cd extern/go2_sdk`
- [ ] Create build: `mkdir -p build && cd build`
- [ ] Configure: `cmake ..`
- [ ] Build: `make -j$(nproc)`
- [ ] Return: `cd ../../..`

## Troubleshooting Checklist

If something fails, check:

- [ ] Python version is exactly 3.8 (not 3.9+)
- [ ] IsaacGym Preview 4 (not Preview 3 or later versions)
- [ ] All system dependencies installed
- [ ] CUDA and GPU drivers working: `nvidia-smi`
- [ ] Conda environment activated
- [ ] PYTHONPATH set correctly
- [ ] NumPy compatibility fix applied
- [ ] No conflicting Python packages

## Success Criteria

Setup is complete when:

- ✅ All imports work without errors
- ✅ IsaacGym test example runs
- ✅ Training script starts without errors
- ✅ Simulation loads and robot appears
- ✅ Training iterations begin

## Next Steps After Setup

1. Run a full training session
2. Monitor training progress
3. Check logs in `logs/` directory
4. Review training videos (if enabled)
5. Adjust hyperparameters in config files if needed

## Getting Help

If you encounter issues:

1. Check [SETUP_INSTRUCTIONS.md](SETUP_INSTRUCTIONS.md) for detailed troubleshooting
2. Verify all checklist items are completed
3. Check error messages carefully
4. Ensure Python 3.8 and IsaacGym Preview 4 are used

---

**Note:** This checklist assumes you're setting up from scratch. If using the automated `setup.sh` script, many steps will be handled automatically.

