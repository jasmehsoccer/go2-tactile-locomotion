# Complete Setup Instructions for Isaac-Wild-Go2

This guide will walk you through setting up the Isaac-Wild-Go2 project from scratch on a Linux system with NVIDIA GPU support.

## Prerequisites

Before starting, ensure you have:

- **Linux OS** (Ubuntu 20.04 or 22.04 recommended)
- **NVIDIA GPU** with CUDA support (required for IsaacGym)
- **CUDA Toolkit** (11.0 or later)
- **Python 3.8** (required, not 3.9+)
- **Conda** or **Miniconda** installed
- **Git** installed
- **Internet connection** for downloading dependencies

## Step 1: System Dependencies

Install required system packages:

```bash
# Update package list
sudo apt update

# Install essential build tools
sudo apt install -y build-essential cmake git

# Install Boost and LCM (required for Go2 SDK)
sudo apt install -y libboost-all-dev liblcm-dev

# Install other dependencies
sudo apt install -y libgl1-mesa-glx libegl1-mesa libxrandr2 libxss1 libxcursor1 libxinerama1 libxi6 libglu1-mesa
```

## Step 2: Clone the Repository

```bash
# Clone the repository
git clone <repository-url>
cd isaac-wild-go2-4

# Or if you have the code already, navigate to the project directory
cd /path/to/isaac-wild-go2-4
```

## Step 3: Download and Install IsaacGym

IsaacGym Preview 4 is required. You need to download it from NVIDIA Developer Portal.

### 3.1 Download IsaacGym

1. Go to: https://developer.nvidia.com/isaac-gym
2. Sign up/login to NVIDIA Developer account
3. Download **IsaacGym Preview 4** (not Preview 3 or later versions)
4. The download will be a `.tar.gz` file (approximately 200MB)

### 3.2 Extract and Install IsaacGym

```bash
# Extract IsaacGym to the project root directory
# Replace 'IsaacGym_Preview_4_Package.tar.gz' with your actual filename
tar -xzf IsaacGym_Preview_4_Package.tar.gz

# This should create an 'isaacgym' directory in your project root
# Verify it exists:
ls -la isaacgym/

# Navigate to the Python package directory
cd isaacgym/python

# Install IsaacGym Python package
pip install -e .

# Go back to project root
cd ../..
```

### 3.3 Test IsaacGym Installation

```bash
# Test IsaacGym with a simple example
cd isaacgym/python/examples
python 1080_balls_of_solitude.py

# If you see a simulation window with balls, IsaacGym is working correctly!
# Press ESC or close the window to exit
# Note: You may see warnings about GPU utilization - this is normal for the test script
```

## Step 4: Create Conda Environment

```bash
# Create conda environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate isaac-wild

# Verify Python version (should be 3.8)
python --version
```

## Step 5: Install Python Dependencies

```bash
# Make sure you're in the project root directory
cd /path/to/isaac-wild-go2-4

# Install all Python packages from requirements.txt
pip install -r requirements.txt

# This may take 10-15 minutes depending on your internet speed
```

## Step 6: Install RSL-RL Library

RSL-RL is a reinforcement learning library used for DDPG training.

```bash
# Navigate to rsl_rl directory
cd extern/rsl_rl

# Install in development mode
pip install -e .

# Go back to project root
cd ../..
```

## Step 7: Build Go2 SDK Interface (Optional - Only if using real robot)

**Note:** This step is only required if you plan to use a real Go2 robot. For simulation-only, you can skip this step.

```bash
# Navigate to go2_sdk directory
cd extern/go2_sdk

# Create build directory
mkdir -p build
cd build

# Configure with CMake
cmake ..

# Build the library
make -j$(nproc)

# Move built libraries to project root (if needed)
# mv go2_interface* ../../..

# Go back to project root
cd ../../..
```

## Step 8: Fix NumPy Compatibility Issue

IsaacGym uses deprecated NumPy syntax. We need to fix this:

```bash
# Make sure you're in the project root
cd /path/to/isaac-wild-go2-4

# Run the fix script (if it exists)
python fix_numpy_compatibility.py

# OR manually fix it:
# Find the torch_utils.py file
find . -name "torch_utils.py" -path "*/isaacgym/*" | head -1

# Replace np.float with float (replace PATH with actual path from above)
sed -i 's/np\.float/float/g' ./isaacgym/python/isaacgym/torch_utils.py
```

## Step 9: Set Environment Variables

Add these to your `~/.bashrc` or run them in your terminal:

```bash
# Set PYTHONPATH to include project root and external libraries
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export PYTHONPATH="${PYTHONPATH}:$(pwd)/extern/go2_sdk"
export PYTHONPATH="${PYTHONPATH}:$(pwd)/extern/rsl_rl"

# For CUDA (adjust version if needed)
export CUDA_HOME=/usr/local/cuda
export PATH=${CUDA_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
```

**To make these permanent**, add them to your `~/.bashrc`:

```bash
echo 'export PYTHONPATH="${PYTHONPATH}:$(pwd)"' >> ~/.bashrc
echo 'export PYTHONPATH="${PYTHONPATH}:$(pwd)/extern/go2_sdk"' >> ~/.bashrc
echo 'export PYTHONPATH="${PYTHONPATH}:$(pwd)/extern/rsl_rl"' >> ~/.bashrc
source ~/.bashrc
```

## Step 10: Verify Installation

Run a quick test to verify everything is set up correctly:

```bash
# Activate conda environment
conda activate isaac-wild

# Make sure you're in project root
cd /path/to/isaac-wild-go2-4

# Set PYTHONPATH for this session
export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl

# Test Python imports
python -c "import isaacgym; import torch; import cvxpy; print('All imports successful!')"

# If you see "All imports successful!", you're good to go!
```

## Step 11: Run Training

Now you can start training the DDPG agent:

```bash
# Make sure conda environment is activated
conda activate isaac-wild

# Navigate to project root
cd /path/to/isaac-wild-go2-4

# Set PYTHONPATH
export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl

# Run training with tactile sensing
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --show_gui=False \
    --record_videos=True \
    --logdir=logs \
    --experiment_name=tactile_sensing_training

# For training with GUI (to see the simulation):
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --show_gui=True \
    --record_videos=False \
    --logdir=logs \
    --experiment_name=tactile_sensing_training
```

## Common Issues and Solutions

### Issue 1: "ModuleNotFoundError: No module named 'isaacgym'"

**Solution:**
- Make sure IsaacGym is extracted in the project root directory
- Verify you ran `pip install -e .` in `isaacgym/python/`
- Check that `isaacgym` directory exists in project root

### Issue 2: "AttributeError: module 'numpy' has no attribute 'float'"

**Solution:**
- Run the NumPy compatibility fix (Step 8)
- Or manually edit `isaacgym/python/isaacgym/torch_utils.py` and replace `np.float` with `float`

### Issue 3: "ImportError: PyTorch was imported before isaacgym modules"

**Solution:**
- This is a known IsaacGym requirement
- Make sure `isaacgym` is imported before `torch` in your scripts
- The training script should already handle this correctly

### Issue 4: "CUDA out of memory" or GPU errors

**Solution:**
- Reduce `--num_envs` to 1
- Close other GPU-intensive applications
- Check GPU memory: `nvidia-smi`

### Issue 5: "Segmentation fault" when running

**Solution:**
- Make sure you're using Python 3.8 (not 3.9+)
- Verify IsaacGym is correctly installed
- Check that CUDA drivers are properly installed: `nvidia-smi`
- Try running with `--use_gpu=False` first to test

### Issue 6: "No module named 'ml_collections'"

**Solution:**
```bash
pip install ml_collections
```

### Issue 7: "Cannot find cvxpy" or cvxpy errors

**Solution:**
```bash
pip install cvxpy cvxopt
```

## Training Parameters

### Key Training Flags:

- `--config`: Path to configuration file (default: `src/configs/wild_env_config.py`)
- `--num_envs`: Number of parallel environments (default: 1, increase for faster training)
- `--use_gpu`: Use GPU acceleration (default: True)
- `--show_gui`: Show simulation window (default: False, set True for visualization)
- `--record_videos`: Record training videos (default: True)
- `--video_interval`: Record video every N iterations (default: 1000)
- `--logdir`: Directory to save logs (default: "logs")
- `--experiment_name`: Name for this training run
- `--enable_ha_teacher`: Enable HA-Teacher safety controller (default: False)
- `--load_checkpoint`: Path to checkpoint to resume training

### Example Training Commands:

**Basic training (no GUI, with videos):**
```bash
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --show_gui=False \
    --record_videos=True \
    --logdir=logs \
    --experiment_name=my_training_run
```

**Training with GUI (to watch the robot):**
```bash
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --show_gui=True \
    --record_videos=False \
    --logdir=logs \
    --experiment_name=visual_training
```

**Training with HA-Teacher safety controller:**
```bash
python src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --show_gui=False \
    --enable_ha_teacher=True \
    --logdir=logs \
    --experiment_name=safe_training
```

## Project Structure

```
isaac-wild-go2-4/
├── src/                    # Main source code
│   ├── configs/           # Configuration files
│   ├── envs/              # Environment definitions
│   ├── scripts/           # Training and evaluation scripts
│   ├── ha_teacher/        # HA-Teacher safety controller
│   ├── hp_student/        # HP-Student DDPG agent
│   └── coordinator/       # Control switching logic
├── extern/                # External dependencies
│   ├── rsl_rl/           # Reinforcement learning library
│   └── go2_sdk/          # Go2 robot SDK
├── resources/            # Robot models and assets
│   └── go2/              # Go2 robot URDF and meshes
├── logs/                 # Training logs (created during training)
├── isaacgym/             # IsaacGym installation (after Step 3)
├── environment.yml       # Conda environment definition
├── requirements.txt      # Python dependencies
└── README.md            # Project documentation
```

## Output and Logs

Training outputs will be saved to:
- `logs/<experiment_name>/<timestamp>/` - Main log directory
- `logs/<experiment_name>/<timestamp>/videos/` - Training videos (if enabled)
- `logs/<experiment_name>/<timestamp>/config.yaml` - Configuration used
- Checkpoints and model weights are saved automatically

## Next Steps

After successful setup:

1. **Run a test training** with `--num_envs=1` and `--show_gui=True` to verify everything works
2. **Monitor training** using TensorBoard (if configured)
3. **Check videos** in the `logs/` directory to see robot behavior
4. **Adjust hyperparameters** in `src/configs/wild_env_config.py` if needed

## Getting Help

If you encounter issues:

1. Check the "Common Issues and Solutions" section above
2. Verify all prerequisites are met
3. Ensure IsaacGym Preview 4 is correctly installed
4. Check that Python 3.8 is being used (not 3.9+)
5. Verify GPU and CUDA are working: `nvidia-smi`

## Notes

- **Python 3.8 is required** - IsaacGym Preview 4 does not work with Python 3.9+
- **IsaacGym Preview 4** is required - newer versions may not be compatible
- **GPU is highly recommended** - CPU-only mode is very slow
- **First run may be slow** - IsaacGym compiles shaders on first use
- **Training takes time** - DDPG training can take hours or days depending on your setup

Good luck with your training!

