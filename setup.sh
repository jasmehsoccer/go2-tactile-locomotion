#!/bin/bash

# Isaac-Wild-Go2 Automated Setup Script
# This script automates most of the setup process
# Run with: bash setup.sh

set -e  # Exit on error

echo "=========================================="
echo "Isaac-Wild-Go2 Setup Script"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if running on Linux
if [[ "$OSTYPE" != "linux-gnu"* ]]; then
    print_error "This script is designed for Linux. Please follow manual setup instructions."
    exit 1
fi

# Get project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

print_info "Project root: $PROJECT_ROOT"

# Step 1: Check for required commands
print_info "Step 1: Checking prerequisites..."

command -v python3 >/dev/null 2>&1 || { print_error "Python 3 is required but not installed. Aborting."; exit 1; }
command -v conda >/dev/null 2>&1 || { print_error "Conda is required but not installed. Aborting."; exit 1; }
command -v git >/dev/null 2>&1 || { print_error "Git is required but not installed. Aborting."; exit 1; }
command -v cmake >/dev/null 2>&1 || { print_warn "CMake not found. Installing..."; sudo apt-get update && sudo apt-get install -y cmake; }

print_info "Prerequisites check passed!"

# Step 2: Install system dependencies
print_info "Step 2: Installing system dependencies..."
print_warn "This requires sudo access. You may be prompted for your password."

sudo apt-get update
sudo apt-get install -y build-essential cmake git libboost-all-dev liblcm-dev \
    libgl1-mesa-glx libegl1-mesa libxrandr2 libxss1 libxcursor1 libxinerama1 libxi6 libglu1-mesa

print_info "System dependencies installed!"

# Step 3: Check for IsaacGym
print_info "Step 3: Checking for IsaacGym..."

if [ ! -d "isaacgym" ]; then
    print_warn "IsaacGym directory not found!"
    print_warn "Please download IsaacGym Preview 4 from: https://developer.nvidia.com/isaac-gym"
    print_warn "Extract it to this directory, then run this script again."
    print_warn ""
    print_warn "Or if you have the tar.gz file, extract it with:"
    print_warn "  tar -xzf IsaacGym_Preview_4_Package.tar.gz"
    read -p "Press Enter to continue after extracting IsaacGym, or Ctrl+C to exit..."
else
    print_info "IsaacGym directory found!"
fi

# Step 4: Create conda environment
print_info "Step 4: Creating conda environment..."

if conda env list | grep -q "^isaac-wild "; then
    print_warn "Conda environment 'isaac-wild' already exists."
    read -p "Do you want to remove it and recreate? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        conda env remove -n isaac-wild -y
        conda env create -f environment.yml
    else
        print_info "Using existing environment. Activating..."
        eval "$(conda shell.bash hook)"
        conda activate isaac-wild
    fi
else
    conda env create -f environment.yml
fi

print_info "Conda environment created/activated!"

# Step 5: Activate environment and install Python packages
print_info "Step 5: Installing Python packages..."

eval "$(conda shell.bash hook)"
conda activate isaac-wild

# Verify Python version
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
if [ "$PYTHON_VERSION" != "3.8" ]; then
    print_error "Python 3.8 is required, but found $PYTHON_VERSION"
    print_error "Please ensure the conda environment uses Python 3.8"
    exit 1
fi

print_info "Python version: $(python --version)"

# Install requirements
print_info "Installing Python packages from requirements.txt..."
pip install -r requirements.txt

print_info "Python packages installed!"

# Step 6: Install IsaacGym Python package
if [ -d "isaacgym/python" ]; then
    print_info "Step 6: Installing IsaacGym Python package..."
    cd isaacgym/python
    pip install -e .
    cd "$PROJECT_ROOT"
    print_info "IsaacGym Python package installed!"
else
    print_warn "IsaacGym Python directory not found. Skipping IsaacGym installation."
fi

# Step 7: Install RSL-RL
print_info "Step 7: Installing RSL-RL library..."
if [ -d "extern/rsl_rl" ]; then
    cd extern/rsl_rl
    pip install -e .
    cd "$PROJECT_ROOT"
    print_info "RSL-RL library installed!"
else
    print_warn "RSL-RL directory not found. Skipping."
fi

# Step 8: Fix NumPy compatibility
print_info "Step 8: Fixing NumPy compatibility issue..."

if [ -f "fix_numpy_compatibility.py" ]; then
    python fix_numpy_compatibility.py
    print_info "NumPy compatibility fix applied!"
elif [ -f "isaacgym/python/isaacgym/torch_utils.py" ]; then
    print_info "Applying manual NumPy fix..."
    sed -i 's/np\.float/float/g' isaacgym/python/isaacgym/torch_utils.py
    print_info "NumPy compatibility fix applied!"
else
    print_warn "Could not find files to fix NumPy compatibility. This may cause issues later."
fi

# Step 9: Build Go2 SDK (optional)
print_info "Step 9: Building Go2 SDK (optional, only needed for real robot)..."
read -p "Do you want to build Go2 SDK? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]] && [ -d "extern/go2_sdk" ]; then
    cd extern/go2_sdk
    mkdir -p build
    cd build
    cmake ..
    make -j$(nproc)
    cd "$PROJECT_ROOT"
    print_info "Go2 SDK built!"
else
    print_info "Skipping Go2 SDK build (not needed for simulation)."
fi

# Step 10: Set up environment variables
print_info "Step 10: Setting up environment variables..."

ENV_SETUP="
# Isaac-Wild-Go2 Environment Variables
export ISAAC_WILD_ROOT=\"$PROJECT_ROOT\"
export PYTHONPATH=\"\${PYTHONPATH}:\$ISAAC_WILD_ROOT\"
export PYTHONPATH=\"\${PYTHONPATH}:\$ISAAC_WILD_ROOT/extern/go2_sdk\"
export PYTHONPATH=\"\${PYTHONPATH}:\$ISAAC_WILD_ROOT/extern/rsl_rl\"
"

# Check if already in .bashrc
if grep -q "ISAAC_WILD_ROOT" ~/.bashrc 2>/dev/null; then
    print_warn "Environment variables already in ~/.bashrc"
else
    read -p "Add environment variables to ~/.bashrc? (Y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        echo "$ENV_SETUP" >> ~/.bashrc
        print_info "Environment variables added to ~/.bashrc"
        print_info "Run 'source ~/.bashrc' or restart terminal to apply."
    fi
fi

# Export for current session
eval "$ENV_SETUP"
print_info "Environment variables set for current session"

# Step 11: Verify installation
print_info "Step 11: Verifying installation..."

python -c "
import sys
print(f'Python version: {sys.version}')

try:
    import isaacgym
    print('✓ IsaacGym imported successfully')
except ImportError as e:
    print(f'✗ IsaacGym import failed: {e}')
    sys.exit(1)

try:
    import torch
    print(f'✓ PyTorch imported successfully (version: {torch.__version__})')
except ImportError as e:
    print(f'✗ PyTorch import failed: {e}')
    sys.exit(1)

try:
    import cvxpy
    print('✓ CVXPY imported successfully')
except ImportError as e:
    print(f'✗ CVXPY import failed: {e}')
    sys.exit(1)

try:
    import ml_collections
    print('✓ ml_collections imported successfully')
except ImportError as e:
    print(f'✗ ml_collections import failed: {e}')
    sys.exit(1)

print('')
print('All critical imports successful!')
"

if [ $? -eq 0 ]; then
    print_info ""
    print_info "=========================================="
    print_info "Setup completed successfully!"
    print_info "=========================================="
    print_info ""
    print_info "Next steps:"
    print_info "1. Activate conda environment: conda activate isaac-wild"
    print_info "2. Set PYTHONPATH: export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl"
    print_info "3. Run training: python src/scripts/train.py --config=src/configs/wild_env_config.py --num_envs=1 --use_gpu=True --show_gui=False"
    print_info ""
    print_info "For detailed instructions, see SETUP_INSTRUCTIONS.md"
else
    print_error "Verification failed. Please check the errors above."
    exit 1
fi

