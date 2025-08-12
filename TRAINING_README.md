# GO2 Wild Robot Training Guide

## 🚀 Overview

This guide explains how to run training for the GO2 Wild Robot with informative console outputs, tactile performance monitoring, and headless operation (no GUI, no video recording).

## ✨ Features

- **Headless Training**: No GUI, no video recording, optimized for server/cloud environments
- **Informative Console Outputs**: Clear metrics with emojis and structured information
- **Tactile Performance Monitoring**: Real-time feedback on terrain adaptation
- **HA-Teacher Status**: Monitor when the safety system is active
- **Robot Performance Tracking**: Base height, speed, orientation tracking
- **Reward Breakdown**: Detailed analysis of reward components

## 🎯 Training Options

### 1. DDPG Training (Recommended)
- **Algorithm**: Deep Deterministic Policy Gradient
- **Best for**: Continuous control tasks, smooth locomotion
- **Script**: `src/scripts/train.py`

### 2. PPO Training
- **Algorithm**: Proximal Policy Optimization
- **Best for**: Policy gradient methods, stable learning
- **Script**: `src/scripts/ppo/train.py`

## 🚀 Quick Start

### Option 1: Simple Training Script
```bash
python3 src/scripts/run_training.py
```
This interactive script will guide you through the training options.

### Option 2: Direct Command Line
```bash
# DDPG Training
python3 src/scripts/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --enable_ha_teacher=True \
    --show_gui=False \
    --experiment_name=ddpg_tactile_training

# PPO Training
python3 src/scripts/ppo/train.py \
    --config=src/configs/wild_env_config.py \
    --num_envs=1 \
    --use_gpu=True \
    --enable_ha_teacher=True \
    --show_gui=False \
    --experiment_name=ppo_tactile_training
```

## 📊 Console Output Examples

### Training Header
```
================================================================================
🚀 GO2 WILD ROBOT TRAINING STARTED
================================================================================
📅 Start Time: 2024-01-15 14:30:25
🔧 Environment: GPU
🌍 Number of Environments: 1
👨‍🏫 HA-Teacher: ENABLED
🤖 Real Robot: NO
📺 GUI: DISABLED (Headless)
================================================================================
```

### Training Progress
```
🔄 TRAINING PROGRESS: 150/5000 (3.0%)
----------------------------------------
💰 Current Reward: 45.234
📊 Average Reward: 42.156
🎭 Actor Loss: 0.001234
🎯 Critic Loss: 0.002345
----------------------------------------
```

### Episode Summary
```
🎯 EPISODE 150 COMPLETE
======================================================================
📊 PERFORMANCE SUMMARY:
   📈 Base Height: 0.234m
   🏃 Forward Speed: 1.567m/s
   🔄 Orientation Error: 0.045

👆 TACTILE PERFORMANCE:
   • terrain_stability: 0.023
   • safety_score: 95.0
   • stride_adaptation: 0.156
   • swing_adaptation: 0.234

👨‍🏫 HA-TEACHER STATUS: 🟢 ACTIVE

🎯 NAVIGATION PROGRESS:
   📍 Distance to Goal: 12.345m
======================================================================
```

## 🔧 Configuration

### Key Parameters
- `--show_gui=False`: Run headlessly (no GUI)
- `--enable_ha_teacher=True`: Enable safety monitoring
- `--num_envs=1`: Number of parallel environments
- `--use_gpu=True`: Use GPU acceleration
- `--experiment_name`: Custom name for logging

### Environment Features
- **Tactile Sensors**: Terrain-aware locomotion
- **HA-Teacher**: Safety-critical system monitoring
- **Adaptive Gait**: Terrain-based gait adjustment
- **Path Planning**: Camera-based navigation

## 📁 Output Structure

```
logs/
└── ddpg_tactile_training/
    └── 2024_01_15_14_30_25/
        ├── config.yaml
        ├── checkpoint_*.pt
        └── training_logs/
```

## 🎮 Training Commands

### Basic Training
```bash
# Start DDPG training
python3 src/scripts/train.py --show_gui=False

# Start PPO training  
python3 src/scripts/ppo/train.py --show_gui=False
```

### Advanced Training
```bash
# With custom configuration
python3 src/scripts/train.py \
    --config=src/configs/custom_config.py \
    --num_envs=4 \
    --enable_ha_teacher=True \
    --show_gui=False \
    --experiment_name=multi_env_training

# Load from checkpoint
python3 src/scripts/train.py \
    --load_checkpoint=logs/previous_run/checkpoint_1000.pt \
    --show_gui=False
```

## 📈 Monitoring Training

### Real-time Metrics
- **Robot Performance**: Base height, speed, orientation
- **Tactile Performance**: Terrain adaptation, safety scores
- **HA-Teacher Status**: Safety system activation
- **Reward Components**: Breakdown of reward sources

### Performance Indicators
- **Good Performance**: High rewards, stable base height, smooth locomotion
- **Poor Performance**: Low rewards, unstable base, frequent falls
- **Safety Issues**: HA-Teacher frequently active, high safety warnings

## 🛠️ Troubleshooting

### Common Issues
1. **CUDA Out of Memory**: Reduce `num_envs` or use CPU
2. **Training Divergence**: Check learning rates, reduce batch size
3. **Poor Performance**: Verify reward scales, check environment parameters

### Debug Mode
```bash
# Enable verbose logging
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python3 -u src/scripts/train.py --show_gui=False
```

## 🔍 Understanding Outputs

### Reward Components
- **Base Rewards**: Height tracking, velocity tracking, orientation
- **Tactile Rewards**: Terrain adaptation, safety compliance
- **HA-Teacher Rewards**: Safety constraint satisfaction

### Performance Metrics
- **Terrain Stability**: Lower values = more stable terrain
- **Safety Score**: 100% = no warnings, decreases with issues
- **Adaptation Metrics**: How much the robot adjusts to terrain

## 📚 Next Steps

1. **Start Training**: Use the simple training script
2. **Monitor Progress**: Watch console outputs for performance
3. **Analyze Results**: Check log files for detailed metrics
4. **Tune Parameters**: Adjust reward scales and learning rates
5. **Scale Up**: Increase environments for faster training

## 🆘 Support

For issues or questions:
1. Check console outputs for error messages
2. Verify configuration parameters
3. Ensure all dependencies are installed
4. Check GPU memory availability

---

**Happy Training! 🎉**
