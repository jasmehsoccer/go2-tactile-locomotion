#!/usr/bin/env python3
"""
Simple training script for GO2 Wild Robot with informative console outputs.
This script demonstrates how to run training headlessly with clear performance metrics.
"""

import os
import sys
import subprocess
from datetime import datetime

def print_training_instructions():
    """Print clear instructions for running training."""
    print("\n" + "="*80)
    print("🎯 GO2 WILD ROBOT TRAINING INSTRUCTIONS")
    print("="*80)
    print("This script will help you run training with informative console outputs.")
    print("\n📋 Available Training Options:")
    print("1. DDPG Training (Recommended for continuous control)")
    print("2. PPO Training (Alternative policy gradient method)")
    print("\n🔧 Training Features:")
    print("✅ Headless training (no GUI, no video recording)")
    print("✅ Informative console outputs with emojis")
    print("✅ Tactile performance metrics")
    print("✅ HA-Teacher status monitoring")
    print("✅ Robot performance tracking")
    print("✅ Reward breakdown analysis")
    print("="*80)

def run_ddpg_training():
    """Run DDPG training with informative outputs."""
    print("\n🚀 Starting DDPG Training...")
    print("-" * 50)
    
    # Command to run DDPG training
    cmd = [
        "python3", "src/scripts/train.py",
        "--config=src/configs/wild_env_config.py",
        "--num_envs=1",
        "--use_gpu=True",
        "--enable_ha_teacher=True",
        "--show_gui=False",  # Headless mode
        "--experiment_name=ddpg_tactile_training"
    ]
    
    print(f"📝 Command: {' '.join(cmd)}")
    print("\n⏳ Starting training in 3 seconds...")
    
    try:
        # Run the training
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\n🎉 DDPG Training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ DDPG Training failed with error: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return False

def run_ppo_training():
    """Run PPO training with informative outputs."""
    print("\n🚀 Starting PPO Training...")
    print("-" * 50)
    
    # Command to run PPO training
    cmd = [
        "python3", "src/scripts/ppo/train.py",
        "--config=src/configs/wild_env_config.py",
        "--num_envs=1",
        "--use_gpu=True",
        "--enable_ha_teacher=True",
        "--show_gui=False",  # Headless mode
        "--experiment_name=ppo_tactile_training"
    ]
    
    print(f"📝 Command: {' '.join(cmd)}")
    print("\n⏳ Starting training in 3 seconds...")
    
    try:
        # Run the training
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\n🎉 PPO Training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ PPO Training failed with error: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return False

def main():
    """Main function to run training."""
    print_training_instructions()
    
    while True:
        print("\n🤔 Choose your training option:")
        print("1. Run DDPG Training")
        print("2. Run PPO Training")
        print("3. View training configuration")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "1":
            print("\n🎯 You selected DDPG Training")
            confirm = input("Proceed with DDPG training? (y/n): ").strip().lower()
            if confirm in ['y', 'yes']:
                run_ddpg_training()
            break
        elif choice == "2":
            print("\n🎯 You selected PPO Training")
            confirm = input("Proceed with PPO training? (y/n): ").strip().lower()
            if confirm in ['y', 'yes']:
                run_ppo_training()
            break
        elif choice == "3":
            print("\n📋 Training Configuration:")
            print("- Environment: GO2 Wild Robot with tactile sensors")
            print("- Algorithm: DDPG/PPO with HA-Teacher")
            print("- Mode: Headless (no GUI, no video recording)")
            print("- Features: Tactile feedback, terrain adaptation")
            print("- Output: Informative console metrics")
        elif choice == "4":
            print("\n👋 Goodbye! Training script exited.")
            break
        else:
            print("\n❌ Invalid choice. Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
