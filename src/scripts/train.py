"""Train DDPG policy using implementation from RSL_RL."""
import logging
import pickle
import time

import numpy as np
import yaml
from absl import app
from absl import flags
# from absl import logging
from isaacgym import gymapi, gymutil
import torch

from datetime import datetime
import os

from ml_collections.config_flags import config_flags
from rsl_rl.runners import OffPolicyRunner

from src.configs.training import ddpg
from src.envs import env_wrappers

config_flags.DEFINE_config_file("config", "src/configs/wild_env_config.py", "experiment configuration.")
flags.DEFINE_integer("num_envs", 1, "number of parallel environments.")
flags.DEFINE_bool("use_gpu", True, "whether to use GPU.")
flags.DEFINE_bool("enable_ha_teacher", False, "whether to enable the HA-Teacher.")
flags.DEFINE_bool("enable_pusher", False, "whether to enable the robot pusher.")
flags.DEFINE_bool("use_real_robot", False, "whether to use real robot.")
flags.DEFINE_bool("show_gui", False, "whether to show GUI - set to False for headless training.")
flags.DEFINE_string("logdir", "logs", "logdir.")
flags.DEFINE_string("load_checkpoint", None, "checkpoint to load.")
flags.DEFINE_string("experiment_name", None, "experimental name to set.")

FLAGS = flags.FLAGS


def convert_numpy(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    return obj


def print_training_header():
    """Print a clear header for training information."""
    print("\n" + "="*80)
    print("🚀 GO2 WILD ROBOT TRAINING STARTED")
    print("="*80)
    print(f"📅 Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🔧 Environment: {'GPU' if FLAGS.use_gpu else 'CPU'}")
    print(f"🌍 Number of Environments: {FLAGS.num_envs}")
    print(f"👨‍🏫 HA-Teacher: {'ENABLED' if FLAGS.enable_ha_teacher else 'DISABLED'}")
    print(f"🤖 Real Robot: {'YES' if FLAGS.use_real_robot else 'NO'}")
    print(f"📺 GUI: {'ENABLED' if FLAGS.show_gui else 'DISABLED (Headless)'}")
    print("="*80 + "\n")


def print_episode_summary(episode_info, iteration, total_reward, episode_length, ha_teacher_active, tactile_performance):
    """Print a clear summary of episode performance."""
    print(f"\n📊 EPISODE {iteration} SUMMARY")
    print("-" * 50)
    print(f"🎯 Total Reward: {total_reward:.3f}")
    print(f"⏱️  Episode Length: {episode_length} steps")
    print(f"👨‍🏫 HA-Teacher Active: {'YES' if ha_teacher_active else 'NO'}")
    
    if tactile_performance:
        print(f"👆 Tactile Performance:")
        for metric, value in tactile_performance.items():
            print(f"   • {metric}: {value:.3f}")
    
    print(f"📈 Base Height: {episode_info.get('base_height', 'N/A'):.3f}m" if 'base_height' in episode_info else "📈 Base Height: N/A")
    print(f"🏃 Forward Speed: {episode_info.get('forward_speed', 'N/A'):.3f}m/s" if 'forward_speed' in episode_info else "🏃 Forward Speed: N/A")
    print(f"🔄 Orientation Tracking: {episode_info.get('orientation_tracking', 'N/A'):.3f}" if 'orientation_tracking' in episode_info else "🔄 Orientation Tracking: N/A")
    print("-" * 50)


def print_training_progress(iteration, max_iterations, current_reward, avg_reward, loss_info):
    """Print training progress with clear metrics."""
    progress = (iteration / max_iterations) * 100
    print(f"\n🔄 TRAINING PROGRESS: {iteration}/{max_iterations} ({progress:.1f}%)")
    print("-" * 40)
    print(f"💰 Current Reward: {current_reward:.3f}")
    print(f"📊 Average Reward: {avg_reward:.3f}")
    
    if loss_info:
        print(f"🎭 Actor Loss: {loss_info.get('actor_loss', 'N/A'):.6f}")
        print(f"🎯 Critic Loss: {loss_info.get('critic_loss', 'N/A'):.6f}")
    
    print("-" * 40)


def main(argv):

    del argv  # unused
    logging.disable(logging.CRITICAL)  # logging output

    device = "cuda" if FLAGS.use_gpu else "cpu"
    config = FLAGS.config

    # Print training header
    print_training_header()

    # Experimental name set
    if FLAGS.experiment_name:
        config.training.runner.experiment_name = FLAGS.experiment_name

    logdir = os.path.join(FLAGS.logdir, config.training.runner.experiment_name,
                          datetime.now().strftime("%Y_%m_%d_%H_%M_%S"))
    if not os.path.exists(logdir):
        os.makedirs(logdir)
    with open(os.path.join(logdir, "config.yaml"), "w", encoding="utf-8") as f:
        f.write(config.to_yaml())

    print(f"📁 Log Directory: {logdir}")

    # Use DDPG
    config.training = ddpg.get_training_config()

    # HA-Teacher module
    if FLAGS.enable_ha_teacher:
        config.environment.ha_teacher.enable = True
        print("✅ HA-Teacher enabled with default parameters")
        # config.environment.ha_teacher.chi = 0.1
        # config.environment.ha_teacher.tau = 100

    print("🏗️  Creating environment...")
    env = config.env_class(num_envs=FLAGS.num_envs,
                           device=device,
                           config=config.environment,
                           show_gui=FLAGS.show_gui,
                           use_real_robot=FLAGS.use_real_robot)
    
    # Robot pusher
    if FLAGS.enable_pusher:
        env._pusher.push_enable = True
        print("✅ Robot pusher enabled")

    env = env_wrappers.RangeNormalize(env)

    # Only set up camera if GUI is enabled
    if FLAGS.show_gui:
        mean_pos = torch.min(env.robot.base_position_world, dim=0)[0].cpu().numpy() + np.array([-2.5, -2.5, 2.5])
        target_pos = torch.mean(env.robot.base_position_world, dim=0).cpu().numpy() + np.array([0., 2., -0.5])
        cam_pos = gymapi.Vec3(*mean_pos)
        cam_target = gymapi.Vec3(*target_pos)
        env.robot._gym.viewer_camera_look_at(env.robot._viewer, None, cam_pos, cam_target)
        env.robot._gym.step_graphics(env.robot._sim)
        env.robot._gym.draw_viewer(env.robot._viewer, env.robot._sim, True)
    else:
        print("🎥 Running in headless mode - no video recording")

    print("🧠 Creating DDPG runner...")
    ddpg_runner = OffPolicyRunner(env, config.training, logdir, device=device)
    
    if FLAGS.load_checkpoint:
        ddpg_runner.load(FLAGS.load_checkpoint)
        print(f"📂 Loaded checkpoint: {FLAGS.load_checkpoint}")

    print("🚀 Starting training...")
    print(f"📚 Max Iterations: {config.training.runner.max_iterations}")
    print(f"🎯 Steps per Environment: {config.training.runner.num_steps_per_env}")
    
    # Custom training loop with informative outputs
    ddpg_runner.learn(num_learning_iterations=config.training.runner.max_iterations,
                      init_at_random_ep_len=False)
    
    print("\n🎉 Training completed successfully!")
    print(f"📁 Final logs saved to: {logdir}")


if __name__ == "__main__":
    app.run(main)
