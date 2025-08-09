"""Configuration for tactile sensor integration and terrain-aware locomotion."""

from ml_collections import ConfigDict


def get_tactile_config():
    """Get tactile sensor configuration."""
    config = ConfigDict()
    
    # Tactile sensor parameters
    config.tactile_sensor = ConfigDict()
    config.tactile_sensor.max_force_threshold = 200.0  # N
    config.tactile_sensor.min_friction_threshold = 0.1
    config.tactile_sensor.force_noise_std = 5.0  # N
    config.tactile_sensor.friction_variation = 0.1
    
    # Terrain classification parameters
    config.terrain = ConfigDict()
    config.terrain.grid_size = 5.0  # meters
    config.terrain.classes = [
        'ice', 'wet_rock', 'loose_gravel', 'dry_grass', 'firm_soil', 'concrete'
    ]
    
    # Gait adaptation parameters
    config.gait_adaptation = ConfigDict()
    config.gait_adaptation.smoothing_factor = 0.1
    config.gait_adaptation.max_stride_scale = 1.5
    config.gait_adaptation.min_stride_scale = 0.5
    config.gait_adaptation.max_swing_scale = 1.5
    config.gait_adaptation.min_swing_scale = 0.8
    
    # Terrain-specific gait adjustments
    config.terrain_gait_adjustments = ConfigDict()
    
    # Ice terrain
    config.terrain_gait_adjustments.ice = ConfigDict()
    config.terrain_gait_adjustments.ice.stride_scale = 0.6
    config.terrain_gait_adjustments.ice.swing_height = 1.2
    config.terrain_gait_adjustments.ice.contact_time = 1.3
    
    # Wet rock terrain
    config.terrain_gait_adjustments.wet_rock = ConfigDict()
    config.terrain_gait_adjustments.wet_rock.stride_scale = 0.7
    config.terrain_gait_adjustments.wet_rock.swing_height = 1.1
    config.terrain_gait_adjustments.wet_rock.contact_time = 1.2
    
    # Loose gravel terrain
    config.terrain_gait_adjustments.loose_gravel = ConfigDict()
    config.terrain_gait_adjustments.loose_gravel.stride_scale = 0.8
    config.terrain_gait_adjustments.loose_gravel.swing_height = 1.05
    config.terrain_gait_adjustments.loose_gravel.contact_time = 1.1
    
    # Dry grass terrain
    config.terrain_gait_adjustments.dry_grass = ConfigDict()
    config.terrain_gait_adjustments.dry_grass.stride_scale = 0.9
    config.terrain_gait_adjustments.dry_grass.swing_height = 1.0
    config.terrain_gait_adjustments.dry_grass.contact_time = 1.0
    
    # Firm soil terrain
    config.terrain_gait_adjustments.firm_soil = ConfigDict()
    config.terrain_gait_adjustments.firm_soil.stride_scale = 1.0
    config.terrain_gait_adjustments.firm_soil.swing_height = 1.0
    config.terrain_gait_adjustments.firm_soil.contact_time = 1.0
    
    # Concrete terrain
    config.terrain_gait_adjustments.concrete = ConfigDict()
    config.terrain_gait_adjustments.concrete.stride_scale = 1.1
    config.terrain_gait_adjustments.concrete.swing_height = 0.95
    config.terrain_gait_adjustments.concrete.contact_time = 0.9
    
    # Safety parameters
    config.safety = ConfigDict()
    config.safety.ice_warning_threshold = 0.3
    config.safety.low_friction_warning_threshold = 0.2
    config.safety.high_force_warning_threshold = 180.0  # N
    
    # Reward weights for tactile components
    config.tactile_rewards = ConfigDict()
    config.tactile_rewards.terrain_adaptation = 0.3
    config.tactile_rewards.force_safety = 0.2
    config.tactile_rewards.friction_efficiency = 0.15
    config.tactile_rewards.gait_smoothness = 0.1
    
    # Terrain reward scaling
    config.terrain_reward_scaling = ConfigDict()
    config.terrain_reward_scaling.ice = 1.5
    config.terrain_reward_scaling.wet_rock = 1.3
    config.terrain_reward_scaling.loose_gravel = 1.2
    config.terrain_reward_scaling.dry_grass = 1.0
    config.terrain_reward_scaling.firm_soil = 1.0
    config.terrain_reward_scaling.concrete = 0.9
    
    return config


def get_enhanced_gait_config():
    """Get enhanced gait configuration with tactile feedback."""
    config = ConfigDict()
    
    # Base gait parameters
    config.stride_length = 0.3
    config.swing_height = 0.12
    config.contact_time = 0.5
    
    # Adaptive parameters
    config.adaptation = ConfigDict()
    config.adaptation.enabled = True
    config.adaptation.smoothing_factor = 0.1
    config.adaptation.update_frequency = 1  # Update every step
    
    # Terrain-specific parameters
    config.terrain_specific = ConfigDict()
    config.terrain_specific.enabled = True
    config.terrain_specific.min_stride = 0.15
    config.terrain_specific.max_stride = 0.45
    config.terrain_specific.min_swing = 0.08
    config.terrain_specific.max_swing = 0.18
    
    return config


def get_training_config_with_tactile():
    """Get training configuration that includes tactile observation dimensions."""
    config = ConfigDict()
    
    # Observation space dimensions
    config.obs_dim = ConfigDict()
    
    # Base observation dimensions (from original config)
    config.obs_dim.distance = 1
    config.obs_dim.yaw_difference = 1
    config.obs_dim.robot_state = 12  # tracking error [2:]
    
    # Tactile observation dimensions
    config.obs_dim.tactile = ConfigDict()
    config.obs_dim.tactile.ground_forces = 12  # 4 feet × 3D forces
    config.obs_dim.tactile.friction_coeffs = 4  # 4 feet × friction
    
    # Total observation dimension
    config.obs_dim.total = (
        config.obs_dim.distance + 
        config.obs_dim.yaw_difference + 
        config.obs_dim.robot_state + 
        config.obs_dim.tactile.ground_forces + 
        config.obs_dim.tactile.friction_coeffs
    )
    
    # Action space dimensions (unchanged)
    config.act_dim = 6
    
    # Training parameters
    config.training = ConfigDict()
    config.training.num_envs = 4096
    config.training.max_iterations = 1000
    config.training.episode_length = 1000
    
    # Learning rates
    config.learning = ConfigDict()
    config.learning.actor_lr = 3e-4
    config.learning.critic_lr = 3e-4
    
    return config
