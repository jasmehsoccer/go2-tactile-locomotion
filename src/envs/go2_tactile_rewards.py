"""Enhanced reward function incorporating tactile feedback for terrain-aware locomotion."""

import torch
import numpy as np
from typing import Dict, Any
from src.envs.go2_rewards import Go2Rewards


class Go2TactileRewards(Go2Rewards):
    """Extends Go2Rewards with tactile-driven reward components."""
    
    def __init__(self, env, reward_cfg):
        """Initialize tactile-enhanced rewards.
        
        Args:
            env: Environment instance
            reward_cfg: Reward configuration
        """
        super().__init__(env, reward_cfg)
        
        # Tactile reward weights
        self.tactile_reward_weights = reward_cfg.get('tactile_rewards', {
            'terrain_adaptation': 0.3,
            'force_safety': 0.2,
            'friction_efficiency': 0.15,
            'gait_smoothness': 0.1
        })
        
        # Terrain-specific reward scaling
        self.terrain_reward_scaling = {
            'ice': 1.5,        # Higher rewards for successful ice navigation
            'wet_rock': 1.3,   # Moderate rewards for slippery terrain
            'loose_gravel': 1.2,
            'dry_grass': 1.0,  # Baseline
            'firm_soil': 1.0,
            'concrete': 0.9    # Lower rewards for easy terrain
        }
        
        # Safety thresholds
        self.max_force_threshold = 200.0  # N
        self.min_friction_threshold = 0.1
        self.ice_friction_threshold = 0.3
        
    def compute_tactile_rewards(self) -> Dict[str, torch.Tensor]:
        """Compute tactile-driven reward components.
        
        Returns:
            Dictionary of tactile reward components
        """
        if not hasattr(self._env, '_tactile_sensor') or self._env._tactile_sensor is None:
            return {}
        
        tactile_sensor = self._env._tactile_sensor
        
        # Get tactile data
        ground_forces = tactile_sensor.ground_reaction_forces
        friction_coeffs = tactile_sensor.friction_coefficients
        terrain_classes = tactile_sensor.get_terrain_classification()
        
        # 1. Terrain Adaptation Reward
        terrain_adaptation_reward = self._compute_terrain_adaptation_reward(
            terrain_classes, friction_coeffs
        )
        
        # 2. Force Safety Reward
        force_safety_reward = self._compute_force_safety_reward(ground_forces)
        
        # 3. Friction Efficiency Reward
        friction_efficiency_reward = self._compute_friction_efficiency_reward(
            friction_coeffs, terrain_classes
        )
        
        # 4. Gait Smoothness Reward
        gait_smoothness_reward = self._compute_gait_smoothness_reward()
        
        return {
            'terrain_adaptation': terrain_adaptation_reward,
            'force_safety': force_safety_reward,
            'friction_efficiency': friction_efficiency_reward,
            'gait_smoothness': gait_smoothness_reward
        }
    
    def _compute_terrain_adaptation_reward(self, terrain_classes: torch.Tensor, 
                                         friction_coeffs: torch.Tensor) -> torch.Tensor:
        """Compute reward for adapting gait to terrain conditions.
        
        Args:
            terrain_classes: Terrain classification for each foot [num_envs, 4]
            friction_coeffs: Friction coefficients for each foot [num_envs, 4]
            
        Returns:
            Terrain adaptation reward [num_envs]
        """
        num_envs = terrain_classes.shape[0]
        reward = torch.zeros(num_envs, device=terrain_classes.device)
        
        # Get gait adjustments from adaptive gait generator
        if hasattr(self._env, '_gait_generator') and hasattr(self._env._gait_generator, 'get_terrain_aware_gait_state'):
            gait_state = self._env._gait_generator.get_terrain_aware_gait_state()
            
            # Reward for appropriate stride length adaptation
            stride_length = gait_state['stride_length']
            swing_height = gait_state['swing_height']
            
            # Check if gait parameters are appropriately adjusted for terrain
            for env_idx in range(num_envs):
                env_reward = 0.0
                
                for foot_idx in range(4):
                    terrain_class_idx = terrain_classes[env_idx, foot_idx]
                    friction = friction_coeffs[env_idx, foot_idx]
                    
                    # Get expected gait parameters for this terrain
                    expected_stride_scale = self._get_expected_stride_scale(terrain_class_idx)
                    expected_swing_scale = self._get_expected_swing_scale(terrain_class_idx)
                    
                    # Current gait parameters normalized by defaults
                                current_stride_scale = stride_length[env_idx, foot_idx] / self._env._gait_generator.default_stride_length
            current_swing_scale = swing_height[env_idx, foot_idx] / self._env._gait_generator.default_swing_height
                    
                    # Reward for matching expected adaptations
                    stride_match = 1.0 - torch.abs(current_stride_scale - expected_stride_scale)
                    swing_match = 1.0 - torch.abs(current_swing_scale - expected_swing_scale)
                    
                    env_reward += (stride_match + swing_match) / 2.0
                
                reward[env_idx] = env_reward / 4.0  # Average across feet
        
        return reward
    
    def _compute_force_safety_reward(self, ground_forces: torch.Tensor) -> torch.Tensor:
        """Compute reward for maintaining safe ground reaction forces.
        
        Args:
            ground_forces: Ground reaction forces [num_envs, 4, 3]
            
        Returns:
            Force safety reward [num_envs]
        """
        # Calculate force magnitude for each foot
        force_magnitudes = torch.norm(ground_forces, dim=2)  # [num_envs, 4]
        
        # Reward for staying below safety threshold
        max_forces = torch.max(force_magnitudes, dim=1)[0]  # [num_envs]
        
        # Exponential penalty for high forces
        safety_reward = torch.exp(-max_forces / self.max_force_threshold)
        
        return safety_reward
    
    def _compute_friction_efficiency_reward(self, friction_coeffs: torch.Tensor,
                                         terrain_classes: torch.Tensor) -> torch.Tensor:
        """Compute reward for efficient use of available friction.
        
        Args:
            friction_coeffs: Friction coefficients [num_envs, 4]
            terrain_classes: Terrain classifications [num_envs, 4]
            
        Returns:
            Friction efficiency reward [num_envs]
        """
        num_envs = friction_coeffs.shape[0]
        reward = torch.zeros(num_envs, device=friction_coeffs.device)
        
        # Get robot velocity for efficiency calculation
        robot_vel = self._env._robot.base_lin_vel  # [num_envs, 3]
        velocity_magnitude = torch.norm(robot_vel, dim=1)  # [num_envs]
        
        for env_idx in range(num_envs):
            env_reward = 0.0
            
            for foot_idx in range(4):
                friction = friction_coeffs[env_idx, foot_idx]
                terrain_class_idx = terrain_classes[env_idx, foot_idx]
                
                # Reward for maintaining good velocity on low friction terrain
                if friction < self.ice_friction_threshold:
                    # High reward for maintaining velocity on ice
                    if velocity_magnitude[env_idx] > 0.1:
                        env_reward += 2.0
                    else:
                        env_reward += 0.5
                else:
                    # Normal reward for stable terrain
                    env_reward += 1.0
            
            reward[env_idx] = env_reward / 4.0
        
        return reward
    
    def _compute_gait_smoothness_reward(self) -> torch.Tensor:
        """Compute reward for smooth gait transitions.
        
        Returns:
            Gait smoothness reward [num_envs]
        """
        if not hasattr(self._env, '_gait_generator'):
            return torch.zeros(self._env._num_envs, device=self._env._device)
        
        # Get gait state changes
        gait_generator = self._env._gait_generator
        
        # Reward for smooth phase transitions
        phase_velocity = torch.abs(torch.diff(gait_generator.true_phase, dim=0))
        smoothness_reward = torch.exp(-phase_velocity * 10.0)  # Penalize rapid changes
        
        # Pad with zeros for first timestep
        smoothness_reward = torch.cat([torch.ones(1, device=smoothness_reward.device), smoothness_reward])
        
        return smoothness_reward
    
    def _get_expected_stride_scale(self, terrain_class_idx: int) -> float:
        """Get expected stride length scale for terrain class."""
        terrain_names = ['flat', 'rough', 'steep', 'slippery', 'obstacle']
        if terrain_class_idx < len(terrain_names):
            terrain_name = terrain_names[terrain_class_idx]
            # Map terrain types to scaling factors
            terrain_scaling = {
                'flat': 1.0,
                'rough': 0.7,
                'steep': 0.5,
                'slippery': 0.6,
                'obstacle': 0.4
            }
            return terrain_scaling.get(terrain_name, 1.0)
        return 1.0
    
    def _get_expected_swing_scale(self, terrain_class_idx: int) -> float:
        """Get expected swing height scale for terrain class."""
        # Inverse relationship with stride scale for challenging terrain
        stride_scale = self._get_expected_stride_scale(terrain_class_idx)
        return 2.0 - stride_scale  # Higher swing for lower stride
    
    def compute_reward(self, err_prev, err_next, is_fail, delta_action) -> torch.Tensor:
        """Compute total reward including tactile components."""
        # Get base reward from parent class
        base_reward = super().compute_reward(err_prev, err_next, is_fail, delta_action)
        
        # Add tactile rewards
        tactile_rewards = self.compute_tactile_rewards()
        
        total_tactile_reward = torch.zeros_like(base_reward)
        for reward_name, reward_value in tactile_rewards.items():
            if reward_name in self.tactile_reward_weights:
                weight = self.tactile_reward_weights[reward_name]
                total_tactile_reward += weight * reward_value
        
        # Combine base and tactile rewards
        total_reward = base_reward + total_tactile_reward
        
        return total_reward
    
    def get_tactile_reward_breakdown(self) -> Dict[str, torch.Tensor]:
        """Get breakdown of tactile reward components for debugging."""
        return self.compute_tactile_rewards()
    
    def update_episodic_statistics(self, env_ids: torch.Tensor):
        def compute_reward(self, err_prev, err_next, is_fail, delta_action) -> torch.Tensor:
            """Compute combined base and tactile rewards.
            
            Args:
                err_prev: Previous error state
                err_next: Current error state
                is_fail: Failure flag
                delta_action: Action delta
            
            Returns:
                Combined reward tensor
            """
            # Get base reward from parent class
            base_reward = super().compute_reward(err_prev, err_next, is_fail, delta_action)
            
            # Get tactile rewards
            tactile_rewards = self.compute_tactile_rewards()
            
        # Combine rewards (simple addition for now)
        total_tactile_reward = sum(tactile_rewards.values()) if tactile_rewards else torch.tensor(0.0, device=base_reward.device)
        
        return base_reward + total_tactile_reward

        """Update episodic statistics including tactile rewards."""
        super().update_episodic_statistics(env_ids)
        
        # Add tactile reward statistics
        if len(env_ids) > 0:
            tactile_rewards = self.compute_tactile_rewards()
            
            for reward_name, reward_value in tactile_rewards.items():
                if reward_name not in self.episode_sums:
                    self.episode_sums[reward_name] = torch.zeros(self._env._num_envs, device=self._env._device)
                
                self.episode_sums[reward_name][env_ids] += reward_value[env_ids]
