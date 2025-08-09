"""Tactile sensor module for terrain-aware locomotion."""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
from isaacgym import gymtorch


class TactileSensor:
    """Tactile sensor that provides terrain feedback for adaptive locomotion."""
    
    def __init__(self, num_envs: int, device: str = "cuda"):
        """Initialize tactile sensor.
        
        Args:
            num_envs: Number of environments
            device: Device to store tensors on
        """
        self._num_envs = num_envs
        self._device = device
        
        # Initialize buffers for tactile data
        self._init_buffers()
        
        # Terrain classification thresholds
        self._terrain_thresholds = {
            'flat': {'roughness': 0.02, 'slope': 0.1},
            'rough': {'roughness': 0.05, 'slope': 0.2},
            'steep': {'roughness': 0.1, 'slope': 0.4},
            'slippery': {'friction': 0.3, 'roughness': 0.08},
            'obstacle': {'height': 0.1, 'roughness': 0.15}
        }
        
        # Safety thresholds
        self._safety_thresholds = {
            'max_force': 200.0,  # N
            'min_friction': 0.2,
            'max_slope': 0.6,
            'max_roughness': 0.2
        }
        
        # Gait adjustment parameters
        self._gait_adjustments = {
            'stride_scale': torch.ones(num_envs, 4, device=device),
            'swing_height': torch.ones(num_envs, 4, device=device),
            'contact_time': torch.ones(num_envs, 4, device=device)
        }
        
        # Terrain classification history for smoothing
        self._terrain_history = torch.zeros(num_envs, 4, 5, device=device)  # [envs, feet, terrain_types]
        self._smoothing_factor = 0.1
        
    def _init_buffers(self):
        """Initialize tensor buffers for tactile data."""
        # Ground reaction forces [num_envs, 4, 3] (x, y, z)
        self._ground_reaction_forces = torch.zeros(self._num_envs, 4, 3, device=self._device)
        
        # Friction coefficients [num_envs, 4]
        self._friction_coefficients = torch.ones(self._num_envs, 4, device=self._device) * 0.8
        
        # Terrain roughness [num_envs, 4]
        self._terrain_roughness = torch.zeros(self._num_envs, 4, device=self._device)
        
        # Terrain slope [num_envs, 4]
        self._terrain_slope = torch.zeros(self._num_envs, 4, device=self._device)
        
        # Contact states [num_envs, 4]
        self._foot_contacts = torch.zeros(self._num_envs, 4, dtype=torch.bool, device=self._device)
        
        # Safety warnings [num_envs, 4]
        self._safety_warnings = {
            'high_force_warning': torch.zeros(self._num_envs, 4, dtype=torch.bool, device=self._device),
            'low_friction_warning': torch.zeros(self._num_envs, 4, dtype=torch.bool, device=self._device),
            'steep_slope_warning': torch.zeros(self._num_envs, 4, dtype=torch.bool, device=self._device),
            'high_roughness_warning': torch.zeros(self._num_envs, 4, dtype=torch.bool, device=self._device)
        }
        
    def update_sensor_data(self, robot, sim):
        """Update tactile sensor data from robot and simulation.
        
        Args:
            robot: Robot instance
            sim: Simulation instance
        """
        # Get foot contact forces from robot
        foot_contact_forces = robot.foot_contact_forces
        
        # Update ground reaction forces
        self._ground_reaction_forces = foot_contact_forces.clone()
        
        # Update foot contacts
        self._foot_contacts = (torch.norm(foot_contact_forces, dim=-1) > 1.0)
        
        # Update terrain properties based on contact forces and robot state
        self._update_terrain_properties(robot)
        
        # Update safety warnings
        self._update_safety_warnings()
        
        # Update gait adjustments
        self._update_gait_adjustments()
        
    def _update_terrain_properties(self, robot):
        """Update terrain properties based on robot state and contact forces."""
        # Get foot positions and velocities
        foot_positions = robot.foot_positions_in_world_frame
        foot_velocities = robot.foot_velocities_in_world_frame
        
        # Calculate terrain roughness based on foot velocity variations
        if hasattr(robot, '_foot_positions_prev'):
            foot_position_diffs = torch.norm(
                foot_positions - robot._foot_positions_prev, dim=-1
            )
            self._terrain_roughness = torch.clamp(
                foot_position_diffs * 10.0, 0.0, 0.3
            )
        
        # Calculate terrain slope based on foot height differences
        foot_heights = foot_positions[:, :, 2]
        base_height = robot.base_position[:, 2:3]
        height_diffs = foot_heights - base_height
        
        # Estimate slope from height differences
        self._terrain_slope = torch.clamp(
            torch.abs(height_diffs) * 2.0, 0.0, 0.8
        )
        
        # Update friction coefficients based on terrain type
        self._update_friction_coefficients()
        
    def _update_friction_coefficients(self):
        """Update friction coefficients based on terrain classification."""
        # Base friction for different terrain types
        terrain_frictions = {
            'flat': 0.8,
            'rough': 0.6,
            'steep': 0.5,
            'slippery': 0.3,
            'obstacle': 0.4
        }
        
        # Get terrain classification for each foot
        terrain_classes = self.get_terrain_classification()
        
        # Update friction coefficients based on terrain type
        for foot_idx in range(4):
            for env_idx in range(self._num_envs):
                terrain_type = terrain_classes[env_idx, foot_idx]
                if terrain_type in terrain_frictions:
                    self._friction_coefficients[env_idx, foot_idx] = terrain_frictions[terrain_type]
                    
    def _update_safety_warnings(self):
        """Update safety warnings based on current tactile data."""
        # High force warning
        force_magnitudes = torch.norm(self._ground_reaction_forces, dim=-1)
        self._safety_warnings['high_force_warning'] = (
            force_magnitudes > self._safety_thresholds['max_force']
        )
        
        # Low friction warning
        self._safety_warnings['low_friction_warning'] = (
            self._friction_coefficients < self._safety_thresholds['min_friction']
        )
        
        # Steep slope warning
        self._safety_warnings['steep_slope_warning'] = (
            self._terrain_slope > self._safety_thresholds['max_slope']
        )
        
        # High roughness warning
        self._safety_warnings['high_roughness_warning'] = (
            self._terrain_roughness > self._safety_thresholds['max_roughness']
        )
        
    def _update_gait_adjustments(self):
        """Update gait adjustments based on terrain properties."""
        # Get terrain classification
        terrain_classes = self.get_terrain_classification()
        
        # Update gait adjustments for each foot
        for foot_idx in range(4):
            for env_idx in range(self._num_envs):
                terrain_type = terrain_classes[env_idx, foot_idx]
                
                # Apply terrain-specific adjustments
                if terrain_type == 'flat':
                    self._gait_adjustments['stride_scale'][env_idx, foot_idx] = 1.0
                    self._gait_adjustments['swing_height'][env_idx, foot_idx] = 1.0
                    self._gait_adjustments['contact_time'][env_idx, foot_idx] = 1.0
                    
                elif terrain_type == 'rough':
                    self._gait_adjustments['stride_scale'][env_idx, foot_idx] = 0.7
                    self._gait_adjustments['swing_height'][env_idx, foot_idx] = 1.3
                    self._gait_adjustments['contact_time'][env_idx, foot_idx] = 1.2
                    
                elif terrain_type == 'steep':
                    self._gait_adjustments['stride_scale'][env_idx, foot_idx] = 0.5
                    self._gait_adjustments['swing_height'][env_idx, foot_idx] = 1.5
                    self._gait_adjustments['contact_time'][env_idx, foot_idx] = 1.4
                    
                elif terrain_type == 'slippery':
                    self._gait_adjustments['stride_scale'][env_idx, foot_idx] = 0.6
                    self._gait_adjustments['swing_height'][env_idx, foot_idx] = 1.2
                    self._gait_adjustments['contact_time'][env_idx, foot_idx] = 1.3
                    
                elif terrain_type == 'obstacle':
                    self._gait_adjustments['stride_scale'][env_idx, foot_idx] = 0.4
                    self._gait_adjustments['swing_height'][env_idx, foot_idx] = 1.8
                    self._gait_adjustments['contact_time'][env_idx, foot_idx] = 1.5
                    
    def get_terrain_classification(self) -> torch.Tensor:
        """Get terrain classification for each foot.
        
        Returns:
            Terrain classification tensor of shape [num_envs, 4]
            Values: 0=flat, 1=rough, 2=steep, 3=slippery, 4=obstacle
        """
        terrain_classes = torch.zeros(self._num_envs, 4, dtype=torch.long, device=self._device)
        
        for foot_idx in range(4):
            # Classify based on terrain properties
            roughness = self._terrain_roughness[:, foot_idx]
            slope = self._terrain_slope[:, foot_idx]
            friction = self._friction_coefficients[:, foot_idx]
            
            # Flat terrain
            flat_mask = (roughness < self._terrain_thresholds['flat']['roughness']) & \
                       (slope < self._terrain_thresholds['flat']['slope'])
            terrain_classes[flat_mask, foot_idx] = 0
            
            # Rough terrain
            rough_mask = (roughness >= self._terrain_thresholds['rough']['roughness']) & \
                        (roughness < self._terrain_thresholds['steep']['roughness'])
            terrain_classes[rough_mask, foot_idx] = 1
            
            # Steep terrain
            steep_mask = (slope >= self._terrain_thresholds['steep']['slope'])
            terrain_classes[steep_mask, foot_idx] = 2
            
            # Slippery terrain
            slippery_mask = (friction < self._terrain_thresholds['slippery']['friction'])
            terrain_classes[slippery_mask, foot_idx] = 3
            
            # Obstacle terrain
            obstacle_mask = (roughness >= self._terrain_thresholds['obstacle']['roughness'])
            terrain_classes[obstacle_mask, foot_idx] = 4
            
        # Update terrain history for smoothing
        self._update_terrain_history(terrain_classes)
        
        # Return smoothed classification
        return self._get_smoothed_classification()
        
    def _update_terrain_history(self, terrain_classes: torch.Tensor):
        """Update terrain classification history for smoothing."""
        # Shift history and add current classification
        self._terrain_history = torch.roll(self._terrain_history, shifts=1, dims=2)
        self._terrain_history[:, :, 0] = terrain_classes.float()
        
    def _get_smoothed_classification(self) -> torch.Tensor:
        """Get smoothed terrain classification using history."""
        # Use mode (most frequent) classification from history
        terrain_classes = torch.zeros(self._num_envs, 4, dtype=torch.long, device=self._device)
        
        for env_idx in range(self._num_envs):
            for foot_idx in range(4):
                # Get history for this foot
                foot_history = self._terrain_history[env_idx, foot_idx, :]
                
                # Find most frequent classification
                unique, counts = torch.unique(foot_history, return_counts=True)
                if len(unique) > 0:
                    most_frequent_idx = torch.argmax(counts)
                    terrain_classes[env_idx, foot_idx] = unique[most_frequent_idx].long()
                    
        return terrain_classes
        
    def get_safety_warnings(self) -> Dict[str, torch.Tensor]:
        """Get current safety warnings.
        
        Returns:
            Dictionary containing safety warning tensors
        """
        return self._safety_warnings.copy()
        
    def get_gait_adjustments(self) -> Dict[str, torch.Tensor]:
        """Get current gait adjustments.
        
        Returns:
            Dictionary containing gait adjustment tensors
        """
        return self._gait_adjustments.copy()
        
    def get_tactile_state(self) -> torch.Tensor:
        """Get tactile sensor state for observations.
        
        Returns:
            Tactile state tensor of shape [num_envs, tactile_dim]
        """
        # Concatenate tactile features
        tactile_features = [
            self._ground_reaction_forces.reshape(self._num_envs, -1),  # [num_envs, 12]
            self._friction_coefficients,  # [num_envs, 4]
            self._terrain_roughness,  # [num_envs, 4]
            self._terrain_slope,  # [num_envs, 4]
            self._foot_contacts.float(),  # [num_envs, 4]
        ]
        
        tactile_state = torch.cat(tactile_features, dim=1)  # [num_envs, 28]
        return tactile_state
        
    def reset(self, env_ids: torch.Tensor):
        """Reset tactile sensor for specified environments.
        
        Args:
            env_ids: Environment IDs to reset
        """
        # Reset tactile data for specified environments
        self._ground_reaction_forces[env_ids] = 0.0
        self._friction_coefficients[env_ids] = 0.8
        self._terrain_roughness[env_ids] = 0.0
        self._terrain_slope[env_ids] = 0.0
        self._foot_contacts[env_ids] = False
        
        # Reset safety warnings
        for warning_name in self._safety_warnings:
            self._safety_warnings[warning_name][env_ids] = False
            
        # Reset gait adjustments
        for adjustment_name in self._gait_adjustments:
            self._gait_adjustments[adjustment_name][env_ids] = 1.0
            
        # Reset terrain history
        self._terrain_history[env_ids] = 0.0
        
    @property
    def ground_reaction_forces(self) -> torch.Tensor:
        """Get ground reaction forces."""
        return self._ground_reaction_forces
        
    @property
    def friction_coefficients(self) -> torch.Tensor:
        """Get friction coefficients."""
        return self._friction_coefficients
        
    @property
    def terrain_roughness(self) -> torch.Tensor:
        """Get terrain roughness."""
        return self._terrain_roughness
        
    @property
    def terrain_slope(self) -> torch.Tensor:
        """Get terrain slope."""
        return self._terrain_slope
        
    @property
    def foot_contacts(self) -> torch.Tensor:
        """Get foot contact states."""
        return self._foot_contacts
