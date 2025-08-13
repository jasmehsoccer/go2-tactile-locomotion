"""Adaptive gait generator that adjusts gait parameters based on tactile feedback."""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
from . import phase_gait_generator


class AdaptiveGaitGenerator(phase_gait_generator.PhaseGaitGenerator):
    """Extends PhaseGaitGenerator with tactile-driven gait adaptation."""
    
    def __init__(self, robot, gait_config, tactile_sensor=None):
        """Initialize adaptive gait generator.
        
        Args:
            robot: Robot instance
            gait_config: Gait configuration
            tactile_sensor: Tactile sensor instance for terrain feedback
        """
        super().__init__(robot, gait_config)
        self.tactile_sensor = tactile_sensor
        
        # Default gait parameters
        self.default_stride_length = gait_config.get('stride_length', 0.3)
        self.default_swing_height = gait_config.get('swing_height', 0.12)
        self.default_contact_time = gait_config.get('contact_time', 0.5)
        
        # Adaptive parameters (will be updated based on tactile feedback)
        self.adaptive_stride_length = self.default_stride_length * torch.ones(self._num_envs, 4, device=self._device)
        self.adaptive_swing_height = self.default_swing_height * torch.ones(self._num_envs, 4, device=self._device)
        self.adaptive_contact_time = self.default_contact_time * torch.ones(self._num_envs, 4, device=self._device)
        
        # Terrain adaptation history for smooth transitions
        self.adaptation_smoothing_factor = 0.1
        
    def update(self):
        """Update gait generator with tactile feedback."""
        # Call parent update first
        super().update()
        
        # Update adaptive parameters based on tactile feedback
        if self.tactile_sensor is not None:
            self._update_adaptive_parameters()
    
    def _update_adaptive_parameters(self):
        """Update gait parameters based on tactile sensor feedback."""
        if self.tactile_sensor is None:
            return
            
        # Get gait adjustments from tactile sensor
        gait_adjustments = self.tactile_sensor.get_gait_adjustments()
        
        # Get current foot phases for each environment
        foot_phases = self._get_foot_phases()
        
        # Update adaptive parameters for each foot
        for foot_idx in range(4):
            # Get terrain-based adjustments for this foot
            stride_scale = gait_adjustments['stride_scale'][:, foot_idx]
            swing_height_scale = gait_adjustments['swing_height'][:, foot_idx]
            contact_time_scale = gait_adjustments['contact_time'][:, foot_idx]
            
            # Apply adjustments with smoothing
            self.adaptive_stride_length[:, foot_idx] = (
                self.adaptive_stride_length[:, foot_idx] * (1 - self.adaptation_smoothing_factor) +
                self.default_stride_length * stride_scale * self.adaptation_smoothing_factor
            )
            
            self.adaptive_swing_height[:, foot_idx] = (
                self.adaptive_swing_height[:, foot_idx] * (1 - self.adaptation_smoothing_factor) +
                self.default_swing_height * swing_height_scale * self.adaptation_smoothing_factor
            )
            
            self.adaptive_contact_time[:, foot_idx] = (
                self.adaptive_contact_time[:, foot_idx] * (1 - self.adaptation_smoothing_factor) +
                self.default_contact_time * contact_time_scale * self.adaptation_smoothing_factor
            )
    
    def _get_foot_phases(self) -> torch.Tensor:
        """Get current phase for each foot.
        
        Returns:
            Foot phases tensor of shape [num_envs, 4]
        """
        # Calculate foot phases based on true phase and offsets
        # Create tensor with shape [num_envs, 4] instead of [num_envs, 1]
        num_envs = self.true_phase.shape[0]
        foot_phases = torch.zeros(self._num_envs, 4, device=self._device, dtype=torch.float32)
        
        for foot_idx in range(4):
            # Get phase offset for this foot
            phase_offset = self._config.initial_offset[foot_idx]
            
            # Calculate foot phase - expand true_phase to match foot_phases dimensions
            # print(f"foot_phases shape: {foot_phases.shape}, foot_idx: {foot_idx}")
        foot_phases[:, foot_idx] = (self.true_phase.view(-1, 1) + phase_offset) % (2 * np.pi)
        
        return foot_phases
    
    def get_adaptive_stride_length(self, foot_idx: int) -> torch.Tensor:
        """Get adaptive stride length for a specific foot.
        
        Args:
            foot_idx: Foot index (0-3 for FL, FR, RR, RL)
            
        Returns:
            Adaptive stride length tensor
        """
        return self.adaptive_stride_length[:, foot_idx]
    
    def get_adaptive_swing_height(self, foot_idx: int) -> torch.Tensor:
        """Get adaptive swing height for a specific foot.
        
        Args:
            foot_idx: Foot index (0-3 for FL, FR, RR, RL)
            
        Returns:
            Adaptive swing height tensor
        """
        return self.adaptive_swing_height[:, foot_idx]
    
    def get_adaptive_contact_time(self, foot_idx: int) -> torch.Tensor:
        """Get adaptive contact time for a specific foot.
        
        Args:
            foot_idx: Foot index (0-3 for FL, FR, RR, RL)
            
        Returns:
            Adaptive contact time tensor
        """
        return self.adaptive_contact_time[:, foot_idx]
    
    def get_terrain_aware_gait_state(self) -> Dict[str, torch.Tensor]:
        """Get complete terrain-aware gait state.
        
        Returns:
            Dictionary containing adaptive gait parameters
        """
        return {
            'stride_length': self.adaptive_stride_length,
            'swing_height': self.adaptive_swing_height,
            'contact_time': self.adaptive_contact_time,
            'foot_phases': self._get_foot_phases(),
            'terrain_classifications': self.tactile_sensor.get_terrain_classification() if self.tactile_sensor else None
        }
    
    def reset_idx(self, env_ids: torch.Tensor):
        """Reset adaptive gait generator for specific environments.
        
        Args:
            env_ids: Environment IDs to reset
        """
        super().reset_idx(env_ids)
        
        # Reset adaptive parameters
        if len(env_ids) > 0:
            self.adaptive_stride_length[env_ids] = self.default_stride_length
            self.adaptive_swing_height[env_ids] = self.default_swing_height
            self.adaptive_contact_time[env_ids] = self.default_contact_time
    
    def set_tactile_sensor(self, tactile_sensor):
        """Set tactile sensor for gait adaptation.
        
        Args:
            tactile_sensor: Tactile sensor instance
        """
        self.tactile_sensor = tactile_sensor
    
    def get_safety_adjustments(self) -> Dict[str, torch.Tensor]:
        """Get safety-based gait adjustments.
        
        Returns:
            Dictionary of safety adjustments
        """
        if self.tactile_sensor is None:
            return {}
        
        safety_warnings = self.tactile_sensor.get_safety_warnings()
        
        # Apply safety adjustments
        safety_adjustments = {}
        
        # Reduce stride length on slippery terrain
        if 'low_friction_warning' in safety_warnings and torch.any(safety_warnings['low_friction_warning']):
            low_friction_mask = safety_warnings['low_friction_warning']
            safety_adjustments['slippery_stride_reduction'] = torch.where(
                low_friction_mask, 
                torch.tensor(0.5, device=self.true_phase.device), 
                torch.tensor(1.0, device=self.true_phase.device)
            )
        
        # Increase swing height on low friction
        if 'low_friction_warning' in safety_warnings and torch.any(safety_warnings['low_friction_warning']):
            low_friction_mask = safety_warnings['low_friction_warning']
            safety_adjustments['low_friction_swing_increase'] = torch.where(
                low_friction_mask,
                torch.tensor(1.3, device=self.true_phase.device),
                torch.tensor(1.0, device=self.true_phase.device)
            )
        
        return safety_adjustments
