"""Tactile sensor module for terrain-aware locomotion."""

import torch
import numpy as np
from typing import Dict, Optional, Tuple, List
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
            Dictionary of safety warnings for each foot
        """
        return self._safety_warnings

    def get_performance_metrics(self) -> Dict[str, float]:
        """Get performance metrics for console output during training.
        
        Returns:
            Dictionary of performance metrics
        """
        metrics = {}
        
        # Terrain classification accuracy
        if hasattr(self, '_terrain_history') and self._terrain_history is not None:
            # Calculate terrain stability (lower variance = more stable)
            terrain_stability = torch.var(self._terrain_history, dim=-1).mean().item()
            metrics['terrain_stability'] = terrain_stability
            
            # Terrain classification confidence
            terrain_confidence = self._calculate_terrain_confidence()
            metrics['terrain_confidence'] = terrain_confidence
        
        # Safety performance
        if hasattr(self, '_safety_warnings'):
            total_warnings = sum(warning.sum().item() for warning in self._safety_warnings.values())
            safety_score = max(0, 100 - total_warnings * 10)  # 100% if no warnings
            metrics['safety_score'] = safety_score
            
            # Specific warning counts
            for warning_name, warning_tensor in self._safety_warnings.items():
                warning_count = warning_tensor.sum().item()
                if warning_count > 0:
                    metrics[f'{warning_name}_count'] = warning_count
            
            # Safety trend analysis
            safety_trend = self._analyze_safety_trends()
            metrics['safety_trend'] = safety_trend
        
        # Gait adaptation performance
        if hasattr(self, '_gait_adjustments'):
            stride_adaptation = torch.std(self._gait_adjustments['stride_scale']).item()
            swing_adaptation = torch.std(self._gait_adjustments['swing_height']).item()
            contact_adaptation = torch.std(self._gait_adjustments['contact_time']).item()
            
            metrics['stride_adaptation'] = stride_adaptation
            metrics['swing_adaptation'] = swing_adaptation
            metrics['contact_adaptation'] = contact_adaptation
            
            # Adaptation effectiveness
            adaptation_effectiveness = self._calculate_adaptation_effectiveness()
            metrics['adaptation_effectiveness'] = adaptation_effectiveness
        
        # Terrain awareness
        if hasattr(self, '_terrain_roughness') and hasattr(self, '_terrain_slope'):
            avg_roughness = self._terrain_roughness.mean().item()
            avg_slope = self._terrain_slope.mean().item()
            
            metrics['avg_terrain_roughness'] = avg_roughness
            metrics['avg_terrain_slope'] = avg_slope
            
            # Terrain difficulty assessment
            terrain_difficulty = self._assess_terrain_difficulty()
            metrics['terrain_difficulty'] = terrain_difficulty
        
        # Contact quality
        if hasattr(self, '_foot_contacts'):
            contact_ratio = self._foot_contacts.float().mean().item()
            metrics['foot_contact_ratio'] = contact_ratio
            
            # Contact stability
            contact_stability = self._calculate_contact_stability()
            metrics['contact_stability'] = contact_stability
        
        # Tactile learning progress
        learning_progress = self._assess_tactile_learning()
        metrics['tactile_learning_progress'] = learning_progress
        
        return metrics

    def _calculate_terrain_confidence(self) -> float:
        """Calculate confidence in terrain classification."""
        if not hasattr(self, '_terrain_history') or self._terrain_history is None:
            return 0.0
        
        # Calculate consistency in terrain classification
        terrain_variance = torch.var(self._terrain_history, dim=-1)
        confidence = torch.exp(-terrain_variance * 10).mean().item()  # Higher confidence for lower variance
        return confidence

    def _analyze_safety_trends(self) -> float:
        """Analyze safety performance trends."""
        if not hasattr(self, '_safety_history'):
            self._safety_history = []
            return 0.0
        
        # Get current safety score
        current_safety = 100 - sum(warning.sum().item() for warning in self._safety_warnings.values()) * 10
        self._safety_history.append(current_safety)
        
        # Keep only last 20 safety scores
        if len(self._safety_history) > 20:
            self._safety_history = self._safety_history[-20:]
        
        # Calculate trend (positive = improving safety)
        if len(self._safety_history) >= 10:
            recent_avg = sum(self._safety_history[-10:]) / 10
            early_avg = sum(self._safety_history[:10]) / 10
            if early_avg != 0:
                return ((recent_avg - early_avg) / early_avg) * 100
        
        return 0.0

    def _calculate_adaptation_effectiveness(self) -> float:
        """Calculate how effective gait adaptations are."""
        if not hasattr(self, '_gait_adjustments'):
            return 0.0
        
        # Measure how much the robot is adapting to terrain
        stride_var = torch.std(self._gait_adjustments['stride_scale']).item()
        swing_var = torch.std(self._gait_adjustments['swing_height']).item()
        contact_var = torch.std(self._gait_adjustments['contact_time']).item()
        
        # Higher variance indicates more adaptation (good for challenging terrain)
        adaptation_level = (stride_var + swing_var + contact_var) / 3
        
        # Normalize to 0-100 scale
        effectiveness = min(100, adaptation_level * 100)
        return effectiveness

    def _assess_terrain_difficulty(self) -> float:
        """Assess current terrain difficulty level."""
        if not hasattr(self, '_terrain_roughness') or not hasattr(self, '_terrain_slope'):
            return 0.0
        
        # Combine roughness and slope for difficulty assessment
        roughness_factor = self._terrain_roughness.mean().item() * 10  # Scale up roughness
        slope_factor = self._terrain_slope.mean().item() * 5  # Scale up slope
        
        # Higher values = more difficult terrain
        difficulty = (roughness_factor + slope_factor) / 2
        return min(100, difficulty * 100)  # Cap at 100%

    def _calculate_contact_stability(self) -> float:
        """Calculate foot contact stability."""
        if not hasattr(self, '_foot_contacts') or not hasattr(self, '_contact_history'):
            self._contact_history = []
            return 0.0
        
        # Calculate current contact pattern
        current_contacts = self._foot_contacts.sum(dim=1).float().mean().item()
        self._contact_history.append(current_contacts)
        
        # Keep only last 20 contact patterns
        if len(self._contact_history) > 20:
            self._contact_history = self._contact_history[-20:]
        
        # Calculate stability (lower variance = more stable)
        if len(self._contact_history) >= 5:
            contact_variance = np.var(self._contact_history)
            stability = max(0, 100 - contact_variance * 100)
            return stability
        
        return 100.0

    def _assess_tactile_learning(self) -> float:
        """Assess overall tactile learning progress."""
        # Combine multiple factors for learning assessment
        factors = []
        
        # Safety improvement
        if hasattr(self, '_safety_trend'):
            safety_trend = getattr(self, '_safety_trend', 0)
            factors.append(max(0, min(100, safety_trend + 50)))  # Convert to 0-100 scale
        
        # Adaptation effectiveness
        if hasattr(self, '_gait_adjustments'):
            adaptation_eff = self._calculate_adaptation_effectiveness()
            factors.append(adaptation_eff)
        
        # Terrain confidence
        terrain_conf = self._calculate_terrain_confidence()
        factors.append(terrain_conf * 100)
        
        # Contact stability
        contact_stab = self._calculate_contact_stability()
        factors.append(contact_stab)
        
        if factors:
            return sum(factors) / len(factors)
        return 50.0  # Default neutral score

    def get_tactile_performance_summary(self) -> Dict[str, str]:
        """Get a human-readable summary of tactile performance."""
        metrics = self.get_performance_metrics()
        summary = {}
        
        # Safety Performance
        safety_score = metrics.get('safety_score', 0)
        if safety_score >= 90:
            summary['safety'] = "🟢 EXCELLENT - Very safe operation"
        elif safety_score >= 70:
            summary['safety'] = "🟡 GOOD - Generally safe with minor warnings"
        else:
            summary['safety'] = "🔴 POOR - Many safety concerns"
        
        # Terrain Adaptation
        adaptation_eff = metrics.get('adaptation_effectiveness', 0)
        if adaptation_eff >= 70:
            summary['adaptation'] = "🟢 EXCELLENT - Highly adaptive to terrain"
        elif adaptation_eff >= 40:
            summary['adaptation'] = "🟡 GOOD - Moderately adaptive"
        else:
            summary['adaptation'] = "🔴 POOR - Limited terrain adaptation"
        
        # Terrain Awareness
        terrain_conf = metrics.get('terrain_confidence', 0)
        if terrain_conf >= 0.8:
            summary['awareness'] = "🟢 EXCELLENT - Clear terrain understanding"
        elif terrain_conf >= 0.5:
            summary['awareness'] = "🟡 GOOD - Reasonable terrain awareness"
        else:
            summary['awareness'] = "🔴 POOR - Unclear terrain perception"
        
        # Learning Progress
        learning_prog = metrics.get('tactile_learning_progress', 0)
        if learning_prog >= 75:
            summary['learning'] = "🟢 EXCELLENT - Rapid tactile learning"
        elif learning_prog >= 50:
            summary['learning'] = "🟡 GOOD - Steady learning progress"
        else:
            summary['learning'] = "🔴 POOR - Slow or stalled learning"
        
        return summary

    def get_tactile_recommendations(self) -> List[str]:
        """Get specific recommendations for improving tactile performance."""
        metrics = self.get_performance_metrics()
        recommendations = []
        
        # Safety recommendations
        safety_score = metrics.get('safety_score', 0)
        if safety_score < 70:
            recommendations.append("🔴 Reduce terrain difficulty - too many safety warnings")
            recommendations.append("🔴 Check tactile sensor calibration and thresholds")
        
        # Adaptation recommendations
        adaptation_eff = metrics.get('adaptation_effectiveness', 0)
        if adaptation_eff < 40:
            recommendations.append("🟡 Increase gait adaptation sensitivity")
            recommendations.append("🟡 Check terrain classification accuracy")
        
        # Terrain awareness recommendations
        terrain_conf = metrics.get('terrain_confidence', 0)
        if terrain_conf < 0.5:
            recommendations.append("🟡 Improve terrain sensor resolution")
            recommendations.append("🟡 Check for sensor noise or interference")
        
        # Learning recommendations
        learning_prog = metrics.get('tactile_learning_progress', 0)
        if learning_prog < 50:
            recommendations.append("🟡 Reduce learning rate for more stable progress")
            recommendations.append("🟡 Provide more diverse terrain experiences")
        
        # Positive feedback
        if safety_score >= 90 and adaptation_eff >= 70:
            recommendations.append("🟢 Excellent performance! Consider more challenging terrain")
        
        return recommendations
    
    def _calculate_adaptation_effectiveness(self) -> float:
        """Calculate how effective gait adaptations are."""
        if not hasattr(self, '_gait_adjustments'):
            return 0.0
        
        # Calculate how much the gait has adapted from default values
        stride_variance = torch.var(self._gait_adjustments['stride_scale']).item()
        swing_variance = torch.var(self._gait_adjustments['swing_height']).item()
        contact_variance = torch.var(self._gait_adjustments['contact_time']).item()
        
        # Higher variance indicates more adaptation
        adaptation_score = (stride_variance + swing_variance + contact_variance) / 3.0
        return min(100.0, adaptation_score * 1000)  # Scale to 0-100%
    
    def _assess_terrain_difficulty(self) -> float:
        """Assess overall terrain difficulty based on sensor data."""
        if not hasattr(self, '_terrain_roughness') or not hasattr(self, '_terrain_slope'):
            return 0.0
        
        # Combine roughness and slope into difficulty score
        avg_roughness = self._terrain_roughness.mean().item()
        avg_slope = self._terrain_slope.mean().item()
        
        # Normalize and combine (0-100%)
        roughness_score = min(100.0, avg_roughness * 1000)
        slope_score = min(100.0, avg_slope * 200)
        
        return (roughness_score + slope_score) / 2.0
    
    def _calculate_contact_stability(self) -> float:
        """Calculate contact stability based on foot contact patterns."""
        if not hasattr(self, '_foot_contacts'):
            return 0.0
        
        # Calculate how stable foot contacts are
        contact_ratio = self._foot_contacts.float().mean().item()
        return contact_ratio * 100.0  # Convert to percentage
    
    def _assess_tactile_learning(self) -> float:
        """Assess tactile learning progress."""
        if not hasattr(self, '_safety_history'):
            return 0.0
        
        if len(self._safety_history) < 5:
            return 0.0
        
        # Calculate improvement in safety over time
        recent_safety = self._safety_history[-5:]
        early_safety = self._safety_history[:5]
        
        if len(early_safety) >= 5:
            early_avg = sum(early_safety) / len(early_safety)
            recent_avg = sum(recent_safety) / len(recent_safety)
            
            if early_avg > 0:
                improvement = ((recent_avg - early_avg) / early_avg) * 100
                return min(100.0, max(0.0, improvement + 50))  # Scale to 0-100%
        
        return 50.0  # Default to middle value
    
    def get_safety_warnings(self) -> Dict[str, torch.Tensor]:
        """Get current safety warnings.
        
        Returns:
            Dictionary of safety warning tensors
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
