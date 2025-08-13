"""Policy outputs desired CoM speed for Go2 to track the desired speed."""

import time
import logging
from typing import Sequence

from isaacgym import gymapi, gymutil
from isaacgym.torch_utils import to_torch
import ml_collections
import numpy as np
import torch

from src.configs.defaults import sim_config
from src.envs.go2_tactile_rewards import Go2TactileRewards
from src.envs.robots.modules.controller import raibert_swing_leg_controller, qp_torque_optimizer
from src.envs.robots.modules.gait_generator import phase_gait_generator
from src.envs.robots.modules.gait_generator import adaptive_gait_generator
from src.envs.robots.modules.sensor.tactile_sensor import TactileSensor
from src.envs.robots import go2
from src.envs.robots.modules.planner.path_planner import PathPlanner
from src.envs.robots.motors import MotorControlMode, concatenate_motor_actions
from src.envs.terrains.wild_terrain_env import WildTerrainEnv
from src.ha_teacher.ha_teacher import HATeacher
from src.coordinator.coordinator import Coordinator
from omegaconf import DictConfig
import matplotlib.pyplot as plt

from src.utils.utils import ActionMode, RobotPusher


# @torch.jit.script
def torch_rand_float(lower, upper, shape: Sequence[int], device: str):
    return (upper - lower) * torch.rand(*shape, device=device) + lower


@torch.jit.script
def gravity_frame_to_world_frame(robot_yaw, gravity_frame_vec):
    cos_yaw = torch.cos(robot_yaw)
    sin_yaw = torch.sin(robot_yaw)
    world_frame_vec = torch.clone(gravity_frame_vec)
    world_frame_vec[:, 0] = (cos_yaw * gravity_frame_vec[:, 0] -
                             sin_yaw * gravity_frame_vec[:, 1])
    world_frame_vec[:, 1] = (sin_yaw * gravity_frame_vec[:, 0] +
                             cos_yaw * gravity_frame_vec[:, 1])
    return world_frame_vec


@torch.jit.script
def world_frame_to_gravity_frame(robot_yaw, world_frame_vec):
    cos_yaw = torch.cos(robot_yaw)
    sin_yaw = torch.sin(robot_yaw)
    gravity_frame_vec = torch.clone(world_frame_vec)
    gravity_frame_vec[:, 0] = (cos_yaw * world_frame_vec[:, 0] +
                               sin_yaw * world_frame_vec[:, 1])
    gravity_frame_vec[:, 1] = (sin_yaw * world_frame_vec[:, 0] -
                               cos_yaw * world_frame_vec[:, 1])
    return gravity_frame_vec


def create_sim(sim_conf):
    gym = gymapi.acquire_gym()
    _, sim_device_id = gymutil.parse_device_str(sim_conf.sim_device)
    if sim_conf.show_gui:
        graphics_device_id = sim_device_id
    else:
        graphics_device_id = -1

    sim = gym.create_sim(sim_device_id, graphics_device_id, sim_conf.physics_engine, sim_conf.sim_params)

    if sim_conf.show_gui:
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_ESCAPE, "QUIT")
        gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_V, "toggle_viewer_sync")
    else:
        viewer = None

    return gym, sim, viewer


def create_sim_with_recording(sim_conf, enable_recording=True, recording_path="./videos/"):
    """Create simulation with video recording capabilities."""
    gym = gymapi.acquire_gym()
    _, sim_device_id = gymutil.parse_device_str(sim_conf.sim_device)
    
    # Always use graphics device for recording (even headless)
    if sim_conf.show_gui or enable_recording:
        graphics_device_id = sim_device_id
    else:
        graphics_device_id = -1

    sim = gym.create_sim(sim_device_id, graphics_device_id, sim_conf.physics_engine, sim_conf.sim_params)

    viewer = None
    if sim_conf.show_gui:
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_ESCAPE, "QUIT")
        gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_V, "toggle_viewer_sync")
    elif enable_recording:
        # Create headless viewer for recording
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        # Set camera properties for recording
        camera_props = gymapi.CameraProperties()
        camera_props.width = 1920
        camera_props.height = 1080
        camera_props.enable_tensors = True
        # gym.set_camera_properties(viewer, camera_props)

    return gym, sim, viewer


class Go2WildExploreEnv:

    def __init__(self,
                 num_envs: int,
                 config: ml_collections.ConfigDict(),
                 device: str = "cuda",
                 show_gui: bool = False,
                 use_real_robot: bool = False,
                 enable_recording: bool = True,
                 recording_path: str = "./videos/"):

        self._num_envs = num_envs
        self._device = device
        self._show_gui = show_gui
        self._config = config
        self._gamma = config.gamma
        self._terrain_region = to_torch(config.terrain_region, device=device)
        self._init_map_flag = True

        self._use_real_robot = use_real_robot
        
        # Video recording settings
        self._enable_recording = enable_recording
        self._recording_path = recording_path
        self._recording_frames = []
        self._recording_episode = 0
        self._capture_frequency = 5  # Capture every 5 steps by default
        
        # Create videos directory if recording is enabled
        if self._enable_recording:
            import os
            os.makedirs(self._recording_path, exist_ok=True)

        with self._config.unlocked():
            if self._config.get('observation_noise', None) is not None:
                self._config.observation_noise = to_torch(
                    self._config.observation_noise, device=self._device)

        # Simulation config
        self._sim_conf = sim_config.get_config(
            show_gui=show_gui,
            use_gpu=("cuda" in device),
            use_penetrating_contact=self._config.get('use_penetrating_contact', False)
        )

        # Create simulation - disable recording in headless mode to avoid GPU issues
        if self._enable_recording and not show_gui:
            print("⚠️  Recording disabled in headless mode to avoid GPU memory issues")
            self._enable_recording = False
            
        if self._enable_recording:
            self._gym, self._sim, self._viewer = create_sim_with_recording(
                self._sim_conf, 
                enable_recording=self._enable_recording, 
                recording_path=self._recording_path
            )
        else:
            self._gym, self._sim, self._viewer = create_sim(self._sim_conf)

        self._create_terrain()

        self._init_positions = self._compute_init_positions()
        if self._use_real_robot:
            robot_class = go2_robot.Go2Robot
        else:
            robot_class = go2.Go2

        # The Robot Env
        self._robot = robot_class(
            num_envs=self._num_envs,
            init_positions=self._init_positions,
            sim=self._sim,
            viewer=self._viewer,
            world_env=WildTerrainEnv,
            sim_config=self._sim_conf,
            motor_control_mode=MotorControlMode.HYBRID,
            motor_torque_delay_steps=self._config.get('motor_torque_delay_steps', 0)
        )

        strength_ratios = self._config.get('motor_strength_ratios', 0.7)
        if isinstance(strength_ratios, Sequence) and len(strength_ratios) == 2:
            ratios = torch_rand_float(lower=to_torch([strength_ratios[0]], device=self._device),
                                      upper=to_torch([strength_ratios[1]], device=self._device),
                                      shape=(self._num_envs, 3),
                                      device=self._device)
            # Use the same ratio for all ab/ad motors, all hip motors, all knee motors
            ratios = torch.concatenate((ratios, ratios, ratios, ratios), dim=1)
            self._robot.motor_group.strength_ratios = ratios
        else:
            self._robot.motor_group.strength_ratios = strength_ratios

        # Need to set frictions twice to make it work on GPU... 😂
        self._robot.set_foot_frictions(0.01)
        self._robot.set_foot_frictions(self._config.get('foot_friction', 1.))

        # Coordinator
        self.coordinator = Coordinator(num_envs=self._num_envs, device=self._device)

        # HA-Teacher
        self.ha_teacher = HATeacher(num_envs=self._num_envs, teacher_cfg=config.ha_teacher, device=self._device)

        # Tactile sensor for terrain-aware locomotion
        self._tactile_sensor = TactileSensor(num_envs=self._num_envs, device=self._device)
        
        # Gait scheduler with tactile feedback
        self._gait_generator = adaptive_gait_generator.AdaptiveGaitGenerator(
            self._robot, self._config.gait, tactile_sensor=self._tactile_sensor
        )

        # Reference state
        self.desired_vx = config.desired_vx
        self.desired_com_height = config.desired_pz
        self.desired_wz = config.desired_wz
        self.clip_wz = config.clip_wz

        # Swing leg controller
        self._swing_leg_controller = raibert_swing_leg_controller.RaibertSwingLegController(
            self._robot,
            self._gait_generator,
            desired_base_height=self.desired_com_height,
            foot_height=self._config.get('swing_foot_height', 0.12),
            foot_landing_clearance=self._config.get('swing_foot_landing_clearance', 0.02)
        )

        # Stance controller
        self._torque_optimizer = qp_torque_optimizer.QPTorqueOptimizer(
            self._robot,
            base_position_kp=self._config.get('base_position_kp', np.array([0., 0., 50.])),
            base_position_kd=self._config.get('base_position_kd', np.array([10., 10., 10.])),
            base_orientation_kp=self._config.get('base_orientation_kp', np.array([50., 50., 0.])),
            base_orientation_kd=self._config.get('base_orientation_kd', np.array([10., 10., 10.])),
            acc_lb=np.array([-10, -10, -10, -20, -20, -20]),
            acc_ub=np.array([10, 10, 10, 20, 20, 20]),
            weight_ddq=self._config.get('qp_weight_ddq', np.diag([20.0, 20.0, 5.0, 1.0, 1.0, .2])),
            foot_friction_coef=self._config.get('qp_foot_friction_coef', 0.7),
            clip_grf=self._config.get('clip_grf_in_sim') or self._use_real_robot,
            # body_inertia=self._config.get('qp_body_inertia', np.diag([0.14, 0.35, 0.35]) * 0.5),
            use_full_qp=self._config.get('use_full_qp', False)
        )

        # Quadruped Robot Pusher
        self._pusher = RobotPusher(
            robot=self._robot,
            sim=self._sim,
            viewer=self._viewer,
            num_envs=self._num_envs,
            device=self._device
        )
        self._push_flag = False

        # Set reference trajectory
        self._torque_optimizer.set_controller_reference(desired_height=self.desired_com_height,
                                                        desired_lin_vel=[self.desired_vx, 0, 0],
                                                        desired_rpy=[0., 0., 0.],
                                                        desired_ang_vel=[0., 0., self.desired_wz])
        # Path Planner
        self._planner = PathPlanner(robot=self._robot,
                                    sim=self._sim,
                                    viewer=self._viewer,
                                    num_envs=self._num_envs,
                                    device=self._device)
        self.sub_goal_reach_flag = False
        self.sub_goal_reach_time = []

        # Episodic statistics with tactile rewards
        self._go2_reward = Go2TactileRewards(self, reward_cfg=config.reward)
        self._step_count = torch.zeros(self._num_envs, device=self._device)
        self._episode_length = self._config.episode_length_s / self._config.env_dt
        self._construct_observation_and_action_space()

        self._privileged_obs_buf = None
        self._obs_buf = torch.zeros((self._num_envs, config.obs_dim), device=self._device)
        self._last_obs_buf = torch.zeros((self._num_envs, config.obs_dim), device=self._device)
        self._last_action = torch.zeros((self._num_envs, config.act_dim), device=self._device)
        self._last_terminal_action = torch.zeros((self._num_envs, config.act_dim), device=self._device)
        self._goal_position = torch.zeros((self._num_envs, 3), device=self._device, dtype=torch.float)
        self._cycle_count = torch.zeros(self._num_envs, device=self._device)
        self._teacher_activation_times = torch.zeros(self._num_envs, device=self._device)
        self._student_activation_times = torch.zeros(self._num_envs, device=self._device)
        self.last_goal_distance = self.goal_distance
        # self._motor_energy_consumption = []

        self._extras = dict()
        self._extras["fails"] = 0

        # Add training progress tracking
        self._training_history = {
            'episode_rewards': [],
            'base_heights': [],
            'forward_speeds': [],
            'orientation_errors': [],
            'safety_scores': [],
            'ha_teacher_activations': []
        }
        
        # Add comprehensive system statistics tracking
        self._system_statistics = {
            'camera': {
                'frames_captured': 0,
                'point_clouds_generated': 0,
                'bev_maps_created': 0,
                'camera_errors': 0,
                'processing_times': []
            },
            'path_planning': {
                'paths_generated': 0,
                'planning_success_rate': 0.0,
                'average_path_length': 0.0,
                'planning_times': [],
                'goal_reached_count': 0,
                'planning_failures': 0
            },
            'tactile': {
                'safety_warnings_total': 0,
                'terrain_classifications': 0,
                'gait_adaptations': 0,
                'contact_events': 0,
                'sensor_readings': 0
            },
            'control': {
                'torque_optimizations': 0,
                'qp_solver_iterations': 0,
                'control_errors': 0,
                'action_executions': 0
            },
            'navigation': {
                'distance_traveled': 0.0,
                'goal_progress': 0.0,
                'collision_events': 0,
                'fall_events': 0,
                'successful_episodes': 0
            }
        }
        self._episode_count = 0
        
        # Initialize navigation tracking
        if hasattr(self, 'goal_distance'):
            self._initial_goal_distance = self.goal_distance.mean().item()
        else:
            self._initial_goal_distance = 0.0

        # Running a few steps with dummy commands to ensure JIT compilation
        if self._num_envs == 1 and self._use_real_robot:
            for state in range(16):
                desired_contact_state = torch.tensor(
                    [[(state & (1 << i)) != 0 for i in range(4)]], dtype=torch.bool, device=self._device)
                for _ in range(3):
                    self._gait_generator.update()
                    self._swing_leg_controller.update()
                    desired_foot_positions = self._swing_leg_controller.desired_foot_positions
                    self._torque_optimizer.get_action(
                        desired_contact_state, swing_foot_position=desired_foot_positions)

    def _create_terrain(self):
        """Creates terrains.

        Note that we set the friction coefficient to all 0 here. This is because
        Isaac seems to pick the larger friction out of a contact pair as the
        actual friction coefficient. We will set the corresponding friction coefficient
        in robot friction.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = .2
        plane_params.dynamic_friction = .2
        plane_params.restitution = 0.
        self._gym.add_ground(self._sim, plane_params)
        self._terrain = None

    def _compute_init_positions(self):
        init_positions = torch.zeros((self._num_envs, 3), device=self._device)
        num_cols = int(np.sqrt(self._num_envs))
        distance = 1.
        for idx in range(self._num_envs):
            init_positions[idx, 0] = idx // num_cols * distance
            init_positions[idx, 1] = idx % num_cols * distance
            # init_positions[idx, 2] = 0.268
            init_positions[idx, 2] = 0.3
        return to_torch(init_positions, device=self._device)

    def _construct_observation_and_action_space(self):
        self._observation_lb = to_torch(self._config.observation_lb, device=self._device)
        self._observation_ub = to_torch(self._config.observation_ub, device=self._device)
        self._action_lb = to_torch(self._config.action_lb, device=self._device)
        self._action_ub = to_torch(self._config.action_ub, device=self._device)

    def reset(self) -> torch.Tensor:
        return self.reset_idx(torch.arange(self._num_envs, device=self._device))

    def reset_idx(self, env_ids) -> torch.Tensor:
        # Aggregate rewards
        self._extras["time_outs"] = self._episode_terminated()
        if env_ids.shape[0] > 0:
            # Start recording for new episode
            if self._enable_recording:
                self.start_recording()
            
            self._extras["episode"] = {}
            # self._extras["episode"]["cycle_count"] = torch.mean(
            #     self._gait_generator.true_phase[env_ids]) / (2 * torch.pi)

            # Reset all rewards statistics
            for reward_name in self._go2_reward.episode_sums.keys():
                self._go2_reward.episode_sums[reward_name][env_ids] = 0

            self._step_count[env_ids] = 0
            self._cycle_count[env_ids] = 0

            self._robot.reset_idx(env_ids)
            self._swing_leg_controller.reset_idx(env_ids)
            self._gait_generator.reset_idx(env_ids)
            self._tactile_sensor.reset(env_ids)
            self._planner.reset()
            self._goal_position[env_ids, :2] = to_torch(self._planner.goal, dtype=torch.float32, device=self._device)

            self._obs_buf = self._get_observations()
            self._privileged_obs_buf = self._get_privileged_observations()
            self._last_obs_buf = torch.zeros((self._num_envs, self._config.obs_dim), device=self._device)
            self._last_action = torch.zeros((self._num_envs, self._config.act_dim), device=self._device)
            self._last_terminal_action = torch.zeros((self._num_envs, self._config.act_dim), device=self._device)

        return self._obs_buf, self._privileged_obs_buf

    def step(self, drl_action: torch.Tensor):

        drl_action = torch.clip(drl_action, self._action_lb, self._action_ub)
        nominal_actions = torch.zeros(self._num_envs, 6, device=self._device)
        sum_reward = torch.zeros(self._num_envs, device=self._device)
        dones = torch.zeros(self._num_envs, device=self._device, dtype=torch.bool)

        logs = []
        start = time.time()

        for step in range(max(int(self._config.env_dt / self._robot.control_timestep), 1)):
            logging.info(f"config.env_dt: {self._config.env_dt}")
            logging.info(f"self._robot.control_timestep: {self._robot.control_timestep}")
            
            # Update tactile sensor with current robot state
            self._tactile_sensor.update_sensor_data(self._robot, self._sim)
            
            self._gait_generator.update()
            self._swing_leg_controller.update()

            # self._robot.state_estimator.update_ground_normal_vec()
            # self._robot.state_estimator.update_foot_contact(self._gait_generator.desired_contact_state)

            # Let the planner makes planning
            if self._planner.planning_flag:

                # Do map initialize once
                if self._init_map_flag:
                    self._planner.init_map()
                    self._init_map_flag = False

                # Take the trajectory generated from the planner
                ut, self.sub_goal_reach_flag = self._planner.get_reference_trajectory()
                
                # Update path planning statistics
                self.update_system_statistics('path_planning', 'paths_generated')
                if self.sub_goal_reach_flag:
                    self.sub_goal_reach_time.append(self._step_count)
                    self.update_system_statistics('path_planning', 'goal_reached_count')
                
                # Update path planning success rate
                total_paths = self._system_statistics['path_planning']['paths_generated']
                successful_paths = self._system_statistics['path_planning']['goal_reached_count']
                if total_paths > 0:
                    success_rate = (successful_paths / total_paths) * 100
                    self.update_system_statistics('path_planning', 'planning_success_rate', success_rate, increment=False)

                vel_x = ut[0] * 1
                ref_wz = ut[1] * 1

                # Set desired command for vx and wz
                # self.desired_vx = vel_x
                self.desired_wz = np.clip(ref_wz, a_min=self.clip_wz[0], a_max=self.clip_wz[1])

                # Update goal position to calc distance
                if len(self._planner.nav_goal_in_world) > 0:
                    self._goal_position[0, :2] = to_torch(self._planner.goal, dtype=torch.float32, device=self._device)

            else:
                time.sleep(0.02)
                self.desired_vx = 0.
                self.desired_wz = 0.

            # T = 0.02
            # yaw = self._robot.base_orientation_rpy[0, 2]
            # self.desired_yaw = yaw + T * self.desired_wz
            # Setup controller reference
            self._torque_optimizer.set_controller_reference(
                desired_height=self.desired_com_height,
                desired_lin_vel=[self.desired_vx, 0, 0],
                desired_rpy=[0, 0, 0],
                desired_ang_vel=[0, 0, self.desired_wz]
            )

            if self._use_real_robot:
                self._robot.state_estimator.update_foot_contact(
                    self._gait_generator.desired_contact_state)  # pytype: disable=attribute-error
                self._robot.update_desired_foot_contact(
                    self._gait_generator.desired_contact_state)  # pytype: disable=attribute-error

            # Compute model-based acceleration
            self._desired_acc, self._solved_acc, self._qp_cost, self._num_clips = self._torque_optimizer.compute_model_acc(
                foot_contact_state=self._gait_generator.desired_contact_state,
                desired_foot_position=self._swing_leg_controller.desired_foot_positions
            )
            
            # Update control system statistics
            self.update_system_statistics('control', 'torque_optimizations')
            if hasattr(self._torque_optimizer, '_qp_iterations'):
                self.update_system_statistics('control', 'qp_solver_iterations', self._torque_optimizer._qp_iterations, increment=False)
            self.update_system_statistics('control', 'action_executions')

            # HP-Student action (residual form)
            raw_weights = to_torch([1.5, 0.5, 0.5, 0.1, 0.1, 0.5], device=self._device)
            weights = self._gamma
            
            # Convert 12-element joint actions to 6-element body accelerations if needed
            if drl_action.shape[1] == 12:
                # Take only the first 6 elements (body accelerations) and ignore joint actions
                drl_action_body = drl_action[:, :6]
            else:
                drl_action_body = drl_action
                
            drl_action_res = drl_action_body * weights
            phy_action_res = self._solved_acc * (1 - weights)
            hp_action = drl_action_res + phy_action_res
            # print(f"drl_action_res: {drl_action_res}")
            # print(f"phy_action_res: {phy_action_res}")
            # print(f"hp_action: {hp_action}")
            # print(f"drl action: {drl_action}")
            # import pdb
            # pdb.set_trace()

            # HA-Teacher update
            self._robot.energy_2d = self.ha_teacher.update(self._torque_optimizer.tracking_error)

            # HA-Teacher action
            ha_action, dwell_flag = self.ha_teacher.get_action()

            # Get tactile safety warnings
            tactile_safety_data = None
            if hasattr(self, '_tactile_sensor') and self._tactile_sensor is not None:
                tactile_safety_data = self._tactile_sensor.get_safety_warnings()
                
                            # Update tactile system statistics
            self.update_system_statistics('tactile', 'sensor_readings')
            if tactile_safety_data:
                total_warnings = sum(warning.sum().item() for warning in tactile_safety_data.values())
                self.update_system_statistics('tactile', 'safety_warnings_total', total_warnings, increment=False)
            
            # Update terrain classifications and gait adaptations
            if hasattr(self._tactile_sensor, '_terrain_history'):
                self.update_system_statistics('tactile', 'terrain_classifications')
            if hasattr(self._gait_generator, 'adaptive_stride_length'):
                self.update_system_statistics('tactile', 'gait_adaptations')
            if hasattr(self._robot, 'foot_contacts'):
                self.update_system_statistics('tactile', 'contact_events')
            
            # Update navigation statistics
            if hasattr(self, 'goal_distance'):
                current_distance = self.goal_distance.mean().item()
                if hasattr(self, '_initial_goal_distance') and self._initial_goal_distance > 0:
                    progress = max(0, ((self._initial_goal_distance - current_distance) / self._initial_goal_distance) * 100)
                    self.update_system_statistics('navigation', 'goal_progress', progress, increment=False)
                    
                    # Update distance traveled
                    if hasattr(self, 'last_goal_distance'):
                        distance_traveled = abs(self.last_goal_distance.mean().item() - current_distance)
                        self.update_system_statistics('navigation', 'distance_traveled', distance_traveled, increment=False)
            
            self._terminal_stance_ddq, action_mode = self.coordinator.get_terminal_action(
                hp_action=hp_action,
                ha_action=ha_action,
                plant_state=self._torque_optimizer.tracking_error,
                safety_subset=self.ha_teacher.safety_subset,
                dwell_flag=dwell_flag,
                tactile_safety_data=tactile_safety_data
            )
            logging.info(f"hp_action: {hp_action}")
            logging.info(f"ha_action: {ha_action}")
            logging.info(f"self._torque_optimizer.tracking_error: {self._torque_optimizer.tracking_error}")
            logging.info(f"terminal_stance_ddq: {self._terminal_stance_ddq}")
            logging.info(f"action_mode: {action_mode}")

            # Action mode indices
            hp_indices = torch.argwhere(action_mode == ActionMode.STUDENT.value).squeeze(-1)
            ha_indices = torch.argwhere(action_mode == ActionMode.TEACHER.value).squeeze(-1)
            hp_motor_action = None
            ha_motor_action = None

            logging.info(f"hp_indices: {hp_indices}")
            logging.info(f"ha_indices: {ha_indices}")

            # HP-Student in Control
            if len(hp_indices) > 0:
                hp_motor_action, self._desired_acc[hp_indices], self._solved_acc[hp_indices], \
                    self._qp_cost[hp_indices], self._num_clips[hp_indices] = self._torque_optimizer.get_action(
                    foot_contact_state=self._gait_generator.desired_contact_state[hp_indices],
                    swing_foot_position=self._swing_leg_controller.desired_foot_positions[hp_indices],
                    generated_acc=self._terminal_stance_ddq[hp_indices]
                )
                self._student_activation_times[hp_indices] += 1
                self._robot.set_robot_base_color(color=(0, 0, 1.), env_ids=hp_indices)  # Display Blue
                nominal_actions[hp_indices] = drl_action  # Nominal actions for HP-student

            # HA-Teacher in Control
            if len(ha_indices) > 0:
                ha_motor_action, self._desired_acc[ha_indices], self._solved_acc[ha_indices], \
                    self._qp_cost[ha_indices], self._num_clips[ha_indices] = self._torque_optimizer.get_action(
                    foot_contact_state=self._gait_generator.desired_contact_state[ha_indices],
                    swing_foot_position=self._swing_leg_controller.desired_foot_positions[ha_indices],
                    generated_acc=self._terminal_stance_ddq[ha_indices],
                    gravity_frame=True
                )
                self._teacher_activation_times[ha_indices] += 1
                self._robot.set_robot_base_color(color=(1., 0, 0), env_ids=ha_indices)  # Display Red
                # Nominal actions for HP-student
                nominal_actions[ha_indices] = (ha_action[ha_indices] - phy_action_res[ha_indices]) / weights

            # Unknown Action Mode
            if len(hp_indices) == 0 and len(ha_indices) == 0:
                raise RuntimeError(f"Unrecognized Action Mode: {action_mode}")

            # Add both HP-Student and HA-Teacher Motor Action
            motor_action = concatenate_motor_actions(command1=hp_motor_action, indices1=hp_indices,
                                                     command2=ha_motor_action, indices2=ha_indices)
            # Logging
            logs.append(
                dict(timestamp=self._robot.time_since_reset,
                     base_position=torch.clone(self._robot.base_position),
                     base_orientation_rpy=torch.clone(
                         self._robot.base_orientation_rpy),
                     base_velocity=torch.clone(self._robot.base_velocity_body_frame),
                     base_angular_velocity=torch.clone(
                         self._robot.base_angular_velocity_body_frame),
                     motor_positions=torch.clone(self._robot.motor_positions),
                     motor_velocities=torch.clone(self._robot.motor_velocities),
                     motor_action=motor_action,
                     motor_torques=self._robot.motor_torques,
                     motor_power=self._robot.motor_power,
                     num_clips=self._num_clips,
                     foot_contact_state=self._gait_generator.desired_contact_state,
                     foot_contact_force=self._robot.foot_contact_forces,
                     desired_swing_foot_position=self._swing_leg_controller.desired_foot_positions,
                     desired_acc_body_frame=self._desired_acc,
                     desired_vx=self.desired_vx,
                     desired_wz=self.desired_wz,
                     desired_com_height=self.desired_com_height,
                     ha_action=ha_action,
                     hp_action=hp_action,
                     action_mode=action_mode,
                     acc_min=self._action_lb,
                     acc_max=self._action_ub,
                     lyapunov_energy=to_torch(self._robot.energy_2d, device=self._device),
                     solved_acc_body_frame=self._solved_acc,
                     foot_positions_in_base_frame=self._robot.foot_positions_in_base_frame,
                     env_action=drl_action,
                     env_obs=torch.clone(self._obs_buf)
                     )
            )

            if self._use_real_robot:
                logs[-1]["base_acc"] = np.array(
                    self._robot.raw_state.imu.accelerometer)  # pytype: disable=attribute-error

            # Error in last step
            err_prev = self._torque_optimizer.tracking_error

            #################################   Step The Motor Action   #################################
            self._robot.step(motor_action)
            #############################################################################################

            # Motor energy consumption
            # self._motor_energy_consumption.append(self.get_motor_energy_consumption())

            self._obs_buf = self._get_observations()
            self._privileged_obs_buf = self.get_privileged_observations()

            # Delta action for smoothness
            delta_action = torch.sqrt(torch.sum(
                torch.square(self._last_terminal_action - self._terminal_stance_ddq), dim=1))

            # Error in next step
            err_next = self._torque_optimizer.tracking_error

            # Dones or not
            is_done, is_fail = self._is_done()
            dones = torch.logical_or(dones, is_done)
            
            # Update navigation statistics for falls and collisions
            if torch.any(is_fail):
                failed_envs = torch.where(is_fail)[0]
                for env_id in failed_envs:
                    # Check if it's a fall (base height too low)
                    if self._robot.base_position_world[env_id, 2] < 0.1:
                        self.update_system_statistics('navigation', 'fall_events')
                    # Check if it's a collision (body contact)
                    if hasattr(self._robot, 'has_body_contact') and self._robot.has_body_contact[env_id]:
                        self.update_system_statistics('navigation', 'collision_events')

            # Get Total reward
            rewards = self._go2_reward.compute_reward(err_prev, err_next, is_fail, delta_action)

            # Episodic statistics
            self.update_episodic_statistics(env_ids=torch.arange(self._num_envs, device=self._device))

            # Sum reward
            sum_reward += rewards * torch.logical_not(dones)

            # Push indicator
            if self._pusher.indicator_flag:
                if self._pusher.indicator_cnt < self._pusher.indicator_max:
                    self._pusher.indicator_cnt += 1
                else:
                    self._pusher.clear_indicator()

            # Monitor the pusher
            self._push_flag = self._pusher.monitor_push(step_cnt=self._step_count,
                                                        env_ids=torch.arange(self._num_envs, device=self._device))

            self._extras["logs"] = logs

            # Resample commands
            # new_cycle_count = (self._gait_generator.true_phase / (2 * torch.pi)).long()
            # finished_cycle = new_cycle_count > self._cycle_count
            # self._cycle_count = new_cycle_count

            # is_terminal = torch.logical_or(finished_cycle, dones)
            # if is_terminal.any():
            #     print(f"terminal_reward is: {self.get_terminal_reward(is_terminal, dones)}")
            
            # Track successful episodes (episodes that complete without failure)
            if torch.any(dones):
                completed_envs = torch.where(dones)[0]
                for env_id in completed_envs:
                    if not is_fail[env_id]:  # Episode completed successfully
                        self.update_system_statistics('navigation', 'successful_episodes')

            if not self._use_real_robot:
                self.reset_idx(dones.nonzero(as_tuple=False).flatten())
                pass

            if self._show_gui:
                self._robot.render()
            
            # Capture frame for video recording (every few steps to avoid too many frames)
            if self._enable_recording and self._step_count % getattr(self, '_capture_frequency', 5) == 0:
                self.capture_frame()

        self._step_count += 1
        self._last_obs_buf = torch.clone(self._obs_buf)
        self._last_action = torch.clone(drl_action)
        self._last_terminal_action = torch.clone(self._terminal_stance_ddq)
        self.last_goal_distance = self.goal_distance

        end = time.time()
        logging.info(f"***************** step duration: {end - start} *****************")
        return self._obs_buf, self._privileged_obs_buf, nominal_actions, sum_reward, dones, self._extras

    def _get_observations(self):
        distance_obs = self.goal_distance.unsqueeze(dim=-1)
        yaw_diff_obs = self.goal_yaw_difference.unsqueeze(dim=-1)
        robot_obs = self._torque_optimizer.tracking_error[:, 2:]
        
        # Add tactile sensor data to observations
        tactile_obs = self._tactile_sensor.get_tactile_state()
        
        # Concatenate all observations: [distance, yaw_diff, robot_state, tactile_data]
        obs = torch.concatenate((distance_obs, yaw_diff_obs, robot_obs, tactile_obs), dim=1)
        
        # if self._config.get("observation_noise", None) is not None and (not self._use_real_robot):
        #     obs += torch.randn_like(obs) * self._config.observation_noise
        return obs

    def get_observations(self):
        return self._get_observations()

    def _get_privileged_observations(self):
        return None

    def get_privileged_observations(self):
        return self._privileged_obs_buf

    def _episode_terminated(self):
        timeout = (self._step_count >= self._episode_length)
        
        # Save video when episode times out
        if self._enable_recording and torch.any(timeout):
            self.stop_recording()
            
        return timeout

    def update_episodic_statistics(self, env_ids):
        # Episode count
        self._extras["episode"]["ep_step"] = self._step_count

        for reward_name in self._go2_reward.episode_sums.keys():
            # Stepwise reward - ensure it's numeric
            step_reward = self._go2_reward.episode_sums[reward_name][env_ids]
            if isinstance(step_reward, torch.Tensor):
                self._extras["episode"][reward_name] = step_reward.mean().item()
            else:
                self._extras["episode"][reward_name] = float(step_reward)

        # Add performance metrics for console output
        if hasattr(self, '_go2_reward') and hasattr(self._go2_reward, 'episode_sums'):
            self._extras["episode"]["base_height"] = self._robot.base_position_world[:, 2].mean().item()
            self._extras["episode"]["forward_speed"] = self._robot.base_velocity_body_frame[:, 0].mean().item()
            
            # Get orientation tracking error
            if hasattr(self, '_torque_optimizer') and hasattr(self._torque_optimizer, 'tracking_error'):
                orientation_error = self._torque_optimizer.tracking_error[:, 3:6].norm(dim=1).mean().item()
                self._extras["episode"]["orientation_tracking"] = orientation_error
            
            # Get tactile performance metrics - convert to numeric summary
            if hasattr(self, '_tactile_sensor') and self._tactile_sensor is not None:
                try:
                    tactile_metrics = self._tactile_sensor.get_performance_metrics()
                    # Convert dict to numeric summary for RSL-RL compatibility
                    if isinstance(tactile_metrics, dict):
                        # Use safety score as the main metric
                        safety_score = tactile_metrics.get('safety_score', 0.0)
                        self._extras["episode"]["tactile_safety_score"] = float(safety_score)
                        # Add other key metrics as separate numeric values
                        terrain_difficulty = tactile_metrics.get('terrain_difficulty', 0.0)
                        self._extras["episode"]["terrain_difficulty"] = float(terrain_difficulty)
                        adaptation_effectiveness = tactile_metrics.get('adaptation_effectiveness', 0.0)
                        self._extras["episode"]["adaptation_effectiveness"] = float(adaptation_effectiveness)
                    else:
                        self._extras["episode"]["tactile_safety_score"] = 0.0
                        self._extras["episode"]["terrain_difficulty"] = 0.0
                        self._extras["episode"]["adaptation_effectiveness"] = 0.0
                except Exception as e:
                    print(f"Warning: Could not get tactile metrics: {e}")
                    self._extras["episode"]["tactile_safety_score"] = 0.0
                    self._extras["episode"]["terrain_difficulty"] = 0.0
                    self._extras["episode"]["adaptation_effectiveness"] = 0.0
            
            # Get HA-teacher status - ensure it's numeric
            if hasattr(self, 'ha_teacher') and self.ha_teacher is not None:
                try:
                    ha_active = self.ha_teacher.is_active() if hasattr(self.ha_teacher, 'is_active') else False
                    self._extras["episode"]["ha_teacher_active"] = float(ha_active)  # Convert bool to float
                except Exception as e:
                    print(f"Warning: Could not get HA-teacher status: {e}")
                    self._extras["episode"]["ha_teacher_active"] = 0.0

        # Track training progress for trend analysis
        self._episode_count += 1
        if self._episode_count % 5 == 0:  # Track every 5 episodes
            self._update_training_history(self._extras["episode"])
            if self._episode_count % 20 == 0:  # Analyze trends every 20 episodes
                self._analyze_training_trends()
                # Also print tactile performance summary every 20 episodes
                self.print_tactile_performance_summary(self._episode_count)
                # Print comprehensive system statistics
                self.print_system_statistics_summary(self._episode_count)

    def update_system_statistics(self, system_type, metric, value=None, increment=True):
        """Update system statistics for tracking performance."""
        try:
            if system_type not in self._system_statistics:
                return
            
            if metric not in self._system_statistics[system_type]:
                return
            
            if increment and isinstance(self._system_statistics[system_type][metric], (int, float)):
                if isinstance(self._system_statistics[system_type][metric], int):
                    self._system_statistics[system_type][metric] += 1
                else:
                    self._system_statistics[system_type][metric] += value if value else 1
            elif value is not None:
                self._system_statistics[system_type][metric] = value
            
            # Special handling for lists (like processing times)
            if isinstance(self._system_statistics[system_type][metric], list):
                if value is not None:
                    self._system_statistics[system_type][metric].append(value)
                    # Keep only last 100 entries to avoid memory issues
                    if len(self._system_statistics[system_type][metric]) > 100:
                        self._system_statistics[system_type][metric] = self._system_statistics[system_type][metric][-100:]
        except Exception as e:
            print(f"Warning: Error updating system statistics: {e}")

    def print_system_statistics_summary(self, iteration):
        """Print comprehensive system statistics summary."""
        print(f"\n📊 COMPREHENSIVE SYSTEM STATISTICS - Episode {iteration}")
        print("=" * 100)
        
        # 1. Camera System Statistics
        print("📷 CAMERA SYSTEM STATISTICS:")
        print("-" * 60)
        camera_stats = self._system_statistics['camera']
        print(f"   🎥 Frames Captured: {int(camera_stats['frames_captured']):,}")
        print(f"   ☁️ Point Clouds Generated: {int(camera_stats['point_clouds_generated']):,}")
        print(f"   🗺️ BEV Maps Created: {int(camera_stats['bev_maps_created']):,}")
        print(f"   ❌ Camera Errors: {int(camera_stats['camera_errors']):,}")
        
        if camera_stats['processing_times']:
            avg_processing = sum(camera_stats['processing_times']) / len(camera_stats['processing_times'])
            print(f"   ⏱️ Average Processing Time: {avg_processing:.3f}s")
        
        # Camera performance assessment
        if camera_stats['camera_errors'] == 0:
            print("   🟢 Camera System: EXCELLENT - No errors detected")
        elif camera_stats['camera_errors'] < 5:
            print("   🟡 Camera System: GOOD - Minor errors")
        else:
            print("   🔴 Camera System: POOR - Many errors detected")
        
        # 2. Path Planning Statistics
        print(f"\n🗺️ PATH PLANNING STATISTICS:")
        print("-" * 60)
        planning_stats = self._system_statistics['path_planning']
        print(f"   🛤️ Paths Generated: {int(planning_stats['paths_generated']):,}")
        print(f"   ✅ Planning Success Rate: {float(planning_stats['planning_success_rate']):.1f}%")
        print(f"   📏 Average Path Length: {float(planning_stats['average_path_length']):.2f}m")
        print(f"   🎯 Goals Reached: {int(planning_stats['goal_reached_count']):,}")
        print(f"   ❌ Planning Failures: {int(planning_stats['planning_failures']):,}")
        
        if planning_stats['planning_times']:
            avg_planning = sum(planning_stats['planning_times']) / len(planning_stats['planning_times'])
            print(f"   ⏱️ Average Planning Time: {avg_planning:.3f}s")
        
        # Path planning performance assessment
        success_rate = planning_stats['planning_success_rate']
        if success_rate >= 90:
            print("   🟢 Path Planning: EXCELLENT - High success rate")
        elif success_rate >= 70:
            print("   🟡 Path Planning: GOOD - Reasonable success rate")
        else:
            print("   🔴 Path Planning: POOR - Low success rate")
        
        # 3. Tactile System Statistics
        print(f"\n👆 TACTILE SYSTEM STATISTICS:")
        print("-" * 60)
        tactile_stats = self._system_statistics['tactile']
        print(f"   🛡️ Safety Warnings: {int(tactile_stats['safety_warnings_total']):,}")
        print(f"   🌍 Terrain Classifications: {int(tactile_stats['terrain_classifications']):,}")
        print(f"   🔄 Gait Adaptations: {int(tactile_stats['gait_adaptations']):,}")
        print(f"   👣 Contact Events: {int(tactile_stats['contact_events']):,}")
        print(f"   📡 Sensor Readings: {int(tactile_stats['sensor_readings']):,}")
        
        # Tactile performance assessment
        if tactile_stats['safety_warnings_total'] == 0:
            print("   🟢 Tactile Safety: EXCELLENT - No safety warnings")
        elif tactile_stats['safety_warnings_total'] < 10:
            print("   🟡 Tactile Safety: GOOD - Few safety warnings")
        else:
            print("   🔴 Tactile Safety: POOR - Many safety warnings")
        
        # 4. Control System Statistics
        print(f"\n🎮 CONTROL SYSTEM STATISTICS:")
        print("-" * 60)
        control_stats = self._system_statistics['control']
        print(f"   ⚙️ Torque Optimizations: {int(control_stats['torque_optimizations']):,}")
        print(f"   🔢 QP Solver Iterations: {int(control_stats['qp_solver_iterations']):,}")
        print(f"   ❌ Control Errors: {int(control_stats['control_errors']):,}")
        print(f"   🎯 Action Executions: {int(control_stats['action_executions']):,}")
        
        # Control performance assessment
        if control_stats['control_errors'] == 0:
            print("   🟢 Control System: EXCELLENT - No control errors")
        elif control_stats['control_errors'] < 5:
            print("   🟡 Control System: GOOD - Few control errors")
        else:
            print("   🔴 Control System: POOR - Many control errors")
        
        # 5. Navigation Statistics
        print(f"\n🧭 NAVIGATION STATISTICS:")
        print("-" * 60)
        nav_stats = self._system_statistics['navigation']
        print(f"   🚶 Distance Traveled: {float(nav_stats['distance_traveled']):.2f}m")
        print(f"   🎯 Goal Progress: {float(nav_stats['goal_progress']):.1f}%")
        print(f"   💥 Collision Events: {int(nav_stats['collision_events']):,}")
        print(f"   🪂 Fall Events: {int(nav_stats['fall_events']):,}")
        print(f"   ✅ Successful Episodes: {int(nav_stats['successful_episodes']):,}")
        
        # Navigation performance assessment
        if nav_stats['fall_events'] == 0 and nav_stats['collision_events'] == 0:
            print("   🟢 Navigation: EXCELLENT - No falls or collisions")
        elif nav_stats['fall_events'] < 3 and nav_stats['collision_events'] < 5:
            print("   🟡 Navigation: GOOD - Few incidents")
        else:
            print("   🔴 Navigation: POOR - Many falls or collisions")
        
        # 6. Overall System Health Assessment
        print(f"\n🏥 OVERALL SYSTEM HEALTH ASSESSMENT:")
        print("-" * 60)
        
        # Calculate overall health score
        health_factors = []
        
        # Camera health (0-100)
        camera_health = max(0, 100 - camera_stats['camera_errors'] * 10)
        health_factors.append(camera_health)
        
        # Path planning health (0-100)
        planning_health = planning_stats['planning_success_rate']
        health_factors.append(planning_health)
        
        # Tactile health (0-100)
        tactile_health = max(0, 100 - tactile_stats['safety_warnings_total'] * 2)
        health_factors.append(tactile_health)
        
        # Control health (0-100)
        control_health = max(0, 100 - control_stats['control_errors'] * 10)
        health_factors.append(control_health)
        
        # Navigation health (0-100)
        nav_health = max(0, 100 - (nav_stats['fall_events'] + nav_stats['collision_events']) * 15)
        health_factors.append(nav_health)
        
        overall_health = sum(health_factors) / len(health_factors)
        
        if overall_health >= 85:
            health_status = "🟢 EXCELLENT"
            print(f"   🎯 Overall System Health: {overall_health:.1f}% - {health_status}")
            print("   🎉 All systems are performing excellently!")
            print("   💡 Consider increasing difficulty or training speed")
        elif overall_health >= 70:
            health_status = "🟡 GOOD"
            print(f"   🎯 Overall System Health: {overall_health:.1f}% - {health_status}")
            print("   👍 Systems are performing well with minor issues")
            print("   💡 Continue training - performance should improve")
        else:
            health_status = "🔴 POOR"
            print(f"   🎯 Overall System Health: {overall_health:.1f}% - {health_status}")
            print("   ⚠️ Several systems are struggling")
            print("   🔧 Intervention may be needed - check parameters")
        
        # 7. System Recommendations
        print(f"\n💡 SYSTEM IMPROVEMENT RECOMMENDATIONS:")
        print("-" * 60)
        
        if camera_stats['camera_errors'] > 5:
            print("   📷 Check camera sensor calibration and connections")
        
        if planning_stats['planning_success_rate'] < 70:
            print("   🗺️ Path planning struggling - check terrain difficulty or planner parameters")
        
        if tactile_stats['safety_warnings_total'] > 10:
            print("   👆 Too many safety warnings - reduce terrain difficulty")
        
        if control_stats['control_errors'] > 5:
            print("   🎮 Control system errors - check QP solver parameters")
        
        if nav_stats['fall_events'] > 3:
            print("   🧭 Frequent falls - check gait parameters or terrain difficulty")
        
        if overall_health >= 85:
            print("   🟢 All systems healthy - consider more challenging scenarios")
        
        print("=" * 100)

    def print_episode_summary(self, episode_info, iteration):
        """Print a comprehensive episode summary."""
        print(f"\n🎯 EPISODE {iteration} COMPLETE")
        print("=" * 70)
        
        # Performance summary
        base_height = episode_info.get('base_height', 'N/A')
        forward_speed = episode_info.get('forward_speed', 'N/A')
        orientation_tracking = episode_info.get('orientation_tracking', 'N/A')
        
        print(f"📊 PERFORMANCE SUMMARY:")
        print(f"   📈 Base Height: {base_height:.3f}m" if isinstance(base_height, (int, float)) else f"   📈 Base Height: {base_height}")
        print(f"   🏃 Forward Speed: {forward_speed:.3f}m/s" if isinstance(forward_speed, (int, float)) else f"   🏃 Forward Speed: {forward_speed}")
        print(f"   🔄 Orientation Error: {orientation_tracking:.3f}" if isinstance(orientation_tracking, (int, float)) else f"   🔄 Orientation Error: {orientation_tracking}")
        
        # Tactile performance
        tactile_performance = episode_info.get('tactile_performance', {})
        if tactile_performance:
            print(f"\n👆 TACTILE PERFORMANCE:")
            for metric, value in tactile_performance.items():
                if isinstance(value, (int, float)):
                    print(f"   • {metric}: {value:.3f}")
                else:
                    print(f"   • {metric}: {value}")
        
        # HA-teacher status
        ha_teacher_active = episode_info.get('ha_teacher_active', False)
        print(f"\n👨‍🏫 HA-TEACHER STATUS: {'🟢 ACTIVE' if ha_teacher_active else '🔴 INACTIVE'}")
        
        # Goal progress
        if hasattr(self, 'goal_distance'):
            current_distance = self.goal_distance.mean().item()
            print(f"\n🎯 NAVIGATION PROGRESS:")
            print(f"   📍 Distance to Goal: {current_distance:.3f}m")
        
        # PERFORMANCE ANALYSIS - NEW!
        self._analyze_and_report_performance(episode_info, iteration)
        
        print("=" * 70)

    def _analyze_and_report_performance(self, episode_info, iteration):
        """Analyze performance and provide clear feedback on how well the robot is doing."""
        try:
            print(f"\n🔍 PERFORMANCE ANALYSIS:")
            print("-" * 50)
            
            # Initialize performance scores
            scores = {}
            issues = []
            recommendations = []
            
            # 1. Base Height Analysis
            base_height = episode_info.get('base_height', None)
            if isinstance(base_height, (int, float)):
                if 0.15 <= base_height <= 0.35:  # Good height range
                    scores['base_height'] = "🟢 EXCELLENT"
                    print(f"📈 Base Height: {base_height:.3f}m - {scores['base_height']}")
                elif 0.1 <= base_height < 0.15 or 0.35 < base_height <= 0.4:
                    scores['base_height'] = "🟡 GOOD"
                    print(f"📈 Base Height: {base_height:.3f}m - {scores['base_height']}")
                else:
                    scores['base_height'] = "🔴 POOR"
                    issues.append("Base height is outside safe range")
                    if base_height < 0.1:
                        recommendations.append("Robot is too low - check for falls or terrain issues")
                    else:
                        recommendations.append("Robot is too high - check for unstable terrain or control issues")
                    print(f"📈 Base Height: {base_height:.3f}m - {scores['base_height']}")
            
            # 2. Forward Speed Analysis
            forward_speed = episode_info.get('forward_speed', None)
            if isinstance(forward_speed, (int, float)):
                if forward_speed > 0.5:  # Good forward progress
                    scores['forward_speed'] = "🟢 EXCELLENT"
                    print(f"🏃 Forward Speed: {forward_speed:.3f}m/s - {scores['forward_speed']}")
                elif forward_speed > 0.1:
                    scores['forward_speed'] = "🟡 GOOD"
                    print(f"🏃 Forward Speed: {forward_speed:.3f}m/s - {scores['forward_speed']}")
                else:
                    scores['forward_speed'] = "🔴 POOR"
                    issues.append("Robot is not making forward progress")
                    recommendations.append("Check if robot is stuck, falling, or has navigation issues")
                    print(f"🏃 Forward Speed: {forward_speed:.3f}m/s - {scores['forward_speed']}")
            
            # 3. Orientation Tracking Analysis
            orientation_tracking = episode_info.get('orientation_tracking', None)
            if isinstance(orientation_tracking, (int, float)):
                if orientation_tracking < 0.1:  # Good orientation control
                    scores['orientation_tracking'] = "🟢 EXCELLENT"
                    print(f"🔄 Orientation Error: {orientation_tracking:.3f} - {scores['orientation_tracking']}")
                elif orientation_tracking < 0.3:
                    scores['orientation_tracking'] = "🟡 GOOD"
                    print(f"🔄 Orientation Error: {orientation_tracking:.3f} - {scores['orientation_tracking']}")
                else:
                    scores['orientation_tracking'] = "🔴 POOR"
                    issues.append("High orientation tracking error")
                    recommendations.append("Robot is unstable - check gait parameters or terrain difficulty")
                    print(f"🔄 Orientation Error: {orientation_tracking:.3f} - {scores['orientation_tracking']}")
            
            # 4. Tactile Performance Analysis
            tactile_performance = episode_info.get('tactile_performance', {})
            if tactile_performance:
                print(f"\n👆 TACTILE PERFORMANCE ANALYSIS:")
                
                # Get comprehensive tactile summary
                if hasattr(self, '_tactile_sensor') and self._tactile_sensor is not None:
                    try:
                        tactile_summary = self._tactile_sensor.get_tactile_performance_summary()
                        tactile_recommendations = self._tactile_sensor.get_tactile_recommendations()
                        
                        # Display tactile performance summary
                        for category, description in tactile_summary.items():
                            print(f"   {category.title()}: {description}")
                        
                        # Display detailed metrics
                        print(f"\n   📊 DETAILED TACTILE METRICS:")
                        for metric, value in tactile_performance.items():
                            if isinstance(value, (int, float)):
                                if 'score' in metric.lower() or 'confidence' in metric.lower():
                                    print(f"      • {metric}: {value:.1f}%")
                                elif 'trend' in metric.lower():
                                    trend_icon = "📈" if value > 0 else "📉" if value < 0 else "➡️"
                                    print(f"      • {metric}: {trend_icon} {value:+.1f}%")
                                else:
                                    print(f"      • {metric}: {value:.3f}")
                            else:
                                print(f"      • {metric}: {value}")
                        
                        # Display recommendations
                        if tactile_recommendations:
                            print(f"\n   💡 TACTILE IMPROVEMENT RECOMMENDATIONS:")
                            for rec in tactile_recommendations:
                                print(f"      {rec}")
                    except Exception as e:
                        print(f"   ⚠️ Could not get tactile summary: {e}")
                        # Fallback to basic metrics
                        for metric, value in tactile_performance.items():
                            if isinstance(value, (int, float)):
                                if 'score' in metric.lower():
                                    if value >= 90:
                                        status = "🟢 EXCELLENT"
                                    elif value >= 70:
                                        status = "🟡 GOOD"
                                    else:
                                        status = "🔴 POOR"
                                    print(f"   • {metric}: {value:.1f}% - {status}")
                                else:
                                    print(f"   • {metric}: {value:.3f}")
                            else:
                                print(f"   • {metric}: {value}")
                else:
                    # Fallback to basic metrics if tactile sensor not available
                    for metric, value in tactile_performance.items():
                        if isinstance(value, (int, float)):
                            if 'score' in metric.lower():
                                if value >= 90:
                                    status = "🟢 EXCELLENT"
                                elif value >= 70:
                                    status = "🟡 GOOD"
                                else:
                                    status = "🔴 POOR"
                                print(f"   • {metric}: {value:.1f}% - {status}")
                            else:
                                print(f"   • {metric}: {value:.3f}")
                        else:
                            print(f"   • {metric}: {value}")
                
                # Safety Score
                safety_score = tactile_performance.get('safety_score', None)
                if safety_score is not None:
                    if safety_score >= 90:
                        scores['safety'] = "🟢 EXCELLENT"
                        print(f"   🛡️ Safety Score: {safety_score:.1f}% - {scores['safety']}")
                    elif safety_score >= 70:
                        scores['safety'] = "🟡 GOOD"
                        print(f"   🛡️ Safety Score: {safety_score:.1f}% - {scores['safety']}")
                    else:
                        scores['safety'] = "🔴 POOR"
                        issues.append("Low safety score - many safety warnings")
                        recommendations.append("Reduce terrain difficulty or improve safety parameters")
                        print(f"   🛡️ Safety Score: {safety_score:.1f}% - {scores['safety']}")
                
                # Terrain Stability
                terrain_stability = tactile_performance.get('terrain_stability', None)
                if terrain_stability is not None:
                    if terrain_stability < 0.05:
                        scores['terrain_stability'] = "🟢 EXCELLENT"
                        print(f"   🌍 Terrain Stability: {terrain_stability:.3f} - {scores['terrain_stability']}")
                    elif terrain_stability < 0.15:
                        scores['terrain_stability'] = "🟡 GOOD"
                        print(f"   🌍 Terrain Stability: {terrain_stability:.3f} - {scores['terrain_stability']}")
                    else:
                        scores['terrain_stability'] = "🔴 POOR"
                        issues.append("Unstable terrain classification")
                        recommendations.append("Terrain is too challenging - consider simpler terrain")
                        print(f"   🌍 Terrain Stability: {terrain_stability:.3f} - {scores['terrain_stability']}")
                
                # New tactile metrics
                terrain_difficulty = tactile_performance.get('terrain_difficulty', None)
                if terrain_difficulty is not None:
                    if terrain_difficulty < 30:
                        print(f"   🏔️ Terrain Difficulty: {terrain_difficulty:.1f}% - 🟢 EASY")
                    elif terrain_difficulty < 60:
                        print(f"   🏔️ Terrain Difficulty: {terrain_difficulty:.1f}% - 🟡 MODERATE")
                    else:
                        print(f"   🏔️ Terrain Difficulty: {terrain_difficulty:.1f}% - 🔴 CHALLENGING")
                
                adaptation_effectiveness = tactile_performance.get('adaptation_effectiveness', None)
                if adaptation_effectiveness is not None:
                    if adaptation_effectiveness >= 70:
                        print(f"   🔄 Adaptation Effectiveness: {adaptation_effectiveness:.1f}% - 🟢 EXCELLENT")
                    elif adaptation_effectiveness >= 40:
                        print(f"   🔄 Adaptation Effectiveness: {adaptation_effectiveness:.1f}% - 🟡 GOOD")
                    else:
                        print(f"   🔄 Adaptation Effectiveness: {adaptation_effectiveness:.1f}% - 🔴 POOR")
                
                tactile_learning = tactile_performance.get('tactile_learning_progress', None)
                if tactile_learning is not None:
                    if tactile_learning >= 75:
                        print(f"   🧠 Tactile Learning: {tactile_learning:.1f}% - 🟢 EXCELLENT")
                    elif tactile_learning >= 50:
                        print(f"   🧠 Tactile Learning: {tactile_learning:.1f}% - 🟡 GOOD")
                    else:
                        print(f"   🧠 Tactile Learning: {tactile_learning:.1f}% - 🔴 POOR")
            
            # 5. HA-Teacher Analysis
            ha_teacher_active = episode_info.get('ha_teacher_active', False)
            if ha_teacher_active:
                print(f"👨‍🏫 HA-Teacher: 🟢 ACTIVE - {self._analyze_ha_teacher_usage()}")
            else:
                print(f"👨‍🏫 HA-Teacher: 🔴 INACTIVE - Robot is performing safely without intervention")
            
            # 6. Overall Performance Assessment
            print(f"\n📊 OVERALL PERFORMANCE ASSESSMENT:")
            print("-" * 40)
            
            # Count scores
            excellent_count = sum(1 for score in scores.values() if "EXCELLENT" in score)
            good_count = sum(1 for score in scores.values() if "GOOD" in score)
            poor_count = sum(1 for score in scores.values() if "POOR" in score)
            total_metrics = len(scores)
            
            if excellent_count >= total_metrics * 0.7:
                overall = "🟢 EXCELLENT"
                print(f"🎯 Overall Performance: {overall}")
                print("   🎉 Robot is performing exceptionally well!")
                print("   💡 Consider increasing terrain difficulty or training speed")
            elif good_count >= total_metrics * 0.5:
                overall = "🟡 GOOD"
                print(f"🎯 Overall Performance: {overall}")
                print("   👍 Robot is performing well with room for improvement")
                print("   💡 Continue training - performance should improve")
            else:
                overall = "🔴 POOR"
                print(f"🎯 Overall Performance: {overall}")
                print("   ⚠️ Robot is struggling - intervention may be needed")
            
            # 7. Issues and Recommendations
            if issues:
                print(f"\n⚠️ IDENTIFIED ISSUES:")
                for i, issue in enumerate(issues, 1):
                    print(f"   {i}. {issue}")
            
            if recommendations:
                print(f"\n💡 RECOMMENDATIONS:")
                for i, rec in enumerate(recommendations, 1):
                    print(f"   {i}. {rec}")
            
            # 8. Training Progress Assessment
            if iteration > 10:
                print(f"\n📈 TRAINING PROGRESS ASSESSMENT:")
                if overall == "🟢 EXCELLENT":
                    print("   🚀 Training is progressing excellently!")
                    print("   🎯 Consider more challenging scenarios")
                elif overall == "🟡 GOOD":
                    print("   📚 Training is progressing well")
                    print("   🔄 Continue current approach")
                else:
                    print("   🚨 Training may need adjustment")
                    print("   🔧 Consider reducing learning rate or terrain difficulty")
            
            print("-" * 50)
        except Exception as e:
            print(f"Warning: Error in performance analysis: {e}")
            print("Performance analysis could not be completed")

    def _analyze_ha_teacher_usage(self):
        """Analyze HA-teacher usage patterns."""
        if hasattr(self, 'ha_teacher') and self.ha_teacher is not None:
            activation_ratio = self.ha_teacher.get_activation_ratio()
            
            if activation_ratio < 0.1:
                return "Minimal intervention needed - robot is very stable"
            elif activation_ratio < 0.3:
                return "Moderate intervention - robot needs some help"
            else:
                return "Frequent intervention - robot is struggling with terrain"
        
        return "Status unknown"

    def print_tactile_performance_summary(self, iteration):
        """Print a comprehensive tactile performance summary."""
        if not hasattr(self, '_tactile_sensor') or self._tactile_sensor is None:
            print("👆 Tactile Sensor: Not available")
            return
        
        print(f"\n👆 TACTILE PERFORMANCE SUMMARY - Episode {iteration}")
        print("=" * 80)
        
        # Get tactile metrics and summary
        tactile_metrics = self._tactile_sensor.get_performance_metrics()
        tactile_summary = self._tactile_sensor.get_tactile_performance_summary()
        tactile_recommendations = self._tactile_sensor.get_tactile_recommendations()
        
        # 1. Overall Tactile Performance
        print("🎯 OVERALL TACTILE PERFORMANCE:")
        print("-" * 50)
        for category, description in tactile_summary.items():
            print(f"   {category.title()}: {description}")
        
        # 2. Detailed Metrics
        print(f"\n📊 DETAILED TACTILE METRICS:")
        print("-" * 50)
        
        # Safety metrics
        safety_score = tactile_metrics.get('safety_score', 0)
        safety_trend = tactile_metrics.get('safety_trend', 0)
        print(f"   🛡️ Safety Score: {safety_score:.1f}%")
        if safety_trend != 0:
            trend_icon = "📈" if safety_trend > 0 else "📉"
            print(f"      Trend: {trend_icon} {safety_trend:+.1f}%")
        
        # Terrain metrics
        terrain_stability = tactile_metrics.get('terrain_stability', 0)
        terrain_confidence = tactile_metrics.get('terrain_confidence', 0)
        terrain_difficulty = tactile_metrics.get('terrain_difficulty', 0)
        print(f"   🌍 Terrain Stability: {terrain_stability:.3f}")
        print(f"   🧠 Terrain Confidence: {terrain_confidence:.1%}")
        print(f"   🏔️ Terrain Difficulty: {terrain_difficulty:.1f}%")
        
        # Adaptation metrics
        adaptation_eff = tactile_metrics.get('adaptation_effectiveness', 0)
        stride_adapt = tactile_metrics.get('stride_adaptation', 0)
        swing_adapt = tactile_metrics.get('swing_adaptation', 0)
        contact_adapt = tactile_metrics.get('contact_adaptation', 0)
        print(f"   🔄 Adaptation Effectiveness: {adaptation_eff:.1f}%")
        print(f"      Stride Adaptation: {stride_adapt:.3f}")
        print(f"      Swing Height Adaptation: {swing_adapt:.3f}")
        print(f"      Contact Time Adaptation: {contact_adapt:.3f}")
        
        # Contact metrics
        contact_ratio = tactile_metrics.get('foot_contact_ratio', 0)
        contact_stability = tactile_metrics.get('contact_stability', 0)
        print(f"   👣 Foot Contact Ratio: {contact_ratio:.1%}")
        print(f"   📍 Contact Stability: {contact_stability:.1f}%")
        
        # Learning progress
        learning_prog = tactile_metrics.get('tactile_learning_progress', 0)
        print(f"   🧠 Tactile Learning Progress: {learning_prog:.1f}%")
        
        # 3. Performance Assessment
        print(f"\n📈 TACTILE PERFORMANCE ASSESSMENT:")
        print("-" * 50)
        
        # Count performance levels
        excellent_count = sum(1 for desc in tactile_summary.values() if "EXCELLENT" in desc)
        good_count = sum(1 for desc in tactile_summary.values() if "GOOD" in desc)
        poor_count = sum(1 for desc in tactile_summary.values() if "POOR" in desc)
        total_categories = len(tactile_summary)
        
        if excellent_count >= total_categories * 0.7:
            overall = "🟢 EXCELLENT"
            print(f"   🎯 Overall Tactile Performance: {overall}")
            print("   🎉 Tactile system is performing exceptionally well!")
            print("   💡 Consider more challenging terrain or faster learning")
        elif good_count >= total_categories * 0.5:
            overall = "🟡 GOOD"
            print(f"   🎯 Overall Tactile Performance: {overall}")
            print("   👍 Tactile system is performing well with room for improvement")
            print("   💡 Continue training - tactile performance should improve")
        else:
            overall = "🔴 POOR"
            print(f"   🎯 Overall Tactile Performance: {overall}")
            print("   ⚠️ Tactile system is struggling - intervention may be needed")
        
        # 4. Specific Insights
        print(f"\n🔍 TACTILE INSIGHTS:")
        print("-" * 50)
        
        # Safety insights
        if safety_score < 70:
            print("   ⚠️ Safety concerns detected - many safety warnings")
        elif safety_score >= 90:
            print("   🟢 Excellent safety performance - minimal warnings")
        
        # Terrain insights
        if terrain_difficulty > 70:
            print("   🏔️ Very challenging terrain - may be too difficult for current capabilities")
        elif terrain_difficulty < 30:
            print("   🟢 Easy terrain - consider increasing difficulty for better learning")
        
        # Adaptation insights
        if adaptation_eff < 40:
            print("   🔄 Limited terrain adaptation - may need parameter tuning")
        elif adaptation_eff >= 70:
            print("   🟢 Excellent terrain adaptation - robot is very responsive")
        
        # Learning insights
        if learning_prog < 50:
            print("   🧠 Slow tactile learning - may need more diverse experiences")
        elif learning_prog >= 75:
            print("   🟢 Rapid tactile learning - excellent progress")
        
        # 5. Recommendations
        if tactile_recommendations:
            print(f"\n💡 TACTILE IMPROVEMENT RECOMMENDATIONS:")
            print("-" * 50)
            for i, rec in enumerate(tactile_recommendations, 1):
                print(f"   {i}. {rec}")
        
        # 6. Training Progress
        if iteration > 10:
            print(f"\n📊 TACTILE TRAINING PROGRESS:")
            print("-" * 50)
            if overall == "🟢 EXCELLENT":
                print("   🚀 Tactile training is progressing excellently!")
                print("   🎯 Consider more challenging scenarios or faster learning rates")
            elif overall == "🟡 GOOD":
                print("   📚 Tactile training is progressing well")
                print("   🔄 Continue current approach - steady improvement expected")
            else:
                print("   🚨 Tactile training may need adjustment")
                print("   🔧 Consider reducing terrain difficulty or learning rate")
        
        print("=" * 80)

    def print_training_metrics(self, iteration, episode_info):
        """Print informative training metrics to console."""
        if iteration % 10 == 0:  # Print every 10 iterations to avoid spam
            print(f"\n📊 Training Metrics - Iteration {iteration}")
            print("-" * 60)
            
            # Basic robot state
            base_height = episode_info.get('base_height', 'N/A')
            forward_speed = episode_info.get('forward_speed', 'N/A')
            orientation_tracking = episode_info.get('orientation_tracking', 'N/A')
            
            print(f"🤖 Robot Performance:")
            print(f"   📈 Base Height: {base_height:.3f}m" if isinstance(base_height, (int, float)) else f"   📈 Base Height: {base_height}")
            print(f"   🏃 Forward Speed: {forward_speed:.3f}m/s" if isinstance(forward_speed, (int, float)) else f"   🏃 Forward Speed: {forward_speed}")
            print(f"   🔄 Orientation Error: {orientation_tracking:.3f}" if isinstance(orientation_tracking, (int, float)) else f"   🔄 Orientation Error: {orientation_tracking}")
            
            # Tactile performance
            tactile_performance = episode_info.get('tactile_performance', {})
            if tactile_performance:
                print(f"👆 Tactile Performance:")
                for metric, value in tactile_performance.items():
                    if isinstance(value, (int, float)):
                        print(f"   • {metric}: {value:.3f}")
                    else:
                        print(f"   • {metric}: {value}")
            
            # HA-teacher status
            ha_teacher_active = episode_info.get('ha_teacher_active', False)
            print(f"👨‍🏫 HA-Teacher: {'🟢 ACTIVE' if ha_teacher_active else '🔴 INACTIVE'}")
            
            # Reward breakdown
            reward_components = {}
            for key, value in episode_info.items():
                if key.endswith('_reward') and isinstance(value, (int, float)):
                    reward_components[key] = value
            
            if reward_components:
                print(f"💰 Reward Components:")
                for component, value in reward_components.items():
                    print(f"   • {component}: {value:.3f}")
            
            print("-" * 60)

    def _is_terminate(self):
        """Check the robot termination"""
        is_terminate = torch.full((self._num_envs,), False, dtype=torch.bool, device=self._device)

        # Planning termination
        if self._config.get('terminate_on_destination_reach', False):
            is_terminate = torch.logical_or(is_terminate, to_torch(not self._planner.planning_flag, dtype=torch.bool,
                                                                   device=self._device))
        # Body contact termination
        if self._config.get('terminate_on_body_contact', False):
            is_terminate = torch.logical_or(is_terminate, self._robot.has_body_contact)

        if self._config.get('terminate_on_dense_body_contact', False):
            is_terminate = torch.logical_or(is_terminate, self._robot.has_dense_body_contact)

        if self._config.get('terminate_on_limb_contact', False):
            limb_contact = torch.logical_or(self._robot.calf_contacts, self._robot.thigh_contacts)
            limb_contact = torch.sum(limb_contact, dim=1)
            is_terminate = torch.logical_or(is_terminate, limb_contact > 0)

        # Yaw deviation termination
        if self._config.get('terminate_on_yaw_deviation', False):
            yaw_diff = torch.abs(self.goal_yaw_difference)
            terminate_by_yaw = yaw_diff > self._config.yaw_deviation_threshold
            is_terminate = torch.logical_or(is_terminate, terminate_by_yaw)

        # Maximum steps
        if self._config.get('terminate_on_timeout', False):
            timeout = self._episode_terminated()
            is_terminate = torch.logical_or(is_terminate, timeout)

        # Out of terrain region
        if self._config.get('terminate_on_out_of_terrain', False):
            x_range, y_range = self._terrain_region
            curr_pos = self._robot.base_position_world[:, :2]
            in_x_range = (curr_pos[:, 0] >= x_range[0]) & (curr_pos[:, 0] <= x_range[1])
            in_y_range = (curr_pos[:, 1] >= y_range[0]) & (curr_pos[:, 1] <= y_range[1])
            in_range = in_x_range & in_y_range
            is_terminate = torch.logical_or(is_terminate, ~in_range)  # terminate when out of region

        return is_terminate

    def _is_fail(self):
        """Check the robot failure according to defined safety condition (hard constraint)"""
        gravity_threshold = 0.1
        is_fail = torch.logical_or(
            # self._robot.projected_gravity[:, 2] < gravity_threshold,
            torch.full((self._num_envs,), False, dtype=torch.bool, device=self._device),
            self._robot.base_position_world[:, 2] < self._config.get('terminate_on_height', 0.12))
        return is_fail

    def _is_done(self):
        """Check done or not"""
        # Check the system's failure
        is_fail = self._is_fail()
        if torch.any(is_fail):
            self._extras["fails"] += is_fail.sum()
            
            # Update navigation statistics for failures
            self.update_system_statistics('navigation', 'fall_events', is_fail.sum().item())

        # Check the termination
        is_terminated = self._is_terminate()
        
        # Update navigation statistics
        if hasattr(self, 'goal_distance'):
            current_distance = self.goal_distance.mean().item()
            if hasattr(self, 'last_goal_distance'):
                distance_traveled = abs(self.last_goal_distance - current_distance)
                self.update_system_statistics('navigation', 'distance_traveled', distance_traveled)
            
            # Calculate goal progress
            if hasattr(self, '_initial_goal_distance'):
                progress = max(0, (self._initial_goal_distance - current_distance) / self._initial_goal_distance * 100)
                self.update_system_statistics('navigation', 'goal_progress', progress, increment=False)
        
        # Save video when episode ends
        if self._enable_recording and (torch.any(is_terminated) or torch.any(is_fail)):
            self.stop_recording()
        
        # if torch.any(is_terminated):
        #     import pdb
        #     pdb.set_trace()

        return torch.logical_or(is_terminated, is_fail), is_fail

    @property
    def device(self):
        return self._device

    @property
    def robot(self):
        return self._robot

    @property
    def gait_generator(self):
        return self._gait_generator

    @property
    def torque_optimizer(self):
        return self._torque_optimizer

    @property
    def goal_position(self):
        return self._goal_position

    @property
    def goal_distance(self):
        base_position = self._robot.base_position_world
        distance = torch.sqrt(
            torch.sum(torch.square(base_position[:, :2] - self._goal_position[:, :2]), dim=1))
        return distance

    @property
    def goal_yaw_difference(self):
        base_yaw_world = self._robot.base_orientation_rpy[:, 2]
        base_position_xy = self._robot.base_position_world[:, :2]
        goal_position_xy = self._goal_position[:, :2]

        delta_position_xy = goal_position_xy - base_position_xy
        goal_yaw_world = torch.atan2(delta_position_xy[:, 1], delta_position_xy[:, 0])

        # yaw_diff = goal_yaw_world - base_yaw_world

        # Wrap to [-pi, pi]
        # yaw_diff = (yaw_diff + torch.pi) % (2 * torch.pi) - torch.pi

        # Wrap to [0, pi]
        yaw_diff = torch.abs(goal_yaw_world - base_yaw_world)

        return to_torch(yaw_diff, device=self._device)

    @property
    def planner(self):
        return self._planner

    @property
    def action_space(self):
        return self._action_lb, self._action_ub

    @property
    def observation_space(self):
        return self._observation_lb, self._observation_ub

    @property
    def num_envs(self):
        return self._num_envs

    @property
    def num_obs(self):
        return self._observation_lb.shape[0]

    @property
    def num_privileged_obs(self):
        return None

    @property
    def num_actions(self):
        return self._action_lb.shape[0]

    @property
    def max_episode_length(self):
        return self._episode_length

    @property
    def episode_length_buf(self):
        return self._step_count

    @episode_length_buf.setter
    def episode_length_buf(self, new_length: torch.Tensor):
        self._step_count = to_torch(new_length, device=self._device)

    def capture_frame(self):
        """Capture current frame for video recording."""
        if self._enable_recording and self._viewer is not None:
            try:
                # Capture frame from viewer
                frame = self._gym.get_camera_image(
                    self._sim, 
                    self._viewer, 
                    gymapi.IMAGE_COLOR
                )
                if frame is not None:
                    self._recording_frames.append(frame)
            except Exception as e:
                print(f"Frame capture error: {e}")

    def save_video(self, episode_num=None):
        """Save recorded frames as video file."""
        if not self._enable_recording or not self._recording_frames:
            return
        
        try:
            import cv2
            import os
            
            if episode_num is None:
                episode_num = self._recording_episode
            
            # Create filename
            video_filename = os.path.join(
                self._recording_path, 
                f"go2_tactile_episode_{episode_num:04d}.mp4"
            )
            
            # Get frame dimensions
            if self._recording_frames:
                height, width = self._recording_frames[0].shape[:2]
                
                # Create video writer
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(video_filename, fourcc, 30.0, (width, height))
                
                # Write frames
                for frame in self._recording_frames:
                    out.write(frame)
                
                out.release()
                print(f"Video saved: {video_filename}")
                
                # Clear frames for next episode
                self._recording_frames = []
                self._recording_episode += 1
                
        except ImportError:
            print("OpenCV not available, cannot save video")
        except Exception as e:
            print(f"Video saving error: {e}")

    def start_recording(self):
        """Start video recording for current episode."""
        if self._enable_recording:
            self._recording_frames = []
            print(f"Started recording episode {self._recording_episode}")

    def stop_recording(self):
        """Stop recording and save video."""
        if self._enable_recording:
            self.save_video()
            print("Recording stopped and video saved")

    @property
    def enable_recording(self):
        """Get video recording status."""
        return self._enable_recording

    @enable_recording.setter
    def enable_recording(self, value: bool):
        """Enable/disable video recording."""
        self._enable_recording = value
        if value:
            import os
            os.makedirs(self._recording_path, exist_ok=True)
            print(f"Video recording enabled. Videos will be saved to: {self._recording_path}")
        else:
            print("Video recording disabled")

    @property
    def recording_path(self):
        """Get video recording path."""
        return self._recording_path

    @recording_path.setter
    def recording_path(self, path: str):
        """Set video recording path."""
        self._recording_path = path
        if self._enable_recording:
            import os
            os.makedirs(self._recording_path, exist_ok=True)
            print(f"Video recording path changed to: {self._recording_path}")

    def set_recording_frequency(self, capture_every_n_steps: int = 5):
        """Set how often to capture frames (every N steps)."""
        self._capture_frequency = capture_every_n_steps
        print(f"Frame capture frequency set to every {capture_every_n_steps} steps")

    def _update_training_history(self, episode_info):
        """Update training history for trend analysis."""
        # Get current episode metrics
        base_height = episode_info.get('base_height', None)
        forward_speed = episode_info.get('forward_speed', None)
        orientation_tracking = episode_info.get('orientation_tracking', None)
        tactile_performance = episode_info.get('tactile_performance', {})
        safety_score = tactile_performance.get('safety_score', None) if tactile_performance else None
        ha_teacher_active = episode_info.get('ha_teacher_active', False)
        
        # Store in history
        if base_height is not None:
            self._training_history['base_heights'].append(base_height)
        if forward_speed is not None:
            self._training_history['forward_speeds'].append(forward_speed)
        if orientation_tracking is not None:
            self._training_history['orientation_errors'].append(orientation_tracking)
        if safety_score is not None:
            self._training_history['safety_scores'].append(safety_score)
        
        # Convert boolean to int for tracking
        self._training_history['ha_teacher_activations'].append(1 if ha_teacher_active else 0)
        
        # Keep only last 100 episodes to avoid memory issues
        max_history = 100
        for key in self._training_history:
            if len(self._training_history[key]) > max_history:
                self._training_history[key] = self._training_history[key][-max_history:]

    def _analyze_training_trends(self):
        """Analyze training trends and provide insights."""
        if len(self._training_history['base_heights']) < 10:
            return  # Need more data for trend analysis
        
        print(f"\n📈 TRAINING TREND ANALYSIS (Episodes {self._episode_count-19}-{self._episode_count}):")
        print("-" * 60)
        
        trends = {}
        
        # 1. Base Height Trend
        if len(self._training_history['base_heights']) >= 10:
            recent_heights = self._training_history['base_heights'][-10:]
            early_heights = self._training_history['base_heights'][-20:-10]
            if len(early_heights) >= 10:
                height_trend = self._calculate_trend(early_heights, recent_heights)
                trends['base_height'] = height_trend
                self._print_trend("Base Height", height_trend, "m", "stable height")
        
        # 2. Forward Speed Trend
        if len(self._training_history['forward_speeds']) >= 10:
            recent_speeds = self._training_history['forward_speeds'][-10:]
            early_speeds = self._training_history['forward_speeds'][-20:-10]
            if len(early_speeds) >= 10:
                speed_trend = self._calculate_trend(early_speeds, recent_speeds)
                trends['forward_speed'] = speed_trend
                self._print_trend("Forward Speed", speed_trend, "m/s", "movement capability")
        
        # 3. Orientation Error Trend
        if len(self._training_history['orientation_errors']) >= 10:
            recent_errors = self._training_history['orientation_errors'][-10:]
            early_errors = self._training_history['orientation_errors'][-20:-10]
            if len(early_errors) >= 10:
                error_trend = self._calculate_trend(early_errors, recent_errors)
                # For errors, negative trend is good (errors decreasing)
                trends['orientation_error'] = -error_trend  # Invert for interpretation
                self._print_trend("Orientation Error", -error_trend, "rad", "stability")
        
        # 4. Safety Score Trend
        if len(self._training_history['safety_scores']) >= 10:
            recent_safety = self._training_history['safety_scores'][-10:]
            early_safety = self._training_history['safety_scores'][-20:-10]
            if len(early_safety) >= 10:
                safety_trend = self._calculate_trend(early_safety, recent_safety)
                trends['safety_score'] = safety_trend
                self._print_trend("Safety Score", safety_trend, "%", "safety performance")
        
        # 5. HA-Teacher Activation Trend
        if len(self._training_history['ha_teacher_activations']) >= 10:
            recent_activations = self._training_history['ha_teacher_activations'][-10:]
            early_activations = self._training_history['ha_teacher_activations'][-20:-10]
            if len(early_activations) >= 10:
                activation_trend = self._calculate_trend(early_activations, recent_activations)
                # For activations, negative trend is good (less intervention needed)
                trends['ha_teacher'] = -activation_trend  # Invert for interpretation
                self._print_trend("HA-Teacher Usage", -activation_trend, "frequency", "independence")
        
        # 6. Overall Training Assessment
        self._assess_overall_training_progress(trends)
        
        print("-" * 60)

    def _calculate_trend(self, early_values, recent_values):
        """Calculate trend between early and recent values."""
        if len(early_values) == 0 or len(recent_values) == 0:
            return 0.0
        
        early_avg = sum(early_values) / len(early_values)
        recent_avg = sum(recent_values) / len(recent_values)
        
        # Calculate percentage change
        if early_avg != 0:
            return ((recent_avg - early_avg) / early_avg) * 100
        else:
            return 0.0

    def _print_trend(self, metric_name, trend, unit, description):
        """Print a formatted trend line."""
        if trend > 5:
            trend_icon = "📈"
            trend_desc = "IMPROVING"
            color = "🟢"
        elif trend > -5:
            trend_icon = "➡️"
            trend_desc = "STABLE"
            color = "🟡"
        else:
            trend_icon = "📉"
            trend_desc = "DEGRADING"
            color = "🔴"
        
        print(f"   {trend_icon} {metric_name}: {trend:+.1f}% {color} {trend_desc}")
        print(f"      {description} is {trend_desc.lower()}")

    def _assess_overall_training_progress(self, trends):
        """Assess overall training progress based on trends."""
        print(f"\n🎯 OVERALL TRAINING PROGRESS ASSESSMENT:")
        
        # Count improving vs degrading metrics
        improving = sum(1 for trend in trends.values() if trend > 5)
        degrading = sum(1 for trend in trends.values() if trend < -5)
        stable = len(trends) - improving - degrading
        
        total_metrics = len(trends)
        
        if improving >= total_metrics * 0.6:
            print("   🚀 EXCELLENT PROGRESS!")
            print("   🎉 Most metrics are improving significantly")
            print("   💡 Training is working very well - consider increasing difficulty")
        elif improving >= total_metrics * 0.4:
            print("   👍 GOOD PROGRESS!")
            print("   📈 Several metrics are improving")
            print("   💡 Continue current training approach")
        elif degrading >= total_metrics * 0.6:
            print("   🚨 CONCERNING TREND!")
            print("   📉 Most metrics are degrading")
            print("   ⚠️ Training may need adjustment - check learning parameters")
        elif degrading >= total_metrics * 0.4:
            print("   ⚠️ MIXED PROGRESS!")
            print("   🔄 Some metrics improving, some degrading")
            print("   💡 Monitor closely - may need parameter tuning")
        else:
            print("   🔄 STABLE PROGRESS!")
            print("   ➡️ Most metrics are stable")
            print("   💡 Performance is consistent - may need more training time")
        
        # Specific recommendations based on trends
        print(f"\n💡 SPECIFIC RECOMMENDATIONS:")
        
        if 'base_height' in trends and trends['base_height'] < -10:
            print("   • Base height is degrading - check terrain difficulty or gait parameters")
        
        if 'forward_speed' in trends and trends['forward_speed'] < -10:
            print("   • Movement capability is decreasing - check navigation or control parameters")
        
        if 'orientation_error' in trends and trends['orientation_error'] < -10:
            print("   • Stability is improving - good sign!")
        
        if 'safety_score' in trends and trends['safety_score'] < -10:
            print("   • Safety performance is degrading - reduce terrain difficulty")
        
        if 'ha_teacher' in trends and trends['ha_teacher'] < -10:
            print("   • HA-Teacher usage is decreasing - robot becoming more independent!")
        
        # Learning rate recommendations
        if improving >= total_metrics * 0.7:
            print("   • Consider increasing learning rate for faster progress")
        elif degrading >= total_metrics * 0.5:
            print("   • Consider reducing learning rate to stabilize training")
        
        # Terrain difficulty recommendations
        if 'safety_score' in trends and trends['safety_score'] > 15:
            print("   • Safety improving significantly - consider more challenging terrain")
        elif 'safety_score' in trends and trends['safety_score'] < -15:
            print("   • Safety degrading - reduce terrain difficulty")
