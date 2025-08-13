import time

import os
import cv2
import numpy as np
import open3d as o3d
from typing import List, Any

import pylab as p
from matplotlib import pyplot as plt
from isaacgym import gymapi, gymtorch
from scipy.interpolate import griddata
from scipy.spatial.transform import Rotation


class RGBDCamera:
    def __init__(self,
                 robot: Any,
                 sim: Any,
                 env: Any,
                 viewer: Any,
                 attached_rigid_body_index_in_env,
                 resolution=(640, 480)):
        # resolution=(1920, 1080)):

        self._robot = robot
        self._sim = sim
        self._gym = gymapi.acquire_gym()
        self._viewer = viewer
        self._env_handle = env
        self._img_width = resolution[0]
        self._img_height = resolution[1]
        self._attached_rigid_body = attached_rigid_body_index_in_env
        self._camera_handle = self.add_camera()
        self._camera_handle2 = self.add_dog_camera()
        self._img_save_folder = f"data"

        self._video_cnt = 0
        self._frame_cnt = 0

        self._camera_gpu_warmup()

    def _camera_gpu_warmup(self):
        self._gym.render_all_camera_sensors(self._sim)
        self._gym.start_access_image_tensors(self._sim)

        color_image = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle, gymapi.IMAGE_COLOR)
        depth_image = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle, gymapi.IMAGE_DEPTH)

        self._gym.end_access_image_tensors(self._sim)

    def add_camera(self):
        # create camera
        camera_props = gymapi.CameraProperties()
        camera_props.width = self._img_width
        camera_props.height = self._img_height
        camera_props.enable_tensors = True  # Enable tensor output for the camera
        camera_props.near_plane = 0.1  # Minimum distance
        camera_props.far_plane = 10.0  # Maximum distance
        camera_horizontal_fov = 90
        camera_props.horizontal_fov = camera_horizontal_fov
        camera_handle = self._gym.create_camera_sensor(self._env_handle, camera_props)
        camera_pos = [0, 0, 2]

        local_transform = gymapi.Transform()
        local_transform.p = gymapi.Vec3(*camera_pos)
        local_transform.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 1, 0), np.radians(30.0))
        self._gym.attach_camera_to_body(camera_handle, self._env_handle, self._attached_rigid_body, local_transform,
                                        gymapi.FOLLOW_TRANSFORM)
        return camera_handle

    def add_dog_camera(self):
        # create camera
        camera_props = gymapi.CameraProperties()
        camera_props.width = self._img_width
        camera_props.height = self._img_height
        camera_props.enable_tensors = True  # Enable tensor output for the camera
        camera_props.near_plane = 0.1  # Minimum distance
        camera_props.far_plane = 10.0  # Maximum distance
        camera_horizontal_fov = 87
        camera_props.horizontal_fov = camera_horizontal_fov
        camera_handle = self._gym.create_camera_sensor(self._env_handle, camera_props)
        camera_pos = [0.235, 0, 0.02]
        # camera_pos = [0.235, 0, 0.5]

        local_transform = gymapi.Transform()
        local_transform.p = gymapi.Vec3(*camera_pos)
        # local_transform.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 1, 0), np.radians(25.0))
        self._gym.attach_camera_to_body(camera_handle, self._env_handle, self._attached_rigid_body, local_transform,
                                        gymapi.FOLLOW_TRANSFORM)
        return camera_handle

    def get_current_frame(self, img_save=True, img_show=True):
        # import pdb
        # pdb.set_trace()
        try:
            self._gym.render_all_camera_sensors(self._sim)
            self._gym.start_access_image_tensors(self._sim)
            color_img = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle2, gymapi.IMAGE_COLOR)
            depth_img = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle2, gymapi.IMAGE_DEPTH)
            self._gym.end_access_image_tensors(self._sim)
            
            # Update camera statistics
            if hasattr(self, '_env') and hasattr(self._env, 'update_system_statistics'):
                self._env.update_system_statistics('camera', 'frames_captured')
            
        except Exception as e:
            # Update camera error statistics
            if hasattr(self, '_env') and hasattr(self._env, 'update_system_statistics'):
                self._env.update_system_statistics('camera', 'camera_errors')
            print(f"Camera error: {e}")
            return None, None

        # Processing the color image
        rgba_image = np.frombuffer(color_img, dtype=np.uint8).reshape(self._img_height, self._img_width, 4)
        rgb_image = rgba_image[:, :, :3]
        rgb_img = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        # Processing the depth image
        depth_mask = depth_img == -np.inf
        depth_img = self.replace_inf_with_second_smallest(depth_img)
        depth_normalized = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)

        depth_colored = np.zeros((*depth_img.shape, 3), dtype=np.uint8)
        depth_colored[depth_mask] = cv2.applyColorMap(depth_normalized[depth_mask], cv2.COLORMAP_JET).reshape(-1, 3)

        # Show image flag
        if img_show:
            cv2.imshow('RGB Image', rgb_img)
            cv2.imshow('Depth Image', depth_normalized)
            cv2.imshow('Depth Color Image', depth_colored)

        # Save image
        if img_save:
            rgb_folder = f"{self._img_save_folder}/rgb"  # RGB
            depth_folder = f"{self._img_save_folder}/depth"  # Depth
            depth_color_folder = f"{self._img_save_folder}/depth_color"  # Depth Color
            os.makedirs(rgb_folder, exist_ok=True)
            os.makedirs(depth_folder, exist_ok=True)
            os.makedirs(depth_color_folder, exist_ok=True)
            cv2.imwrite(f'{rgb_folder}/rgb_{self._video_cnt}.png', rgb_img)
            cv2.imwrite(f'{depth_folder}/depth_{self._video_cnt}.png', depth_normalized)
            cv2.imwrite(f'{depth_color_folder}/depth_color_{self._video_cnt}.png', depth_colored)
            self._video_cnt += 1

        # combined_image = np.hstack((rgb_img, depth_colored))
        # cv2.imshow('Image', combined_image)
        cv2.waitKey(1)

        is_all_zero = np.count_nonzero(depth_normalized) == 0
        if is_all_zero:
            np.savetxt('depth_error.txt', depth_img)

        self._frame_cnt += 1
        return rgb_img, depth_normalized

    def replace_inf_with_second_smallest(self, depth_image):
        """
        Replace all `inf` values in a depth image with the second-smallest finite value.

        Args:
            depth_image (np.ndarray): Input depth image (2D array).

        Returns:
            np.ndarray: Depth image with `inf` values replaced.
        """
        # print(f"depth_image: {depth_image}")

        # Flatten the array and filter finite values
        finite_values = depth_image[np.isfinite(depth_image)]

        if len(finite_values) < 2:
            raise ValueError(
                "The depth image does not have enough finite values to determine the second smallest.")

        # Find the unique sorted finite values
        unique_values = np.unique(finite_values)

        if len(unique_values) < 2:
            raise ValueError(
                "The depth image does not have enough unique finite values for a valid replacement.")

        # The second smallest value
        # second_smallest = unique_values[1]
        second_smallest = -500

        # Replace `inf` values with the second-smallest value
        result = np.copy(depth_image)
        result[np.isinf(result)] = second_smallest

        return result

    def get_bev_map(self,
                    roi_x_range=(45, 60),
                    roi_y_range=(-6, 6),
                    roi_z_range=(-2.5, 2.5),
                    grid_size=0.015,
                    reverse_xy=True,
                    show_map=False,
                    as_occupancy=False,
                    occupancy_z_range=(-0.1, 0.2),
                    save_map=False,
                    cmap="turbo"
                    ):
        """ Creates an 2D birds eye view representation of the point cloud data."""
        start_time = time.time()
        
        try:
            # Get point cloud data
            o3d_pcd_wd = self.get_pcd_data(in_world_frame=True, write_ply=False, filename="wd.ply")  # pcd in world frame
            
            if o3d_pcd_wd is None:
                # Update camera error statistics
                if hasattr(self, '_env') and hasattr(self._env, 'update_system_statistics'):
                    self._env.update_system_statistics('camera', 'camera_errors')
                return None
            
            raw_pcd_wd = np.asarray(o3d_pcd_wd.points)

            # Region of Interest (ROI) Center
            # roi_x_center = camera_pose.x
            # roi_y_center = camera_pose.y
            # roi_z_center = camera_pose.z

            # Region of Interest (ROI) Range
            x_min, x_max = roi_x_range
            y_min, y_max = roi_y_range
            z_min, z_max = roi_z_range  # Optional filtering by height

            # Filter points within the ROI
            raw_pcd = raw_pcd_wd
            raw_pcd[:, 1] = - raw_pcd[:, 1]  # The y-axis data of point cloud is in opposite direction!!!
            roi_points = raw_pcd[
                (raw_pcd[:, 0] >= x_min) & (raw_pcd[:, 0] <= x_max) &
                (raw_pcd[:, 1] >= y_min) & (raw_pcd[:, 1] <= y_max) &
                (raw_pcd[:, 2] >= z_min) & (raw_pcd[:, 2] <= z_max)
                ]

            # Step 3: Define grid parameters for BEV map
            x_bins = int((x_max - x_min) / grid_size)
            y_bins = int((y_max - y_min) / grid_size)

            # Initialize BEV map (height map)
            bev_map = np.zeros((x_bins, y_bins), dtype=np.float32)
            # bev_map = np.ones((x_bins, y_bins), dtype=np.float32)

            # Populate BEV map with max height
            for point in roi_points:
                x, y, z = point
                x_idx = int((x - x_min) / grid_size) - 1
                y_idx = int((y - y_min) / grid_size) - 1
                # print(f"x_idx, y_idx: {(x_idx, y_idx)}")
                bev_map[x_idx, y_idx] = max(bev_map[x_idx, y_idx], z)  # Use max height for the grid cell

            # Generate Occupancy Map
            if as_occupancy:
                z_low, z_high = occupancy_z_range
                occupancy_grid = np.ones([x_bins, y_bins], dtype=np.uint8) * np.nan

                for point in roi_points:
                    x, y, z = point
                    x_idx = int((x - x_min) / grid_size) - 1
                    y_idx = int((y - y_min) / grid_size) - 1
                    occupancy_grid[x_idx, y_idx] = z  # Use max height for the grid cell

                x, y = np.indices(occupancy_grid.shape)
                interp_grid = np.array(occupancy_grid)
                interp_grid[np.isnan(interp_grid)] = griddata((x[~np.isnan(interp_grid)], y[~np.isnan(interp_grid)]),
                                                              # points we know
                                                              interp_grid[~np.isnan(interp_grid)],
                                                              (x[np.isnan(interp_grid)], y[np.isnan(interp_grid)]))
                z_height_feasible_mask = np.logical_and((interp_grid.copy() > z_low), (interp_grid.copy() < z_high))
                occupancy_map = np.ones([x_bins, y_bins], dtype=np.uint8) * z_height_feasible_mask

                occupancy_map[0:140, 265:535] = 1  # Manually fill the free-space for robot (optional) resolution = 0.015

                bev_map = occupancy_map

            # Store BEV Map
            if save_map:
                label_save_folder = '.'
                filename = "occupancy" if as_occupancy else "bev"
                bev_save_path = os.path.join(label_save_folder, f"{filename}.png")
                plt.imsave(bev_save_path, bev_map)
                bev_save_path = os.path.join(label_save_folder, f"{filename}_flip_ud.png")
                plt.imsave(bev_save_path, np.flipud(bev_map))
                bev_save_path = os.path.join(label_save_folder, f"{filename}_flip_ud_vh.png")
                plt.imsave(bev_save_path, np.flip(bev_map, axis=(0, 1)))

            # Visualize BEV Map
            if show_map:
                plt.figure(figsize=(10, 8))
                if reverse_xy:
                    bev_plot = np.fliplr(bev_map)
                    plt.imshow(bev_plot, cmap=cmap, origin='lower', extent=[y_min, y_max, x_min, x_max])
                    plt.xlabel('Y (m)')
                    plt.ylabel('X (m)')
                else:
                    plt.imshow(bev_map.T, cmap=cmap, origin='lower', extent=[x_min, x_max, y_min, y_max])
                    plt.xlabel('X (m)')
                    plt.ylabel('Y (m)')
                map_name = "Occupancy" if as_occupancy else "BEV"
                plt.title(f'{map_name} Map (Height Map)')
                plt.colorbar(label='Height (m)')
                plt.show()

            # Update camera statistics for successful BEV map creation
            if hasattr(self, '_env') and hasattr(self._env, 'update_system_statistics'):
                self._env.update_system_statistics('camera', 'bev_maps_created')
                
                # Record processing time
                processing_time = time.time() - start_time
                self._env.update_system_statistics('camera', 'processing_times', processing_time)

            return bev_map
            
        except Exception as e:
            # Update camera error statistics
            if hasattr(self, '_env') and hasattr(self._env, 'update_system_statistics'):
                self._env.update_system_statistics('camera', 'camera_errors')
            print(f"BEV map generation error: {e}")
            return None

    def get_depth_origin_world_frame(self, min_threshold=-10001):
        """Obtain figure origin pose from depth image in the world frame

        Below are how the u and v look like in a saved depth image (from human eyes)
        (u) ← ------------
              |          |
              |          |
               --------- |
                         ↓  (v)
        """
        self._gym.fetch_results(self._sim, True)
        self._gym.step_graphics(self._sim)
        self._gym.render_all_camera_sensors(self._sim)
        self._gym.start_access_image_tensors(self._sim)

        # Depth buffer
        _depth = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle, gymapi.IMAGE_DEPTH)

        # View Matrix
        view_mat = self._gym.get_camera_view_matrix(self._sim, self._env_handle, self._camera_handle)

        # Check if view matrix is valid and invertible
        if view_mat is None or np.linalg.det(view_mat) == 0:
            print("Warning: Camera view matrix is singular or invalid, using default origin")
            return [0.0, 0.0, 0.0], False

        # Inverse of View Matrix
        try:
            view_mat_inv = np.linalg.inv(np.matrix(view_mat))
        except np.linalg.LinAlgError:
            print("Warning: Could not invert camera view matrix, using default origin")
            return [0.0, 0.0, 0.0], False

        # Camera Projection Matrix
        proj_mat = self._gym.get_camera_proj_matrix(self._sim, self._env_handle, self._camera_handle)

        fu = 2 / proj_mat[0, 0]
        fv = 2 / proj_mat[1, 1]

        # Depth of the image origin (lower-left corner in depth image)
        u = self._img_width - 1
        v = self._img_height - 1

        d = _depth[v, u]
        if d <= min_threshold:
            # raise RuntimeError(f"error with the depth camera for the pixel-level origin")
            return [-np.inf, -np.inf, -np.inf], False

        cam_width = self._img_width
        cam_height = self._img_height
        u0 = cam_width / 2
        v0 = cam_height / 2

        u_term = (u - u0) / cam_width  # image-space coordinate (u)
        v_term = (v - v0) / cam_height  # image-space coordinate (v)
        Pc = [d * fu * u_term, d * fv * v_term, d, 1]  # Pos in camera frame
        Pw = Pc * view_mat_inv  # Pos in world frame

        # Get the pose of origin in world frame
        origin_in_world_frame = [Pw[0, 0], Pw[0, 1], Pw[0, 2]]

        return origin_in_world_frame, True

    def get_pcd_data(self, in_world_frame=True, visualize=False,
                     write_ply=False, filename="pcd.ply"):  # Temporarily removed return type
        """
        Obtain the point cloud data
        :param in_world_frame: In world frame or camera frame
        :param visualize: Flag to visualize the point cloud data
        :param write_ply: Write to ply file or not
        :param filename: filename and format to save the point cloud
        """
        start_time = time.time()
        
        try:
            self._gym.render_all_camera_sensors(self._sim)
            self._gym.start_access_image_tensors(self._sim)

            # Depth buffer
            _depth = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle, gymapi.IMAGE_DEPTH)

            # Segmentation buffer
            _seg = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle, gymapi.IMAGE_SEGMENTATION)

            # View Matrix
            view_mat = self._gym.get_camera_view_matrix(self._sim, self._env_handle, self._camera_handle)

            # Check if view matrix is valid and invertible
            if view_mat is None or np.linalg.det(view_mat) == 0:
                print("Warning: Camera view matrix is singular or invalid in get_pcd_data")
                return None

            # Inverse of View Matrix
            try:
                view_mat_inv = np.linalg.inv(np.matrix(view_mat))
            except np.linalg.LinAlgError:
                print("Warning: Could not invert camera view matrix in get_pcd_data")
                return None

            # Camera Projection Matrix
            proj_mat = self._gym.get_camera_proj_matrix(self._sim, self._env_handle, self._camera_handle)

            imgW = self._img_width
            imgH = self._img_height

            # Get the camera projection matrix and get the necessary scaling
            # coefficients for de-projection
            fu = 2 / proj_mat[0, 0]
            fv = 2 / proj_mat[1, 1]

            MIN_THRESH = -10001
            # Ignore any points which originate from ground plane or empty space
            # _depth[_seg == 0] = MIN_THRESH

            print("Converting Depth images to point clouds. Have patience...")
            points = []
            cam_width = imgW
            cam_height = imgH
            u0 = cam_width / 2
            v0 = cam_height / 2
            for u in range(cam_width):
                for v in range(cam_height):

                    # Ignore abnormal depth data
                    if _depth[v, u] <= MIN_THRESH:
                        continue

                    # Obtain regions with item (0 represents null)
                    # if _seg[v, u] > 0:
                    u_term = (u - u0) / cam_width  # image-space coordinate (u)
                    v_term = (v - v0) / cam_height  # image-space coordinate (v)
                    d = _depth[v, u]  # depth.shape = (width, height)
                    Pc = [d * fu * u_term, d * fv * v_term, d, 1]  # Pos in camera view

                    # Pos in world frame
                    if in_world_frame:
                        Pw = Pc * view_mat_inv

                    # Pos in camera frame
                    else:
                        camera_tf = self._gym.get_camera_transform(self._sim, self._env_handle, self._camera_handle)
                        p_cam = np.array([camera_tf.p.x, camera_tf.p.y, camera_tf.p.z])
                        quat = np.array([camera_tf.r.x, camera_tf.r.y, camera_tf.r.z, camera_tf.r.w])
                        R_cam = Rotation.from_quat(quat).as_matrix()
                        HT_cam = np.eye(4)
                        HT_cam[:3, :3] = R_cam
                        HT_cam[:3, 3] = p_cam
                        Pw = Pc * view_mat_inv * np.linalg.inv(HT_cam)  # Pos in camera frame

                    points.append([Pw[0, 0], Pw[0, 1], Pw[0, 2]])  # [x, y, z]

            # Get RGB image
            _rgb_buffer = self._gym.get_camera_image(self._sim, self._env_handle, self._camera_handle, gymapi.IMAGE_COLOR)
            rgba_image = np.frombuffer(_rgb_buffer, dtype=np.uint8).reshape(self._img_height, self._img_width, 4)
            rgb_image = rgba_image[:, :, :3]

            points = np.asarray(points)
            colors = rgb_image.reshape(-1, *rgb_image.shape[2:])

            # Compose point cloud
            point_cloud = o3d.geometry.PointCloud()
            point_cloud.points = o3d.utility.Vector3dVector(points)
            point_cloud.colors = o3d.utility.Vector3dVector(colors)

            # Whether to save as ply file
            if write_ply:
                # o3d.io.write_point_cloud(filename, point_cloud, write_ascii=True)
                print(f"Point cloud saving temporarily disabled (Open3D not available)")
                print(f"Would save to {filename}")

            # Visualize the point cloud
            if visualize:
                # o3d.visualization.draw_geometries([point_cloud],
                #                                   zoom=0.8,
                #                                   front=[0.0, 0.0, -1.0],
                #                                   lookat=[0.0, 0.0, 0.0],
                #                                   up=[0.0, -1.0, 0.0])
                print("Point cloud visualization temporarily disabled (Open3D not available)")

            self._gym.end_access_image_tensors(self._sim)
            
            # Update camera statistics for successful point cloud generation
            if hasattr(self, '_env') and hasattr(self._env, 'update_system_statistics'):
                self._env.update_system_statistics('camera', 'point_clouds_generated')
                
                # Record processing time
                processing_time = time.time() - start_time
                self._env.update_system_statistics('camera', 'processing_times', processing_time)

            # Open3D is now available
            return point_cloud
            
        except Exception as e:
            # Update camera error statistics
            if hasattr(self, '_env') and hasattr(self._env, 'update_system_statistics'):
                self._env.update_system_statistics('camera', 'camera_errors')
            print(f"Point cloud generation error: {e}")
            return None

    def save_img(self, img_data, filename, folder="./data/perception"):
        os.makedirs(folder, exist_ok=True)
        save_path = os.path.join(folder, filename)
        plt.imsave(save_path, img_data)
        print(f"image successfully saved to path: {save_path}")

    @property
    def camera_handle(self):
        return self._camera_handle

    @property
    def resolution(self) -> List:
        return [self._img_width, self._img_height]
