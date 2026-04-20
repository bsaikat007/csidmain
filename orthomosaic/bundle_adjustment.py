"""
Bundle Adjustment for photogrammetric refinement.

Implements sparse bundle adjustment using Levenberg-Marquardt optimization.
Minimizes reprojection error to refine camera poses and 3D structure.

Mathematical formulation:
Given: observations {x_ij} (image i, point j)
Optimize: camera parameters {P_i} and 3D points {X_j}
Minimize: Σ ||x_ij - π(P_i, X_j)||²
where π is the projection function.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from scipy.sparse import csr_matrix
from scipy.optimize import least_squares
import warnings


@dataclass
class Observation:
    """A single 2D observation of a 3D point in an image."""
    camera_id: int
    point_id: int
    image_point: np.ndarray  # 2D
    

@dataclass
class Reconstruction:
    """Sparse reconstruction state."""
    cameras: Dict[int, 'CameraPose']  # camera_id -> pose
    points: Dict[int, 'Point3D']      # point_id -> 3D point
    observations: List[Observation]


@dataclass
class CameraPose:
    """Camera pose with unique ID."""
    camera_id: int
    R: np.ndarray  # 3x3 rotation
    t: np.ndarray  # 3 translation
    K: np.ndarray  # 3x3 intrinsic (optional, can be fixed)
    fixed: bool = False
    
    def get_params(self) -> np.ndarray:
        """Return 6 DoF parameters [rotation (3), translation (3)]."""
        from scipy.spatial.transform import Rotation
        rvec = Rotation.from_matrix(self.R).as_rotvec()
        return np.concatenate([rvec, self.t])
    
    def set_params(self, params: np.ndarray):
        """Set pose from 6 DoF parameters."""
        from scipy.spatial.transform import Rotation
        self.R = Rotation.from_rotvec(params[:3]).as_matrix()
        self.t = params[3:6]


@dataclass  
class Point3D:
    """3D point with unique ID."""
    point_id: int
    X: np.ndarray  # 3D coordinates
    fixed: bool = False
    
    def get_params(self) -> np.ndarray:
        return self.X.copy()
    
    def set_params(self, params: np.ndarray):
        self.X = params


class BundleAdjuster:
    """
    Sparse Bundle Adjustment using Levenberg-Marquardt.
    
    Optimizes camera poses and 3D points simultaneously to minimize
    reprojection error.
    """
    
    def __init__(self, max_iterations: int = 100, tolerance: float = 1e-6):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.camera_model = None  # Will be set during optimization
    
    def project(self, point_3d: np.ndarray, pose: CameraPose) -> np.ndarray:
        """
        Project 3D point to image plane.
        
        Mathematical projection:
        X_cam = R @ X_world + t
        x = X_cam[0] / X_cam[2]
        y = X_cam[1] / X_cam[2]
        u = fx * x + cx
        v = fy * y + cy
        """
        # Transform to camera coordinates
        X_cam = pose.R @ point_3d + pose.t
        
        if X_cam[2] <= 0:
            # Point behind camera - invalid projection
            return np.array([np.nan, np.nan])
        
        # Perspective division
        x = X_cam[0] / X_cam[2]
        y = X_cam[1] / X_cam[2]
        
        # Apply intrinsics
        K = pose.K
        u = K[0, 0] * x + K[0, 2]
        v = K[1, 1] * y + K[1, 2]
        
        return np.array([u, v])
    
    def compute_residuals(self, params: np.ndarray, 
                         reconstruction: Reconstruction) -> np.ndarray:
        """
        Compute reprojection residuals.
        
        Returns vector of (observed - projected) for all observations.
        """
        # Unpack parameters
        idx = 0
        for cam_id, cam in reconstruction.cameras.items():
            if not cam.fixed:
                cam.set_params(params[idx:idx+6])
                idx += 6
        
        for pt_id, pt in reconstruction.points.items():
            if not pt.fixed:
                pt.set_params(params[idx:idx+3])
                idx += 3
        
        # Compute residuals
        residuals = []
        for obs in reconstruction.observations:
            cam = reconstruction.cameras[obs.camera_id]
            pt = reconstruction.points[obs.point_id]
            
            projected = self.project(pt.X, cam)
            
            if not np.isnan(projected[0]):
                residual = obs.image_point - projected
                residuals.extend(residual)
            else:
                # Point behind camera - large penalty
                residuals.extend([1000.0, 1000.0])
        
        return np.array(residuals, dtype=np.float64)
    
    def optimize(self, reconstruction: Reconstruction,
                 robust_kernel: str = 'huber') -> Reconstruction:
        """
        Run bundle adjustment optimization.
        
        Args:
            reconstruction: Initial reconstruction state
            robust_kernel: 'huber', 'cauchy', or None for least squares
            
        Returns:
            Refined reconstruction
        """
        # Collect initial parameters
        initial_params = []
        param_structure = []
        
        # Camera parameters (6 DoF each)
        for cam_id, cam in reconstruction.cameras.items():
            if not cam.fixed:
                initial_params.extend(cam.get_params())
                param_structure.append(('camera', cam_id))
        
        # Point parameters (3 DoF each)
        for pt_id, pt in reconstruction.points.items():
            if not pt.fixed:
                initial_params.extend(pt.get_params())
                param_structure.append(('point', pt_id))
        
        initial_params = np.array(initial_params, dtype=np.float64)
        
        print(f"Bundle adjustment: {len(reconstruction.cameras)} cameras, "
              f"{len(reconstruction.points)} points, "
              f"{len(reconstruction.observations)} observations")
        print(f"Optimizing {len(initial_params)} parameters")
        
        # Compute initial cost
        initial_residuals = self.compute_residuals(initial_params, reconstruction)
        initial_cost = np.sum(initial_residuals**2)
        print(f"Initial cost: {initial_cost:.4f}")
        
        # Run optimization
        def residual_func(p):
            return self.compute_residuals(p, reconstruction)
        
        # Choose loss function
        loss = 'linear' if robust_kernel is None else robust_kernel
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = least_squares(
                residual_func,
                initial_params,
                method='lm' if loss == 'linear' else 'trf',
                loss=loss,
                f_scale=1.0,
                max_nfev=self.max_iterations * len(initial_params),
                ftol=self.tolerance,
                xtol=self.tolerance,
                gtol=self.tolerance
            )
        
        # Compute final cost
        final_residuals = self.compute_residuals(result.x, reconstruction)
        final_cost = np.sum(final_residuals**2)
        
        print(f"Final cost: {final_cost:.4f}")
        print(f"RMSE: {np.sqrt(final_cost / len(reconstruction.observations)):.4f} pixels")
        print(f"Optimization successful: {result.success}")
        
        return reconstruction
    
    def compute_covariance(self, reconstruction: Reconstruction) -> Dict:
        """
        Compute parameter covariance from optimization.
        
        This gives uncertainty estimates for camera poses and point positions.
        """
        # Collect parameters
        params = []
        for cam_id, cam in reconstruction.cameras.items():
            if not cam.fixed:
                params.extend(cam.get_params())
        for pt_id, pt in reconstruction.points.items():
            if not pt.fixed:
                params.extend(pt.get_params())
        
        params = np.array(params)
        
        # Compute Jacobian numerically
        def residual_func(p):
            return self.compute_residuals(p, reconstruction)
        
        # Use finite differences for Jacobian
        eps = np.sqrt(np.finfo(float).eps)
        n_params = len(params)
        n_residuals = len(residual_func(params))
        
        J = np.zeros((n_residuals, n_params))
        f0 = residual_func(params)
        
        for i in range(n_params):
            params_plus = params.copy()
            params_plus[i] += eps
            J[:, i] = (residual_func(params_plus) - f0) / eps
        
        # Compute covariance: C = (J^T @ J)^-1 * σ²
        try:
            JTJ = J.T @ J
            covariance = np.linalg.inv(JTJ)
            
            # Estimate variance from residuals
            residuals = f0
            dof = len(residuals) - n_params
            if dof > 0:
                sigma_sq = np.sum(residuals**2) / dof
                covariance *= sigma_sq
            
            return {
                'covariance_matrix': covariance,
                'std_deviations': np.sqrt(np.diag(covariance))
            }
        except np.linalg.LinAlgError:
            print("Warning: Could not compute covariance matrix (singular)")
            return {'covariance_matrix': None, 'std_deviations': None}


def calibrate_baseline(images_data: List[Dict], K: np.ndarray) -> Reconstruction:
    """
    Calibrate camera baseline from image sequence with GPS/IMU data.
    
    This is a simplified initialization for drone imagery with
    approximate GPS positions.
    """
    reconstruction = Reconstruction(
        cameras={},
        points={},
        observations=[]
    )
    
    # Initialize cameras from GPS/IMU
    for i, img_data in enumerate(images_data):
        # Extract position from GPS
        lat, lon, alt = img_data.get('gps', (0, 0, 0))
        
        # Convert to local ENU (simplified - should use proper UTM)
        # For now, use relative positions
        if i == 0:
            ref_lat, ref_lon, ref_alt = lat, lon, alt
        
        # Simple ENU approximation (not rigorous geodesy)
        dlat = lat - ref_lat
        dlon = lon - ref_lon
        dalt = alt - ref_alt
        
        # Approximate meters per degree
        meters_per_deg_lat = 111320
        meters_per_deg_lon = 111320 * np.cos(np.radians(ref_lat))
        
        x = dlon * meters_per_deg_lon
        y = dlat * meters_per_deg_lat
        z = -dalt  # Camera convention: Z down
        
        # Get orientation from IMU (yaw, pitch, roll)
        yaw = np.radians(img_data.get('gimbal_yaw', 0))
        pitch = np.radians(img_data.get('gimbal_pitch', -90))  # Nadir typically
        roll = np.radians(img_data.get('gimbal_roll', 0))
        
        # Build rotation from drone body to camera
        # Yaw (kappa), Pitch (phi), Roll (omega)
        from .pose import Pose
        pose = Pose.from_euler_angles(roll, pitch, yaw, np.array([x, y, z]))
        
        reconstruction.cameras[i] = CameraPose(
            camera_id=i,
            R=pose.R,
            t=pose.t,
            K=K.copy(),
            fixed=(i == 0)  # Fix first camera as reference
        )
    
    return reconstruction
