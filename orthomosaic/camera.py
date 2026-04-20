"""
Camera models for photogrammetric computation.

Implements rigorous camera models including:
- Pinhole camera (perspective projection)
- Brown-Conrady (lens distortion model)
- Interior orientation parameters
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
import cv2


@dataclass
class Camera:
    """Base camera class with intrinsic parameters."""
    
    width: int          # Image width in pixels
    height: int         # Image height in pixels
    fx: float           # Focal length in x (pixels)
    fy: float           # Focal length in y (pixels)
    cx: float           # Principal point x (pixels)
    cy: float           # Principal point y (pixels)
    
    def K(self) -> np.ndarray:
        """Return 3x3 intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)
    
    def K_inv(self) -> np.ndarray:
        """Return inverse of intrinsic matrix."""
        return np.array([
            [1/self.fx, 0, -self.cx/self.fx],
            [0, 1/self.fy, -self.cy/self.fy],
            [0, 0, 1]
        ], dtype=np.float64)


class BrownConradyCamera(Camera):
    """
    Brown-Conrady camera model with lens distortion.
    
    The Brown-Conrady model corrects for:
    - Radial distortion (k1, k2, k3)
    - Tangential distortion (p1, p2)
    - Decentering distortion
    
    Mathematical formulation:
    r^2 = x^2 + y^2 (normalized image coordinates)
    
    Radial distortion:
    Δr = k1*r^2 + k2*r^4 + k3*r^6
    
    Tangential distortion:
    Δx = p1*(r^2 + 2*x^2) + 2*p2*x*y
    Δy = p2*(r^2 + 2*y^2) + 2*p1*x*y
    """
    
    def __init__(self, 
                 width: int, height: int,
                 fx: float, fy: float,
                 cx: float, cy: float,
                 k1: float = 0, k2: float = 0, k3: float = 0,
                 p1: float = 0, p2: float = 0,
                 pixel_size: Optional[float] = None):
        super().__init__(width, height, fx, fy, cx, cy)
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.p1 = p1
        self.p2 = p2
        self.pixel_size = pixel_size  # in mm, for scaling
    
    def undistort_points(self, points: np.ndarray) -> np.ndarray:
        """
        Remove lens distortion from image points.
        
        Args:
            points: Nx2 array of distorted image coordinates
            
        Returns:
            Nx2 array of undistorted normalized coordinates
        """
        # Convert to normalized coordinates
        x = (points[:, 0] - self.cx) / self.fx
        y = (points[:, 1] - self.cy) / self.fy
        
        # Iterative undistortion
        x_u, y_u = x.copy(), y.copy()
        
        for _ in range(10):  # Usually converges in 3-5 iterations
            r2 = x_u**2 + y_u**2
            r4 = r2**2
            r6 = r2**3
            
            # Radial distortion
            radial = 1 + self.k1*r2 + self.k2*r4 + self.k3*r6
            
            # Tangential distortion
            dx = 2*self.p1*x_u*y_u + self.p2*(r2 + 2*x_u**2)
            dy = self.p1*(r2 + 2*y_u**2) + 2*self.p2*x_u*y_u
            
            x_u = (x - dx) / radial
            y_u = (y - dy) / radial
        
        return np.column_stack([x_u, y_u])
    
    def distort_points(self, normalized_points: np.ndarray) -> np.ndarray:
        """
        Apply lens distortion to normalized points.
        
        Args:
            normalized_points: Nx2 array of normalized coordinates
            
        Returns:
            Nx2 array of distorted image coordinates
        """
        x, y = normalized_points[:, 0], normalized_points[:, 1]
        
        r2 = x**2 + y**2
        r4 = r2**2
        r6 = r2**3
        
        # Radial distortion
        radial = 1 + self.k1*r2 + self.k2*r4 + self.k3*r6
        
        # Tangential distortion
        dx = 2*self.p1*x*y + self.p2*(r2 + 2*x**2)
        dy = self.p1*(r2 + 2*y**2) + 2*self.p2*x*y
        
        x_d = x * radial + dx
        y_d = y * radial + dy
        
        # Convert to pixel coordinates
        u = x_d * self.fx + self.cx
        v = y_d * self.fy + self.cy
        
        return np.column_stack([u, v])
    
    def project(self, points_3d: np.ndarray, pose) -> np.ndarray:
        """
        Project 3D world points to image plane.
        
        Args:
            points_3d: Nx3 array of 3D world coordinates
            pose: Camera pose (R, t)
            
        Returns:
            Nx2 array of image coordinates
        """
        # Transform to camera coordinates
        X_cam = (pose.R @ points_3d.T + pose.t.reshape(3, 1)).T
        
        # Perspective projection to normalized plane
        x = X_cam[:, 0] / X_cam[:, 2]
        y = X_cam[:, 1] / X_cam[:, 2]
        
        # Apply distortion and convert to pixel coordinates
        normalized = np.column_stack([x, y])
        return self.distort_points(normalized)
    
    def backproject(self, image_points: np.ndarray, depths: np.ndarray) -> np.ndarray:
        """
        Backproject image points to 3D given depths.
        
        Args:
            image_points: Nx2 array of image coordinates
            depths: N array of depths (Z in camera coordinates)
            
        Returns:
            Nx3 array of 3D camera coordinates
        """
        # Undistort and normalize
        normalized = self.undistort_points(image_points)
        
        # Scale by depth
        X = normalized[:, 0] * depths
        Y = normalized[:, 1] * depths
        Z = depths
        
        return np.column_stack([X, Y, Z])
    
    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """Undistort entire image using OpenCV."""
        K = self.K()
        dist_coeffs = np.array([self.k1, self.k2, self.p1, self.p2, self.k3])
        
        # Compute optimal new camera matrix
        h, w = image.shape[:2]
        K_optimal, roi = cv2.getOptimalNewCameraMatrix(
            K, dist_coeffs, (w, h), 1, (w, h)
        )
        
        # Compute undistortion maps
        map1, map2 = cv2.initUndistortRectifyMap(
            K, dist_coeffs, None, K_optimal, (w, h), cv2.CV_32FC1
        )
        
        # Remap
        undistorted = cv2.remap(image, map1, map2, cv2.INTER_LINEAR)
        
        return undistorted


class PinholeCamera(Camera):
    """Simple pinhole camera without distortion."""
    
    def project(self, points_3d: np.ndarray, pose) -> np.ndarray:
        """Project 3D points using perspective projection."""
        # Transform to camera coordinates
        X_cam = (pose.R @ points_3d.T + pose.t.reshape(3, 1)).T
        
        # Perspective projection
        x = X_cam[:, 0] / X_cam[:, 2]
        y = X_cam[:, 1] / X_cam[:, 2]
        
        # Convert to pixel coordinates
        u = x * self.fx + self.cx
        v = y * self.fy + self.cy
        
        return np.column_stack([u, v])
    
    def backproject_ray(self, image_points: np.ndarray) -> np.ndarray:
        """
        Backproject image points to unit rays in camera space.
        
        Args:
            image_points: Nx2 array of image coordinates
            
        Returns:
            Nx3 array of unit direction vectors
        """
        x = (image_points[:, 0] - self.cx) / self.fx
        y = (image_points[:, 1] - self.cy) / self.fy
        z = np.ones(len(image_points))
        
        rays = np.column_stack([x, y, z])
        # Normalize to unit vectors
        rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        
        return rays
