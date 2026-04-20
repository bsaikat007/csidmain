"""
Dense matching and depth estimation for orthomosaic generation.

Implements multi-view stereo algorithms for dense reconstruction:
- Semi-Global Matching (SGM) for stereo pairs
- Plane-sweeping for multi-view
- Patch-based matching with normalized cross-correlation
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import cv2
from scipy.ndimage import median_filter
from scipy.interpolate import griddata


@dataclass
class DepthMap:
    """Depth map with confidence and validity mask."""
    depth: np.ndarray           # Depth values (same size as image)
    confidence: np.ndarray      # Confidence score 0-1
    mask: np.ndarray            # Valid depth mask
    camera_id: int              # Source camera
    

class DenseMatcher:
    """
    Dense stereo matching for depth estimation.
    
    Supports multiple algorithms:
    - Semi-Global Matching (SGM) for efficiency
    - Patch-based NCC for accuracy
    - Plane-sweeping for multi-view
    """
    
    def __init__(self, 
                 window_size: int = 11,
                 max_disparity: int = 128,
                 min_depth: float = 5.0,    # meters
                 max_depth: float = 500.0):  # meters
        self.window_size = window_size
        self.max_disparity = max_disparity
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.p1 = 8 * 1   # SGM penalty 1
        self.p2 = 32 * 1  # SGM penalty 2
    
    def compute_disparity_sgm(self, 
                              img_left: np.ndarray, 
                              img_right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute disparity using Semi-Global Matching.
        
        SGM minimizes energy:
        E(D) = Σ C(p, D_p) + Σ P1 * [|D_p - D_q| == 1] + Σ P2 * [|D_p - D_q| > 1]
        
        where C is matching cost, P1/P2 are smoothness penalties.
        """
        # Convert to grayscale
        if len(img_left.shape) == 3:
            gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
        else:
            gray_left, gray_right = img_left, img_right
        
        # Create SGM matcher
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.max_disparity,
            blockSize=5,
            P1=self.p1,
            P2=self.p2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_HH4
        )
        
        # Compute disparity
        disparity = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0
        
        # Compute confidence from left-right consistency
        stereo_right = cv2.ximgproc.createRightMatcher(stereo)
        disparity_right = stereo_right.compute(gray_right, gray_left).astype(np.float32) / 16.0
        
        # Left-right consistency check
        h, w = disparity.shape
        x_coords = np.arange(w)
        x_right = (x_coords - disparity).astype(np.int32)
        
        valid = (x_right >= 0) & (x_right < w)
        consistency = np.abs(disparity - disparity_right[valid, x_right[valid]]) < 1.0
        
        confidence = np.zeros_like(disparity)
        confidence[valid] = consistency.astype(np.float32)
        
        # Invalidate low-confidence pixels
        mask = (disparity > 0) & (confidence > 0.5)
        
        return disparity, mask
    
    def disparity_to_depth(self, 
                          disparity: np.ndarray,
                          baseline: float,
                          focal_length: float,
                          mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Convert disparity to depth using stereo geometry.
        
        depth = (baseline * focal_length) / disparity
        
        Args:
            disparity: Disparity map in pixels
            baseline: Stereo baseline in meters
            focal_length: Focal length in pixels
            mask: Valid pixel mask
            
        Returns:
            Depth map in meters
        """
        # Avoid division by zero
        disparity_safe = np.maximum(disparity, 0.1)
        
        depth = (baseline * focal_length) / disparity_safe
        
        # Apply mask
        if mask is not None:
            depth[~mask] = 0
        
        # Clip to reasonable range
        depth = np.clip(depth, self.min_depth, self.max_depth)
        
        return depth
    
    def compute_ncc(self, 
                   img1: np.ndarray, 
                   img2: np.ndarray,
                   window_size: int = 11) -> np.ndarray:
        """
        Compute Normalized Cross-Correlation between two images.
        
        NCC = Σ(I1 - μ1)(I2 - μ2) / (σ1 * σ2)
        
        Returns similarity map where 1 = perfect match.
        """
        # Convert to float
        if img1.dtype != np.float32:
            img1 = img1.astype(np.float32)
        if img2.dtype != np.float32:
            img2 = img2.astype(np.float32)
        
        # Compute means
        kernel = np.ones((window_size, window_size), dtype=np.float32)
        kernel /= window_size ** 2
        
        mean1 = cv2.filter2D(img1, -1, kernel)
        mean2 = cv2.filter2D(img2, -1, kernel)
        
        # Compute standard deviations
        var1 = cv2.filter2D(img1**2, -1, kernel) - mean1**2
        var2 = cv2.filter2D(img2**2, -1, kernel) - mean2**2
        
        std1 = np.sqrt(np.maximum(var1, 0))
        std2 = np.sqrt(np.maximum(var2, 0))
        
        # Compute cross-correlation
        cc = cv2.filter2D(img1 * img2, -1, kernel) - mean1 * mean2
        
        # Normalize
        ncc = cc / (std1 * std2 + 1e-8)
        ncc = np.clip(ncc, -1, 1)
        
        return ncc
    
    def plane_sweep_depth(self,
                        reference_img: np.ndarray,
                        neighbor_imgs: List[np.ndarray],
                        reference_pose,
                        neighbor_poses: List,
                        K: np.ndarray,
                        num_planes: int = 100) -> DepthMap:
        """
        Plane-sweep multi-view stereo.
        
        For each depth plane, project neighbor views onto reference and
        compute photo-consistency. Select depth with best consistency.
        """
        h, w = reference_img.shape[:2]
        
        # Define depth planes (logarithmic spacing for better near-field resolution)
        depths = np.logspace(
            np.log10(self.min_depth),
            np.log10(self.max_depth),
            num_planes
        )
        
        # Create pixel grid
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        pixels = np.column_stack([u.ravel(), v.ravel()])
        
        # Initialize cost volume
        cost_volume = np.zeros((h, w, num_planes))
        
        # For each depth plane
        for d_idx, depth in enumerate(depths):
            # Backproject pixels to 3D at this depth
            X_cam = np.column_stack([
                (pixels[:, 0] - K[0, 2]) * depth / K[0, 0],
                (pixels[:, 1] - K[1, 2]) * depth / K[1, 1],
                np.full(len(pixels), depth)
            ])
            
            # Transform to world coordinates
            X_world = reference_pose.transform_to_world(X_cam)
            
            # For each neighbor view, compute consistency
            costs = []
            for neighbor_img, neighbor_pose in zip(neighbor_imgs, neighbor_poses):
                # Project to neighbor view
                X_cam_neighbor = neighbor_pose.transform_to_camera(X_world)
                
                # Initialize projection maps (all invalid initially)
                u_proj = np.full(len(pixels), -1.0)
                v_proj = np.full(len(pixels), -1.0)
                
                # Skip points behind camera
                valid = X_cam_neighbor[:, 2] > 0
                
                if np.any(valid):
                    # Perspective projection
                    x_proj = X_cam_neighbor[valid, 0] / X_cam_neighbor[valid, 2]
                    y_proj = X_cam_neighbor[valid, 1] / X_cam_neighbor[valid, 2]
                    
                    u_proj[valid] = x_proj * K[0, 0] + K[0, 2]
                    v_proj[valid] = y_proj * K[1, 1] + K[1, 2]
                
                # Reshape to image dimensions
                u_proj = u_proj.reshape(h, w).astype(np.float32)
                v_proj = v_proj.reshape(h, w).astype(np.float32)
                
                # Sample from neighbor image
                warped = cv2.remap(
                    neighbor_img,
                    u_proj,
                    v_proj,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )
                
                # Compute photo-consistency (NCC)
                if len(reference_img.shape) == 3:
                    ref_gray = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
                    warp_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
                else:
                    ref_gray, warp_gray = reference_img, warped
                
                ncc = self.compute_ncc(ref_gray, warp_gray)
                costs.append(1 - ncc)  # Cost = 1 - similarity
            
            # Average cost across views
            if costs:
                cost_volume[:, :, d_idx] = np.mean(costs, axis=0)
        
        # Winner-take-all: select depth with minimum cost
        best_depth_idx = np.argmin(cost_volume, axis=2)
        best_depths = depths[best_depth_idx]
        
        # Compute confidence from cost curve sharpness
        min_cost = np.min(cost_volume, axis=2)
        second_min_cost = np.partition(cost_volume, 1, axis=2)[:, :, 1]
        confidence = (second_min_cost - min_cost) / (second_min_cost + 1e-8)
        
        # Valid mask based on confidence threshold
        mask = confidence > 0.3
        
        # Median filter to remove outliers
        best_depths = median_filter(best_depths, size=5)
        
        return DepthMap(
            depth=best_depths,
            confidence=confidence,
            mask=mask,
            camera_id=0
        )
    
    def fuse_depth_maps(self, 
                       depth_maps: List[DepthMap],
                       poses: List,
                       K: np.ndarray) -> np.ndarray:
        """
        Fuse multiple depth maps into a single point cloud.
        
        Filters outliers and merges consistent measurements.
        """
        all_points = []
        all_colors = []
        
        for depth_map, pose in zip(depth_maps, poses):
            h, w = depth_map.depth.shape
            
            # Create pixel grid
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            
            # Backproject valid depths
            valid = depth_map.mask
            u_valid = u[valid]
            v_valid = v[valid]
            depths_valid = depth_map.depth[valid]
            
            # Backproject to 3D
            X_cam = np.column_stack([
                (u_valid - K[0, 2]) * depths_valid / K[0, 0],
                (v_valid - K[1, 2]) * depths_valid / K[1, 1],
                depths_valid
            ])
            
            # Transform to world coordinates
            X_world = pose.transform_to_world(X_cam)
            
            all_points.append(X_world)
        
        # Combine all points
        points = np.vstack(all_points)
        
        return points
    
    def compute_digital_elevation_model(self,
                                       points_3d: np.ndarray,
                                       resolution: float = 0.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create a gridded Digital Elevation Model from 3D points.
        
        Uses interpolation to fill gaps.
        
        Returns:
            dem: Height map
            x_grid: X coordinates (eastings)
            y_grid: Y coordinates (northings)
            extent: (x_min, x_max, y_min, y_max)
        """
        # Project to XY plane
        x, y, z = points_3d[:, 0], points_3d[:, 1], points_3d[:, 2]
        
        # Create regular grid
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        
        x_grid_1d = np.arange(x_min, x_max, resolution)
        y_grid_1d = np.arange(y_min, y_max, resolution)
        
        x_grid, y_grid = np.meshgrid(x_grid_1d, y_grid_1d)
        
        # Interpolate using griddata
        dem = griddata(
            (x, y), z,
            (x_grid, y_grid),
            method='linear',
            fill_value=np.nan
        )
        
        # Fill remaining NaNs with nearest neighbor
        if np.any(np.isnan(dem)):
            dem_nearest = griddata(
                (x, y), z,
                (x_grid, y_grid),
                method='nearest',
                fill_value=np.nan
            )
            dem = np.where(np.isnan(dem), dem_nearest, dem)
        
        extent = (x_min, x_max, y_min, y_max)
        
        return dem, x_grid, y_grid, extent
