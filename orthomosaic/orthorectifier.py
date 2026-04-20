"""
Orthorectification: Transform perspective images to orthographic projection.

Mathematical foundation:
- Removes perspective distortion using known camera pose and terrain model
- Projects image onto a reference plane (typically horizontal at mean ground elevation)
- Each pixel in output corresponds to specific ground position

Key equations:
- Collinearity: (x - cx) / fx = (X - Xc) / (Z - Zc)  (and y similarly)
- Where (Xc, Yc, Zc) is camera position, (X, Y, Z) is ground point
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
import cv2
from scipy.interpolate import RectBivariateSpline

from .hardware import HardwareManager, TiledProcessor, get_hardware_manager


@dataclass
class OrthoParams:
    """Parameters for orthorectification."""
    gsd: float              # Ground Sample Distance (m/pixel)
    output_bounds: Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    target_srs: str = "EPSG:32633"  # UTM zone
    elevation_model: Optional[np.ndarray] = None  # DEM
    dem_resolution: float = 1.0
    

class Orthorectifier:
    """
    Orthorectifies perspective drone images.
    
    Uses rigorous collinearity equations with terrain correction.
    Supports GPU acceleration and memory-efficient tiled processing.
    """
    
    def __init__(self, ortho_params: OrthoParams, use_gpu: bool = True):
        self.params = ortho_params
        self.x_min, self.y_min, self.x_max, self.y_max = ortho_params.output_bounds
        self.gsd = ortho_params.gsd
        
        # Compute output dimensions
        self.width = int((self.x_max - self.x_min) / self.gsd)
        self.height = int((self.y_max - self.y_min) / self.gsd)
        
        # Hardware setup
        self.hardware = get_hardware_manager(prefer_gpu=use_gpu)
        
        print(f"Orthorectifier: {self.width}x{self.height} pixels @ {self.gsd}m GSD")
        print(f"Extent: [{self.x_min}, {self.y_min}] to [{self.x_max}, {self.y_max}]")
        print(f"Hardware: {self.hardware.device}")
        
        # Hardware config for memory limits
        if not hasattr(self.hardware, 'config'):
            from .memory_efficient import ProcessingConfig
            self.hardware.config = ProcessingConfig()
    
    def compute_ground_elevation(self, 
                                 x_ground: np.ndarray, 
                                 y_ground: np.ndarray) -> np.ndarray:
        """
        Get ground elevation at specified ground positions.
        
        Uses DEM if available, otherwise assumes flat terrain.
        """
        if self.params.elevation_model is None:
            return np.zeros_like(x_ground)
        
        dem = self.params.elevation_model
        dem_res = self.params.dem_resolution
        
        # DEM grid coordinates
        x_dem = np.arange(dem.shape[1]) * dem_res + self.x_min
        y_dem = np.arange(dem.shape[0]) * dem_res + self.y_min
        
        # Interpolate
        interpolator = RectBivariateSpline(y_dem, x_dem, dem, kx=1, ky=1)
        z = interpolator.ev(y_ground, x_ground)
        
        return z
    
    def project_ground_to_image(self,
                               x_ground: np.ndarray,
                               y_ground: np.ndarray,
                               z_ground: np.ndarray,
                               pose,
                               camera) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project 3D ground points to image plane.
        
        Uses collinearity equations:
        [u]   [fx  0  cx]   [R11 R12 R13 | tx]   [X]
        [v] = [0   fy cy] * [R21 R22 R23 | ty] * [Y]
        [1]   [0   0  1 ]   [R31 R32 R33 | tz]   [Z]
                                                      [1]
        
        Returns:
            u, v: Image coordinates (may be outside image bounds)
        """
        # Stack to 3D points
        X_world = np.column_stack([x_ground, y_ground, z_ground])
        
        # Transform to camera coordinates
        X_cam = pose.transform_to_camera(X_world)
        
        # Perspective projection (avoid divide by zero)
        z_safe = np.where(X_cam[:, 2] == 0, 1e-10, X_cam[:, 2])
        x = X_cam[:, 0] / z_safe
        y = X_cam[:, 1] / z_safe
        
        # Apply camera intrinsics (with distortion if Brown-Conrady)
        if hasattr(camera, 'distort_points'):
            # Apply distortion model
            normalized = np.column_stack([x, y])
            uv = camera.distort_points(normalized)
            u, v = uv[:, 0], uv[:, 1]
        else:
            # Simple pinhole
            K = camera.K()
            u = K[0, 0] * x + K[0, 2]
            v = K[1, 1] * y + K[1, 2]
        
        return u, v
    
    def orthorectify_image(self,
                          image: np.ndarray,
                          pose,
                          camera,
                          blend_method: str = 'linear',
                          tile_size: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Orthorectify a single image.
        
        Supports GPU acceleration and tiled processing for large images.
        
        Args:
            image: Input image (H x W x C)
            pose: Camera pose
            camera: Camera model
            blend_method: 'linear', 'cubic', or 'nearest'
            tile_size: Process in tiles if specified (for memory efficiency)
            
        Returns:
            ortho_image: Orthorectified image
            alpha_mask: Valid pixel mask
        """
        h, w = image.shape[:2]
        
        # Check if we need tiling
        output_pixels = self.width * self.height
        max_direct_pixels = 50_000_000  # 50M pixels (~200MB for float32 RGB)
        
        if tile_size is None and output_pixels > max_direct_pixels:
            tile_size = self.hardware.get_optimal_tile_size((self.height, self.width))
            print(f"Auto-tiling with size {tile_size}x{tile_size}")
        
        if tile_size and (self.width > tile_size or self.height > tile_size):
            return self._orthorectify_tiled(image, pose, camera, blend_method, tile_size)
        
        return self._orthorectify_direct(image, pose, camera, blend_method)
    
    def _orthorectify_direct(self, image, pose, camera, blend_method):
        """Direct orthorectification (for small images)."""
        h, w = image.shape[:2]
        
        # Create output coordinate grid
        x_output = np.arange(self.width) * self.gsd + self.x_min
        y_output = np.arange(self.height) * self.gsd + self.y_min
        
        xx, yy = np.meshgrid(x_output, y_output)
        
        # Get ground elevation at each output pixel
        zz = self.compute_ground_elevation(xx.ravel(), yy.ravel())
        
        # Project output grid to image
        u, v = self.project_ground_to_image(xx.ravel(), yy.ravel(), zz, pose, camera)
        
        # Reshape
        u = u.reshape(self.height, self.width)
        v = v.reshape(self.height, self.width)
        
        # Check validity (within image bounds and in front of camera)
        valid = ((u >= 0) & (u < w-1) & 
                (v >= 0) & (v < h-1))
        
        # Also check that ground points are in front of camera
        X_world = np.column_stack([
            xx.ravel(), yy.ravel(), zz
        ])
        X_cam = pose.transform_to_camera(X_world)
        in_front = (X_cam[:, 2] > 0).reshape(self.height, self.width)
        
        valid = valid & in_front
        
        # Interpolate image values
        if len(image.shape) == 3:
            ortho_image = np.zeros((self.height, self.width, image.shape[2]), dtype=image.dtype)
        else:
            ortho_image = np.zeros((self.height, self.width), dtype=image.dtype)
        
        # Map interpolation method
        interp_map = {
            'nearest': cv2.INTER_NEAREST,
            'linear': cv2.INTER_LINEAR,
            'cubic': cv2.INTER_CUBIC
        }
        interp = interp_map.get(blend_method, cv2.INTER_LINEAR)
        
        # Remap
        ortho_image = cv2.remap(
            image,
            u.astype(np.float32),
            v.astype(np.float32),
            interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        
        # Create alpha mask
        alpha_mask = valid.astype(np.float32)
        
        # Feather edges
        if np.any(valid):
            valid_uint8 = (valid * 255).astype(np.uint8)
            dist = cv2.distanceTransform(valid_uint8, cv2.DIST_L2, 5)
            feather_pixels = 10
            alpha_mask = np.clip(dist / feather_pixels, 0, 1)
        
        return ortho_image, alpha_mask
    
    def _orthorectify_tiled(self, image, pose, camera, blend_method, tile_size):
        """Tiled orthorectification (for large images)."""
        h, w = image.shape[:2]
        num_channels = image.shape[2] if len(image.shape) == 3 else 1
        
        # Initialize output
        if num_channels == 3:
            ortho_image = np.zeros((self.height, self.width, 3), dtype=np.float32)
        else:
            ortho_image = np.zeros((self.height, self.width), dtype=np.float32)
        alpha_mask = np.zeros((self.height, self.width), dtype=np.float32)
        
        # Calculate tile bounds
        overlap = 32
        tiles_x = (self.width + tile_size - 1) // tile_size
        tiles_y = (self.height + tile_size - 1) // tile_size
        total_tiles = tiles_x * tiles_y
        
        print(f"Processing {total_tiles} tiles ({tiles_x}x{tiles_y})...")
        
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                # Compute tile bounds
                x_start = tx * tile_size
                y_start = ty * tile_size
                x_end = min(x_start + tile_size, self.width)
                y_end = min(y_start + tile_size, self.height)
                
                tile_w = x_end - x_start
                tile_h = y_end - y_start
                
                # Create tile coordinate grid
                x_coords = np.arange(x_start, x_end) * self.gsd + self.x_min
                y_coords = np.arange(y_start, y_end) * self.gsd + self.y_min
                xx, yy = np.meshgrid(x_coords, y_coords)
                
                # Get elevation
                zz = self.compute_ground_elevation(xx.ravel(), yy.ravel())
                
                # Project to image
                u, v = self.project_ground_to_image(xx.ravel(), yy.ravel(), zz, pose, camera)
                u = u.reshape(tile_h, tile_w)
                v = v.reshape(tile_h, tile_w)
                
                # Check validity
                valid = ((u >= 0) & (u < w-1) & (v >= 0) & (v < h-1))
                
                # Check depth
                X_world = np.column_stack([xx.ravel(), yy.ravel(), zz])
                X_cam = pose.transform_to_camera(X_world)
                in_front = (X_cam[:, 2] > 0).reshape(tile_h, tile_w)
                valid = valid & in_front
                
                # Remap tile
                interp_map = {'nearest': cv2.INTER_NEAREST, 'linear': cv2.INTER_LINEAR}
                interp = interp_map.get(blend_method, cv2.INTER_LINEAR)
                
                tile_img = cv2.remap(
                    image,
                    u.astype(np.float32),
                    v.astype(np.float32),
                    interp,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )
                
                # Accumulate with weight
                weight = valid.astype(np.float32)
                if np.any(valid):
                    valid_uint8 = (valid * 255).astype(np.uint8)
                    dist = cv2.distanceTransform(valid_uint8, cv2.DIST_L2, 5)
                    weight = np.clip(dist / 10, 0, 1)
                
                if num_channels == 3:
                    ortho_image[y_start:y_end, x_start:x_end] += tile_img.astype(np.float32) * weight[:, :, np.newaxis]
                else:
                    ortho_image[y_start:y_end, x_start:x_end] += tile_img.astype(np.float32) * weight
                alpha_mask[y_start:y_end, x_start:x_end] += weight
                
                if (ty * tiles_x + tx + 1) % 10 == 0:
                    print(f"  {ty * tiles_x + tx + 1}/{total_tiles} tiles...")
        
        # Normalize
        alpha_mask = np.maximum(alpha_mask, 1e-8)
        if num_channels == 3:
            for c in range(3):
                ortho_image[:, :, c] /= alpha_mask
        else:
            ortho_image /= alpha_mask
        
        ortho_image = np.clip(ortho_image, 0, 255).astype(np.uint8)
        
        print(f"Completed {total_tiles} tiles")
        
        return ortho_image, np.clip(alpha_mask, 0, 1)
    
    def create_orthomosaic(self,
                          images: List[np.ndarray],
                          poses: List,
                          cameras: List,
                          blending: str = 'weighted',
                          streaming: bool = False) -> np.ndarray:
        """
        Create orthomosaic from multiple images.
        
        Blending methods:
        - 'weighted': Distance-weighted average (reduces seams)
        - 'nearest': Closest image (fastest)
        - 'feather': Gradient domain blending
        
        Args:
            images: List of input images
            poses: List of camera poses
            cameras: List of camera models
            blending: Blending method
            streaming: Use disk-based accumulation for large outputs
            
        Returns:
            Orthomosaic image
        """
        if len(images) == 0:
            raise ValueError("No images provided")
        
        # Check memory requirements
        output_pixels = self.width * self.height
        estimated_memory_gb = (output_pixels * 3 * 8) / 1e9  # float64
        
        if streaming or estimated_memory_gb > self.hardware.config.max_memory_gb * 0.5:
            return self._create_orthomosaic_streaming(images, poses, cameras, blending)
        
        # Determine output type
        if len(images[0].shape) == 3:
            num_channels = images[0].shape[2]
            output_shape = (self.height, self.width, num_channels)
            dtype = images[0].dtype
        else:
            output_shape = (self.height, self.width)
            dtype = images[0].dtype
        
        # Use float32 for memory efficiency (not float64)
        accumulator = np.zeros(output_shape, dtype=np.float32)
        weight_sum = np.zeros((self.height, self.width), dtype=np.float32)
        
        # Distance from image center (for weighting)
        max_dist = np.sqrt((self.width/2)**2 + (self.height/2)**2)
        
        for img, pose, cam in zip(images, poses, cameras):
            print(f"Processing image...")
            
            # Orthorectify
            ortho_img, alpha_mask = self.orthorectify_image(img, pose, cam)
            
            # Compute weights based on distance from image center
            if blending == 'weighted':
                # Get image center in world coordinates
                h, w = img.shape[:2]
                
                # Center ray direction
                center_ray = cam.backproject_ray(np.array([[w/2, h/2]]))[0]
                
                # Find ground intersection
                # Ray: C + t * d, where d is direction, C is camera center
                C = pose.C
                
                # Assume approximate ground plane at z=0 (or use DEM)
                # t = -Cz / dz
                if center_ray[2] != 0:
                    t = -C[2] / center_ray[2]
                    center_ground = C + t * center_ray
                else:
                    center_ground = C
                
                # Compute distance from each pixel to image center projection
                y_coords = np.arange(self.height) * self.gsd + self.y_min
                x_coords = np.arange(self.width) * self.gsd + self.x_min
                
                yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')
                
                dist_to_center = np.sqrt(
                    (xx - center_ground[0])**2 + 
                    (yy - center_ground[1])**2
                )
                
                # Gaussian weighting
                sigma = max_dist / 3
                weights = np.exp(-dist_to_center**2 / (2 * sigma**2))
                weights = weights * alpha_mask
                
            elif blending == 'feather':
                weights = alpha_mask
            else:  # nearest
                weights = alpha_mask
            
            # Accumulate
            if len(output_shape) == 3:
                for c in range(num_channels):
                    accumulator[:, :, c] += ortho_img[:, :, c].astype(np.float64) * weights
            else:
                accumulator += ortho_img.astype(np.float64) * weights
            
            weight_sum += weights
        
        # Normalize
        weight_sum = np.maximum(weight_sum, 1e-8)  # Avoid division by zero
        
        if len(output_shape) == 3:
            for c in range(num_channels):
                accumulator[:, :, c] /= weight_sum
        else:
            accumulator /= weight_sum
        
        # Clip and convert
        if dtype == np.uint8:
            output = np.clip(accumulator, 0, 255).astype(np.uint8)
        else:
            output = accumulator.astype(dtype)
        
        return output
    
    def compute_footprint(self,
                         pose,
                         camera,
                         ground_elevation: float = 0.0) -> np.ndarray:
        """
        Compute image footprint on ground plane.
        
        Returns polygon of image corners projected to ground.
        """
        h, w = camera.height, camera.width
        
        # Image corners
        corners = np.array([
            [0, 0],
            [w-1, 0],
            [w-1, h-1],
            [0, h-1]
        ], dtype=np.float64)
        
        # Backproject rays
        if hasattr(camera, 'backproject_ray'):
            rays = camera.backproject_ray(corners)
        else:
            # Pinhole
            K_inv = camera.K_inv()
            homog = np.column_stack([corners, np.ones(4)])
            rays = (K_inv @ homog.T).T
            rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        
        # Intersect with ground plane
        C = pose.C  # Camera center
        
        footprints = []
        for ray in rays:
            # Ray: P = C + t * ray
            # Ground plane: Z = ground_elevation
            # t = (ground_elevation - Cz) / ray_z
            if abs(ray[2]) > 1e-6:
                t = (ground_elevation - C[2]) / ray[2]
                if t > 0:  # Forward intersection
                    P = C + t * ray
                    footprints.append(P)
        
        return np.array(footprints) if footprints else np.array([])
