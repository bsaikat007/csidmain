"""
Complete orthomosaic generation pipeline.

Orchestrates the entire workflow:
1. Load and calibrate images
2. Feature matching and sparse reconstruction
3. Dense matching and DEM generation
4. Orthorectification
5. Georeferencing and GeoTIFF export
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json
import cv2

from .camera import BrownConradyCamera, PinholeCamera
from .pose import Pose, compute_relative_pose, triangulate_points
from .bundle_adjustment import BundleAdjuster, Reconstruction, CameraPose, Point3D, Observation
from .dense_matcher import DenseMatcher, DepthMap
from .orthorectifier import Orthorectifier, OrthoParams
from .georeference import UTMTransformer, GeoTIFFWriter, GeoBounds, compute_optimal_utm_zone


@dataclass
class ImageData:
    """Container for image with metadata."""
    path: Path
    image: np.ndarray
    gps: Tuple[float, float, float]  # lat, lon, alt
    gimbal: Tuple[float, float, float]  # yaw, pitch, roll (degrees)
    timestamp: Optional[float] = None


class OrthoPipeline:
    """
    Complete orthomosaic generation pipeline.
    
    Processes drone imagery with rigorous photogrammetry:
    - Feature extraction and matching
    - Bundle adjustment for precise camera poses
    - Dense reconstruction for terrain model
    - Orthorectification with terrain correction
    - UTM georeferencing and GeoTIFF export
    """
    
    def __init__(self,
                 camera_matrix: Optional[np.ndarray] = None,
                 dist_coeffs: Optional[np.ndarray] = None,
                 image_size: Tuple[int, int] = (4000, 3000),
                 gsd_target: float = 0.05):  # 5cm default
        """
        Initialize pipeline.
        
        Args:
            camera_matrix: 3x3 intrinsic matrix (auto-estimate if None)
            dist_coeffs: Distortion coefficients (k1, k2, p1, p2, k3)
            image_size: (width, height) in pixels
            gsd_target: Target ground sample distance in meters
        """
        self.image_width, self.image_height = image_size
        self.gsd_target = gsd_target
        
        # Initialize camera model
        if camera_matrix is not None:
            fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
            cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
        else:
            # Estimate from typical drone camera
            # Assume ~20mm focal length equivalent, 1" sensor
            sensor_width_mm = 13.2
            focal_length_mm = 20.0
            
            fx = focal_length_mm * self.image_width / sensor_width_mm
            fy = fx  # Square pixels assumed
            cx = self.image_width / 2
            cy = self.image_height / 2
        
        if dist_coeffs is not None:
            self.camera = BrownConradyCamera(
                width=self.image_width,
                height=self.image_height,
                fx=fx, fy=fy,
                cx=cx, cy=cy,
                k1=dist_coeffs[0] if len(dist_coeffs) > 0 else 0,
                k2=dist_coeffs[1] if len(dist_coeffs) > 1 else 0,
                p1=dist_coeffs[2] if len(dist_coeffs) > 2 else 0,
                p2=dist_coeffs[3] if len(dist_coeffs) > 3 else 0,
                k3=dist_coeffs[4] if len(dist_coeffs) > 4 else 0
            )
        else:
            self.camera = PinholeCamera(
                width=self.image_width,
                height=self.image_height,
                fx=fx, fy=fy,
                cx=cx, cy=cy
            )
        
        print(f"Camera initialized: {fx:.1f}x{fy:.1f}px focal length")
        print(f"Principal point: ({cx:.1f}, {cy:.1f})")
        
        self.images: List[ImageData] = []
        self.poses: List[Pose] = []
        self.utm_transformer: Optional[UTMTransformer] = None
    
    def add_image(self, 
                  image_path: Path,
                  gps: Tuple[float, float, float],
                  gimbal: Tuple[float, float, float] = (0, -90, 0),
                  image: Optional[np.ndarray] = None) -> None:
        """
        Add image to pipeline.
        
        Args:
            image_path: Path to image file
            gps: (latitude, longitude, altitude) in degrees and meters
            gimbal: (yaw, pitch, roll) in degrees relative to nadir
            image: Pre-loaded image (optional)
        """
        if image is None:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
        
        img_data = ImageData(
            path=image_path,
            image=image,
            gps=gps,
            gimbal=gimbal
        )
        
        self.images.append(img_data)
    
    def initialize_poses_from_gps(self) -> List[Pose]:
        """
        Initialize camera poses from GPS/IMU data.
        
        Converts GPS coordinates to UTM and builds pose from gimbal angles.
        """
        if len(self.images) == 0:
            raise ValueError("No images added")
        
        # Determine optimal UTM zone
        gps_data = [img.gps for img in self.images]
        zone, northern = compute_optimal_utm_zone(gps_data)
        self.utm_transformer = UTMTransformer(zone=zone, northern_hemisphere=northern)
        
        # Convert all GPS to UTM
        poses = []
        for img in self.images:
            lat, lon, alt = img.gps
            yaw, pitch, roll = img.gimbal
            
            # Convert to UTM
            easting, northing = self.utm_transformer.latlon_to_utm(lat, lon)
            
            # Position: (Easting, Northing, -Altitude)
            # Camera convention: Z down, so negative altitude
            position = np.array([easting, northing, -alt])
            
            # Convert angles to radians
            # gimbal_yaw: 0 = north, increases clockwise
            # gimbal_pitch: typically -90 for nadir
            # gimbal_roll: 0 = level
            yaw_rad = np.radians(yaw)
            pitch_rad = np.radians(pitch)
            roll_rad = np.radians(roll)
            
            # Account for grid convergence
            convergence = self.utm_transformer.compute_grid_convergence(lat, lon)
            yaw_rad += np.radians(convergence)
            
            # Build pose from Euler angles (roll, pitch, yaw)
            pose = Pose.from_euler_angles(
                omega=roll_rad,
                phi=pitch_rad,
                kappa=yaw_rad,
                position=position
            )
            
            poses.append(pose)
        
        self.poses = poses
        print(f"Initialized {len(poses)} poses from GPS/IMU")
        
        return poses
    
    def extract_features(self, 
                        image: np.ndarray,
                        max_features: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract SIFT features from image.
        
        Returns:
            keypoints: Nx2 array of (x, y) coordinates
            descriptors: Nx128 SIFT descriptors
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # SIFT with improved parameters for aerial imagery
        sift = cv2.SIFT_create(
            nfeatures=max_features,
            nOctaveLayers=4,
            contrastThreshold=0.02,  # Lower for aerial imagery
            edgeThreshold=15,
            sigma=1.6
        )
        
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        
        if keypoints is None:
            return np.array([]), np.array([])
        
        # Convert keypoints to array
        keypoints_array = np.array([kp.pt for kp in keypoints])
        
        return keypoints_array, descriptors
    
    def match_features(self,
                      desc1: np.ndarray,
                      desc2: np.ndarray,
                      ratio_threshold: float = 0.75) -> List[Tuple[int, int]]:
        """
        Match features using Lowe's ratio test.
        
        Returns list of (idx1, idx2) matches.
        """
        if len(desc1) == 0 or len(desc2) == 0:
            return []
        
        # FLANN matcher for SIFT
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(desc1, desc2, k=2)
        
        # Apply ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < ratio_threshold * n.distance:
                good_matches.append((m.queryIdx, m.trainIdx))
        
        return good_matches
    
    def run_bundle_adjustment(self, 
                             max_iterations: int = 100,
                             fix_first_camera: bool = True,
                             max_points: int = 5000) -> Reconstruction:
        """
        Run sparse bundle adjustment to refine camera poses.
        
        Matches features between overlapping images, triangulates points,
        and optimizes to minimize reprojection error.
        """
        print("\n=== Sparse Reconstruction ===")
        
        # Extract features from all images
        features = []
        for i, img_data in enumerate(self.images):
            print(f"Extracting features from image {i+1}/{len(self.images)}...")
            kpts, descs = self.extract_features(img_data.image)
            features.append((kpts, descs))
        
        # Match consecutive images (and some non-consecutive)
        matches_list = []
        for i in range(len(self.images) - 1):
            kpts1, desc1 = features[i]
            kpts2, desc2 = features[i + 1]
            
            if len(desc1) > 0 and len(desc2) > 0:
                matches = self.match_features(desc1, desc2)
                
                if len(matches) >= 8:
                    # Get matched point coordinates
                    pts1 = np.array([kpts1[m[0]] for m in matches])
                    pts2 = np.array([kpts2[m[1]] for m in matches])
                    
                    # Compute relative pose
                    pose_rel, mask = compute_relative_pose(
                        pts1, pts2, self.camera.K()
                    )
                    
                    if pose_rel is not None:
                        matches_list.append({
                            'pair': (i, i+1),
                            'matches': matches,
                            'points1': pts1[mask],
                            'points2': pts2[mask],
                            'relative_pose': pose_rel
                        })
                        print(f"  Images {i}-{i+1}: {np.sum(mask)} inliers")
        
        # Build reconstruction
        reconstruction = Reconstruction(
            cameras={},
            points={},
            observations=[]
        )
        
        # Initialize cameras from GPS poses
        for i, (img_data, pose) in enumerate(zip(self.images, self.poses)):
            reconstruction.cameras[i] = CameraPose(
                camera_id=i,
                R=pose.R,
                t=pose.t,
                K=self.camera.K(),
                fixed=(i == 0 and fix_first_camera)
            )
        
        # Triangulate points from matches
        point_id = 0
        for match_info in matches_list:
            i, j = match_info['pair']
            pts1 = match_info['points1']
            pts2 = match_info['points2']
            
            # Triangulate
            points_3d = triangulate_points(
                pts1, pts2,
                self.poses[i], self.poses[j],
                self.camera.K()
            )
            
            # Add to reconstruction
            for k, (pt_3d, pt_1, pt_2) in enumerate(zip(points_3d, pts1, pts2)):
                reconstruction.points[point_id] = Point3D(
                    point_id=point_id,
                    X=pt_3d,
                    fixed=False
                )
                
                reconstruction.observations.append(Observation(
                    camera_id=i,
                    point_id=point_id,
                    image_point=pt_1
                ))
                
                reconstruction.observations.append(Observation(
                    camera_id=j,
                    point_id=point_id,
                    image_point=pt_2
                ))
                
                point_id += 1
        
        print(f"Triangulated {len(reconstruction.points)} points")
        
        # Subsample points if too many (memory management)
        if len(reconstruction.points) > max_points:
            print(f"Subsampling to {max_points} points for bundle adjustment...")
            # Random subsample
            all_point_ids = list(reconstruction.points.keys())
            np.random.shuffle(all_point_ids)
            keep_ids = set(all_point_ids[:max_points])
            
            # Filter points
            reconstruction.points = {
                pid: pt for pid, pt in reconstruction.points.items() 
                if pid in keep_ids
            }
            
            # Filter observations
            reconstruction.observations = [
                obs for obs in reconstruction.observations 
                if obs.point_id in keep_ids
            ]
            
            # Renumber points for compactness
            old_to_new = {old: new for new, old in enumerate(sorted(reconstruction.points.keys()))}
            new_points = {}
            for old_id, pt in reconstruction.points.items():
                pt.point_id = old_to_new[old_id]
                new_points[pt.point_id] = pt
            reconstruction.points = new_points
            
            # Update observation point_ids
            for obs in reconstruction.observations:
                obs.point_id = old_to_new[obs.point_id]
            
            print(f"Using {len(reconstruction.points)} points, {len(reconstruction.observations)} observations")
        
        # Run bundle adjustment
        if len(reconstruction.points) > 0:
            ba = BundleAdjuster(max_iterations=max_iterations)
            reconstruction = ba.optimize(reconstruction)
            
            # Update poses with refined values
            for cam_id, cam_pose in reconstruction.cameras.items():
                self.poses[cam_id] = Pose(R=cam_pose.R, t=cam_pose.t)
        
        return reconstruction
    
    def generate_dem(self,
                    use_dense_matcher: bool = True) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        """
        Generate Digital Elevation Model from reconstructed scene.
        
        Uses either dense matching or sparse interpolation.
        
        Returns:
            dem: Height map
            extent: (xmin, ymin, xmax, ymax)
        """
        print("\n=== DEM Generation ===")
        
        if use_dense_matcher and len(self.images) >= 2:
            # Use dense matcher
            matcher = DenseMatcher(
                window_size=11,
                min_depth=5.0,
                max_depth=200.0
            )
            
            # For now, use plane-sweep on first image with neighbors
            ref_img = self.images[0].image
            neighbor_imgs = [img.image for img in self.images[1:min(5, len(self.images))]]
            neighbor_poses = self.poses[1:min(5, len(self.poses))]
            
            depth_map = matcher.plane_sweep_depth(
                ref_img, neighbor_imgs,
                self.poses[0], neighbor_poses,
                self.camera.K(),
                num_planes=100
            )
            
            # Backproject to 3D
            h, w = depth_map.depth.shape
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            
            X_cam = np.column_stack([
                (u.ravel() - self.camera.K()[0, 2]) * depth_map.depth.ravel() / self.camera.K()[0, 0],
                (v.ravel() - self.camera.K()[1, 2]) * depth_map.depth.ravel() / self.camera.K()[1, 1],
                depth_map.depth.ravel()
            ])
            
            # Transform to world
            X_world = self.poses[0].transform_to_world(X_cam)
            
            # Filter valid depths
            valid = depth_map.mask.ravel()
            points_3d = X_world[valid]
        else:
            # Use sparse points from bundle adjustment
            # This is a placeholder - would use actual triangulated points
            points_3d = np.array([])
        
        # Compute bounds
        if len(points_3d) > 0:
            x_min, x_max = points_3d[:, 0].min(), points_3d[:, 0].max()
            y_min, y_max = points_3d[:, 1].min(), points_3d[:, 1].max()
            
            # Create gridded DEM
            dem_res = self.gsd_target * 2  # DEM at half ortho resolution
            matcher = DenseMatcher()
            dem, x_grid, y_grid, extent = matcher.compute_digital_elevation_model(
                points_3d, resolution=dem_res
            )
            
            return dem, extent
        
        # Return flat DEM if no points
        # Compute bounds from camera footprints
        x_coords = [p.C[0] for p in self.poses]
        y_coords = [p.C[1] for p in self.poses]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # Add padding for footprint
        padding = 100  # meters
        x_min -= padding
        x_max += padding
        y_min -= padding
        y_max += padding
        
        # Create flat DEM at average camera altitude
        dem_size_x = int((x_max - x_min) / self.gsd_target)
        dem_size_y = int((y_max - y_min) / self.gsd_target)
        
        # Average ground altitude (negative of camera z)
        avg_alt = -np.mean([p.C[2] for p in self.poses])
        dem = np.full((dem_size_y, dem_size_x), avg_alt)
        
        extent = (x_min, y_min, x_max, y_max)
        
        return dem, extent
    
    def generate_orthomosaic(self,
                            output_path: str,
                            dem: Optional[np.ndarray] = None,
                            bounds: Optional[Tuple] = None,
                            blending: str = 'weighted') -> str:
        """
        Generate orthomosaic and save as GeoTIFF.
        
        Args:
            output_path: Output GeoTIFF path
            dem: Digital Elevation Model (optional)
            bounds: Output bounds (xmin, ymin, xmax, ymax)
            blending: Blending method ('weighted', 'feather', 'nearest')
            
        Returns:
            Path to output file
        """
        print("\n=== Orthomosaic Generation ===")
        
        # Generate DEM if not provided
        if dem is None or bounds is None:
            dem, dem_bounds = self.generate_dem()
            if bounds is None:
                bounds = dem_bounds
        
        # Set up orthorectifier
        ortho_params = OrthoParams(
            gsd=self.gsd_target,
            output_bounds=bounds,
            target_srs=f"EPSG:{self.utm_transformer.epsg_code}",
            elevation_model=dem,
            dem_resolution=self.gsd_target * 2
        )
        
        orthorectifier = Orthorectifier(ortho_params)
        
        # Extract images
        images = [img.image for img in self.images]
        cameras = [self.camera] * len(images)  # Same camera for all
        
        # Generate orthomosaic
        ortho_image = orthorectifier.create_orthomosaic(
            images, self.poses, cameras, blending=blending
        )
        
        # Prepare bounds
        geo_bounds = GeoBounds(
            left=bounds[0],
            bottom=bounds[1],
            right=bounds[2],
            top=bounds[3],
            crs=f"EPSG:{self.utm_transformer.epsg_code}"
        )
        
        # Write GeoTIFF
        writer = GeoTIFFWriter(crs=geo_bounds.crs)
        writer.write_orthomosaic(
            output_path=output_path,
            image=ortho_image,
            bounds=geo_bounds,
            gsd=self.gsd_target,
            compress='lzw'
        )
        
        # Also create KML for Google Earth
        kml_path = str(Path(output_path).with_suffix('.kml'))
        writer.create_kml_overlay(
            output_path=kml_path,
            geotiff_path=Path(output_path).name,
            bounds=geo_bounds,
            name="Drone Orthomosaic"
        )
        
        # Write metadata
        metadata = {
            'processing_date': str(np.datetime64('now')),
            'num_images': len(self.images),
            'camera_model': {
                'fx': self.camera.fx,
                'fy': self.camera.fy,
                'cx': self.camera.cx,
                'cy': self.camera.cy,
                'type': 'BrownConrady' if hasattr(self.camera, 'k1') else 'Pinhole'
            },
            'coordinate_system': {
                'epsg': self.utm_transformer.epsg_code,
                'zone': self.utm_transformer.zone,
                'hemisphere': 'N' if self.utm_transformer.northern else 'S'
            },
            'gsd_meters': self.gsd_target,
            'output_bounds': {
                'left': bounds[0],
                'bottom': bounds[1],
                'right': bounds[2],
                'top': bounds[3]
            }
        }
        
        metadata_path = str(Path(output_path).with_suffix('.json'))
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n=== Complete ===")
        print(f"Output files:")
        print(f"  GeoTIFF: {output_path}")
        print(f"  KML: {kml_path}")
        print(f"  Metadata: {metadata_path}")
        
        return output_path
    
    def run(self, output_path: str) -> str:
        """
        Run complete pipeline.
        
        Convenience method that runs all steps in sequence.
        """
        # 1. Initialize poses from GPS
        self.initialize_poses_from_gps()
        
        # 2. Run bundle adjustment (if multiple images)
        if len(self.images) > 1:
            self.run_bundle_adjustment()
        
        # 3. Generate orthomosaic
        result_path = self.generate_orthomosaic(output_path)
        
        return result_path
