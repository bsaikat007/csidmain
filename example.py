"""
Example usage of the Professional Orthomosaic Generator.

This demonstrates how to use the pipeline for creating orthomosaics
from drone imagery with proper mathematical rigor.
"""

import numpy as np
from pathlib import Path
from orthomosaic import OrthoPipeline


def create_synthetic_drone_data():
    """
    Create synthetic drone imagery for testing.
    
    In real usage, you would load actual drone images with EXIF GPS data.
    """
    # Simulate 4 images in a 2x2 grid
    # Position: (easting, northing, altitude)
    # Orientation: (yaw, pitch, roll) - nadir looking down
    
    images_data = []
    
    # Define flight grid (100m x 100m area)
    flight_altitude = 50  # meters
    gsd = 0.02  # 2cm/pixel
    
    # Create positions in a grid
    positions = [
        (500000, 5000000, flight_altitude, 0, -90, 0),
        (500050, 5000000, flight_altitude, 0, -90, 0),
        (500000, 5000050, flight_altitude, 0, -90, 0),
        (500050, 5000050, flight_altitude, 0, -90, 0),
    ]
    
    for i, (e, n, alt, yaw, pitch, roll) in enumerate(positions):
        # Convert UTM to approximate lat/lon for GPS metadata
        # Using UTM zone 33N (central Europe) as example
        # Approximate conversion: just use relative for demo
        lat = 45.0 + (n - 5000000) / 111320
        lon = 15.0 + (e - 500000) / (111320 * np.cos(np.radians(45)))
        
        # Create synthetic image
        image = np.random.randint(0, 255, (3000, 4000, 3), dtype=np.uint8)
        
        images_data.append({
            'image': image,
            'gps': (lat, lon, alt),
            'gimbal': (yaw, pitch, roll),
            'path': Path(f'image_{i:03d}.jpg')
        })
    
    return images_data


def example_basic_pipeline():
    """
    Basic pipeline usage example.
    """
    print("=" * 60)
    print("Professional Orthomosaic Generator - Example")
    print("=" * 60)
    
    # Create pipeline with known camera calibration
    # For DJI cameras, you would extract from EXIF or calibration report
    camera_matrix = np.array([
        [2850.0, 0, 2000.0],   # fx, 0, cx
        [0, 2850.0, 1500.0],   # 0, fy, cy
        [0, 0, 1]               # 0, 0, 1
    ])
    
    # Distortion coefficients (k1, k2, p1, p2, k3)
    # For well-calibrated drones, these are often near zero
    dist_coeffs = np.array([0.01, -0.02, 0.001, 0.001, 0])
    
    # Initialize pipeline
    pipeline = OrthoPipeline(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=(4000, 3000),
        gsd_target=0.05  # 5cm per pixel
    )
    
    # Add synthetic test images
    # In real usage, load actual drone images with GPS metadata
    test_data = create_synthetic_drone_data()
    
    for data in test_data:
        pipeline.add_image(
            image_path=data['path'],
            gps=data['gps'],
            gimbal=data['gimbal'],
            image=data['image']
        )
    
    # Run complete pipeline
    output_path = "output_orthomosaic.tif"
    result = pipeline.run(output_path)
    
    print(f"\nOrthomosaic saved to: {result}")
    
    return result


def example_custom_processing():
    """
    Example with custom control over each step.
    """
    print("\n" + "=" * 60)
    print("Custom Processing Example")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = OrthoPipeline(
        image_size=(4000, 3000),
        gsd_target=0.03  # 3cm GSD
    )
    
    # Add images with GPS metadata
    test_data = create_synthetic_drone_data()
    
    for data in test_data:
        pipeline.add_image(
            image_path=data['path'],
            gps=data['gps'],
            gimbal=data['gimbal'],
            image=data['image']
        )
    
    # Step 1: Initialize poses from GPS/IMU
    print("\nStep 1: Initialize from GPS/IMU")
    pipeline.initialize_poses_from_gps()
    
    # Step 2: Run bundle adjustment for refinement
    print("\nStep 2: Bundle Adjustment")
    reconstruction = pipeline.run_bundle_adjustment(
        max_iterations=50,
        fix_first_camera=True
    )
    
    # Step 3: Generate DEM
    print("\nStep 3: DEM Generation")
    dem, bounds = pipeline.generate_dem(use_dense_matcher=True)
    print(f"DEM size: {dem.shape}, Bounds: {bounds}")
    
    # Step 4: Generate orthomosaic with custom blending
    print("\nStep 4: Orthomosaic Generation")
    output_path = "custom_ortho.tif"
    result = pipeline.generate_orthomosaic(
        output_path=output_path,
        dem=dem,
        bounds=bounds,
        blending='weighted'  # or 'feather', 'nearest'
    )
    
    print(f"\nResult: {result}")
    
    return result


def example_camera_calibration():
    """
    Example showing how to use camera calibration results.
    """
    print("\n" + "=" * 60)
    print("Camera Calibration Example")
    print("=" * 60)
    
    from orthomosaic import BrownConradyCamera
    
    # Example camera calibration from checkerboard calibration
    # These would come from your calibration procedure
    camera = BrownConradyCamera(
        width=4000,
        height=3000,
        fx=2850.0,
        fy=2850.0,
        cx=2000.0,
        cy=1500.0,
        k1=0.012,
        k2=-0.035,
        p1=0.001,
        p2=-0.002,
        k3=0.015,
        pixel_size=0.0024  # 2.4 micron pixels
    )
    
    print("Camera Model:")
    print(f"  Resolution: {camera.width}x{camera.height}")
    print(f"  Focal length: {camera.fx:.1f} pixels")
    print(f"  Principal point: ({camera.cx:.1f}, {camera.cy:.1f})")
    print(f"  Radial distortion: k1={camera.k1:.4f}, k2={camera.k2:.4f}, k3={camera.k3:.4f}")
    print(f"  Tangential distortion: p1={camera.p1:.4f}, p2={camera.p2:.4f}")
    
    # Example: undistort points
    distorted_points = np.array([[1500, 1000], [2500, 2000]])
    undistorted = camera.undistort_points(distorted_points)
    print(f"\nUndistortion example:")
    print(f"  Input: {distorted_points}")
    print(f"  Output: {undistorted}")


if __name__ == "__main__":
    # Run examples
    # example_basic_pipeline()
    # example_custom_processing()
    example_camera_calibration()
    
    print("\n" + "=" * 60)
    print("Examples complete!")
    print("=" * 60)
