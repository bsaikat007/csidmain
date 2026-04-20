"""
Quick test of orthomosaic generation with flat terrain (no dense matching).
"""

import numpy as np
import cv2
from pathlib import Path
from orthomosaic import OrthoPipeline, UTMTransformer


def create_test_pattern(width=800, height=600, seed=0):
    """Create a simple test pattern image."""
    np.random.seed(seed)
    
    # Create checkerboard pattern
    x = np.linspace(0, 1, width)
    y = np.linspace(0, 1, height)
    xx, yy = np.meshgrid(x, y)
    
    checker = ((xx * 8).astype(int) % 2) ^ ((yy * 8).astype(int) % 2)
    pattern = (checker * 255).astype(np.uint8)
    
    # Add color channels
    rgb = np.stack([pattern, pattern, pattern], axis=2)
    
    # Add some noise
    noise = np.random.randint(-20, 20, rgb.shape, dtype=np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return rgb


def main():
    print("=" * 60)
    print("Quick Orthomosaic Test")
    print("=" * 60)
    
    # Create test images (smaller size for faster processing)
    test_dir = Path("quick_test_data")
    test_dir.mkdir(exist_ok=True)
    
    # Simulate drone flight over 50m x 50m area
    base_lat, base_lon = 45.0, 15.0
    altitude = 30.0  # meters
    spacing = 0.0003  # degrees ≈ 30m
    
    # Create 2 images with overlap
    positions = [
        (base_lat, base_lon),
        (base_lat, base_lon + spacing * 0.7),  # 70% overlap
    ]
    
    images = []
    for i, (lat, lon) in enumerate(positions):
        img = create_test_pattern(width=800, height=600, seed=i)
        img_path = test_dir / f"quick_test_{i}.jpg"
        cv2.imwrite(str(img_path), img)
        images.append({
            'path': img_path,
            'image': img,
            'gps': (lat, lon, altitude),
            'gimbal': (0, -90, 0)  # Nadir
        })
        print(f"Created: {img_path.name} at ({lat:.6f}, {lon:.6f})")
    
    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = OrthoPipeline(
        image_size=(800, 600),
        gsd_target=0.10  # 10cm per pixel
    )
    
    # Add images
    for img_data in images:
        pipeline.add_image(
            image_path=img_data['path'],
            gps=img_data['gps'],
            gimbal=img_data['gimbal'],
            image=img_data['image']
        )
    
    # Step 1: Initialize poses
    print("\nStep 1: Initialize from GPS...")
    pipeline.initialize_poses_from_gps()
    print(f"  UTM Zone: {pipeline.utm_transformer.zone}")
    
    # Step 2: Run bundle adjustment (simplified - skip for quick test)
    # For quick test, we'll use GPS poses directly
    
    # Step 3: Compute bounds from camera positions
    print("\nStep 2: Computing output bounds...")
    positions_utm = []
    for pose in pipeline.poses:
        x, y, z = pose.C
        positions_utm.append((x, y))
        print(f"  Camera at: ({x:.1f}, {y:.1f}, {z:.1f})")
    
    # Compute bounds with padding
    x_coords = [p[0] for p in positions_utm]
    y_coords = [p[1] for p in positions_utm]
    
    x_min, x_max = min(x_coords) - 30, max(x_coords) + 30
    y_min, y_max = min(y_coords) - 30, max(y_coords) + 30
    
    bounds = (x_min, y_min, x_max, y_max)
    print(f"  Bounds: [{x_min:.1f}, {y_min:.1f}] to [{x_max:.1f}, {y_max:.1f}]")
    
    # Step 4: Generate orthomosaic with flat DEM
    print("\nStep 3: Generating orthomosaic (flat terrain)...")
    
    # Use flat DEM at ground level
    dem = None  # Will use flat fallback
    
    try:
        output_path = "quick_orthomosaic.tif"
        result = pipeline.generate_orthomosaic(
            output_path=output_path,
            dem=dem,
            bounds=bounds,
            blending='weighted'
        )
        
        print(f"\n{'='*60}")
        print(f"✓ Success! Orthomosaic generated: {result}")
        print(f"{'='*60}")
        
        # Show output info
        import os
        for ext in ['.tif', '.kml', '.json']:
            path = Path(output_path).with_suffix(ext)
            if path.exists():
                size = os.path.getsize(path)
                print(f"  {path.name}: {size:,} bytes")
        
        return True
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
