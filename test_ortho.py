"""
Test script for orthomosaic generation.

Can process:
1. Real drone images with EXIF GPS data
2. CSV file with image paths and coordinates
3. Synthetic test data (for validation)

Usage:
    python test_ortho.py --images /path/to/images/
    python test_ortho.py --csv metadata.csv
    python test_ortho.py --synthetic  # Run with test data
"""

import argparse
import numpy as np
import cv2
from pathlib import Path
import sys

from orthomosaic import OrthoPipeline
from orthomosaic.exif_utils import load_drone_image_metadata, create_metadata_from_csv


def create_test_images(output_dir: Path, num_images: int = 4):
    """
    Create synthetic test images with simple patterns.
    
    These simulate drone imagery for testing the pipeline.
    """
    output_dir.mkdir(exist_ok=True)
    
    # Create a simple test pattern
    def create_pattern(width=4000, height=3000, seed=0):
        np.random.seed(seed)
        
        # Base gradient
        x = np.linspace(0, 1, width)
        y = np.linspace(0, 1, height)
        xx, yy = np.meshgrid(x, y)
        
        # Create checkerboard + gradient pattern
        checker = ((xx * 10).astype(int) % 2) ^ ((yy * 10).astype(int) % 2)
        gradient = (xx + yy) / 2
        
        # Combine
        pattern = (checker * 0.5 + gradient * 0.5) * 255
        
        # Add some texture
        noise = np.random.randn(height, width) * 20
        pattern = np.clip(pattern + noise, 0, 255).astype(np.uint8)
        
        # Convert to RGB
        rgb = np.stack([pattern, pattern, pattern], axis=2)
        
        return rgb
    
    # Define positions for 2x2 grid (100m x 100m area)
    base_lat, base_lon = 45.0, 15.0  # Example location
    altitude = 50.0
    spacing = 0.0005  # degrees ≈ 50m
    
    image_paths = []
    
    positions = [
        (base_lat, base_lon),
        (base_lat, base_lon + spacing),
        (base_lat + spacing, base_lon),
        (base_lat + spacing, base_lon + spacing),
    ]
    
    for i, (lat, lon) in enumerate(positions):
        # Create image with unique pattern
        img = create_pattern(seed=i)
        
        # Save image
        img_path = output_dir / f"test_image_{i:03d}.jpg"
        cv2.imwrite(str(img_path), img)
        image_paths.append(img_path)
        
        print(f"Created: {img_path} ({lat:.6f}, {lon:.6f})")
    
    # Create metadata CSV
    csv_path = output_dir / "metadata.csv"
    with open(csv_path, 'w') as f:
        f.write("image_path,latitude,longitude,altitude,yaw,pitch,roll\n")
        for i, (lat, lon) in enumerate(positions):
            img_path = f"test_image_{i:03d}.jpg"
            f.write(f"{img_path},{lat},{lon},{altitude},0,-90,0\n")
    
    print(f"\nCreated metadata: {csv_path}")
    print(f"Test images in: {output_dir}")
    
    return image_paths, csv_path


def run_synthetic_test():
    """Run pipeline with synthetic test data."""
    print("=" * 60)
    print("Running Synthetic Test")
    print("=" * 60)
    
    # Create test data
    test_dir = Path("test_data")
    image_paths, csv_path = create_test_images(test_dir)
    
    # Load metadata
    metadata_list = create_metadata_from_csv(csv_path)
    
    # Initialize pipeline
    pipeline = OrthoPipeline(
        image_size=(4000, 3000),
        gsd_target=0.05  # 5cm GSD
    )
    
    # Add images
    for meta in metadata_list:
        img_path = test_dir / meta['path'].name
        if img_path.exists():
            # Load image
            image = cv2.imread(str(img_path))
            
            pipeline.add_image(
                image_path=img_path,
                gps=meta['gps'],
                gimbal=meta['gimbal'],
                image=image
            )
            print(f"Added: {img_path.name}")
    
    # Run pipeline
    print("\nRunning pipeline...")
    output_path = "test_orthomosaic.tif"
    
    try:
        result = pipeline.run(output_path)
        print(f"\nSuccess! Output: {result}")
        
        # Check outputs
        import os
        for ext in ['.tif', '.kml', '.json']:
            path = Path(output_path).with_suffix(ext)
            if path.exists():
                size = os.path.getsize(path)
                print(f"  {path.name}: {size:,} bytes")
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_real_images(image_dir: Path):
    """Run pipeline with real drone images."""
    print("=" * 60)
    print(f"Processing images from: {image_dir}")
    print("=" * 60)
    
    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
    image_paths = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in image_extensions
    ]
    
    if len(image_paths) == 0:
        print("No images found!")
        return False
    
    print(f"Found {len(image_paths)} images")
    
    # Load first image to get camera parameters
    sample_img = cv2.imread(str(image_paths[0]))
    if sample_img is None:
        print(f"Could not load: {image_paths[0]}")
        return False
    
    height, width = sample_img.shape[:2]
    print(f"Image dimensions: {width}x{height}")
    
    # Try to extract camera calibration from EXIF
    first_meta = load_drone_image_metadata(image_paths[0])
    
    if first_meta['camera_matrix'] is not None:
        K = first_meta['camera_matrix']
        print(f"Camera matrix from EXIF:\n{K}")
        pipeline = OrthoPipeline(
            camera_matrix=K,
            image_size=(width, height),
            gsd_target=0.05
        )
    else:
        print("No camera calibration found in EXIF, using estimated parameters")
        pipeline = OrthoPipeline(
            image_size=(width, height),
            gsd_target=0.05
        )
    
    # Add all images
    valid_images = 0
    for img_path in sorted(image_paths):
        metadata = load_drone_image_metadata(img_path)
        
        if metadata['gps'] is None:
            print(f"  Skipping {img_path.name} (no GPS)")
            continue
        
        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  Could not load: {img_path.name}")
            continue
        
        pipeline.add_image(
            image_path=img_path,
            gps=metadata['gps'],
            gimbal=metadata['gimbal'],
            image=image
        )
        
        lat, lon, alt = metadata['gps']
        print(f"  Added: {img_path.name} ({lat:.6f}, {lon:.6f}, {alt:.1f}m)")
        valid_images += 1
    
    if valid_images < 2:
        print(f"\nNeed at least 2 images with GPS, found {valid_images}")
        return False
    
    print(f"\nProcessing {valid_images} images...")
    
    # Run pipeline
    output_path = str(image_dir / "orthomosaic.tif")
    
    try:
        result = pipeline.run(output_path)
        print(f"\nSuccess! Output: {result}")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_from_csv(csv_path: Path):
    """Run pipeline using CSV metadata file."""
    print("=" * 60)
    print(f"Loading from CSV: {csv_path}")
    print("=" * 60)
    
    metadata_list = create_metadata_from_csv(csv_path)
    print(f"Loaded {len(metadata_list)} images from CSV")
    
    if len(metadata_list) == 0:
        return False
    
    # Get first image for dimensions
    first_path = Path(metadata_list[0]['path'])
    if not first_path.exists():
        first_path = csv_path.parent / first_path.name
    
    if not first_path.exists():
        print(f"Cannot find image: {first_path}")
        return False
    
    sample_img = cv2.imread(str(first_path))
    if sample_img is None:
        print(f"Could not load: {first_path}")
        return False
    
    height, width = sample_img.shape[:2]
    
    # Initialize pipeline
    pipeline = OrthoPipeline(
        image_size=(width, height),
        gsd_target=0.05
    )
    
    # Add images
    for meta in metadata_list:
        img_path = Path(meta['path'])
        if not img_path.exists():
            img_path = csv_path.parent / img_path.name
        
        if not img_path.exists():
            print(f"  Not found: {img_path}")
            continue
        
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  Could not load: {img_path}")
            continue
        
        pipeline.add_image(
            image_path=img_path,
            gps=meta['gps'],
            gimbal=meta['gimbal'],
            image=image
        )
        
        print(f"  Added: {img_path.name}")
    
    # Run
    output_path = str(csv_path.parent / "orthomosaic.tif")
    
    try:
        result = pipeline.run(output_path)
        print(f"\nSuccess! Output: {result}")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Test orthomosaic generation'
    )
    
    parser.add_argument(
        '--images', '-i',
        type=Path,
        help='Directory containing drone images with EXIF GPS'
    )
    
    parser.add_argument(
        '--csv', '-c',
        type=Path,
        help='CSV file with image metadata'
    )
    
    parser.add_argument(
        '--synthetic', '-s',
        action='store_true',
        help='Run with synthetic test data'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('orthomosaic.tif'),
        help='Output file path'
    )
    
    args = parser.parse_args()
    
    # Determine mode
    if args.synthetic:
        success = run_synthetic_test()
    elif args.csv:
        success = run_from_csv(args.csv)
    elif args.images:
        success = run_real_images(args.images)
    else:
        # Default to synthetic test
        print("No input specified, running synthetic test...")
        success = run_synthetic_test()
    
    if success:
        print("\n✓ Test completed successfully")
        sys.exit(0)
    else:
        print("\n✗ Test failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
