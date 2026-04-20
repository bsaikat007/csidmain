#!/usr/bin/env python3
"""
Process real drone images to create orthomosaic.

Usage:
    python run_real_images.py /path/to/drone/images/

The script will:
1. Extract GPS coordinates from EXIF
2. Extract gimbal orientation (DJI drones)
3. Generate orthomosaic with proper UTM georeferencing
"""

import sys
import argparse
from pathlib import Path

# Check command line arguments
parser = argparse.ArgumentParser(description='Process drone images to orthomosaic')
parser.add_argument('image_dir', type=Path, help='Directory containing drone images')
parser.add_argument('--gsd', type=float, default=0.05, help='Target GSD in meters (default: 0.05 = 5cm)')
parser.add_argument('--output', type=Path, default=Path('orthomosaic.tif'), help='Output filename')
args = parser.parse_args()

if not args.image_dir.exists():
    print(f"Error: Directory not found: {args.image_dir}")
    sys.exit(1)

print("=" * 60)
print("Drone Orthomosaic Generator")
print("=" * 60)
print(f"Image directory: {args.image_dir}")
print(f"Target GSD: {args.gsd}m ({args.gsd*100:.1f}cm)")
print(f"Output: {args.output}")
print("=" * 60)

# Import and run
from orthomosaic import OrthoPipeline
from orthomosaic.exif_utils import load_drone_image_metadata
import cv2

# Find all images
image_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.dng'}
image_paths = [
    p for p in args.image_dir.iterdir()
    if p.suffix.lower() in image_extensions and not p.name.startswith('.')
]

if len(image_paths) == 0:
    print(f"\nNo images found in {args.image_dir}")
    print(f"Supported formats: {', '.join(image_extensions)}")
    sys.exit(1)

print(f"\nFound {len(image_paths)} images")

# Load first image to get dimensions
sample_img = cv2.imread(str(image_paths[0]))
if sample_img is None:
    print(f"Error: Could not load {image_paths[0]}")
    sys.exit(1)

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
        gsd_target=args.gsd
    )
else:
    print("No camera calibration in EXIF, using estimated parameters")
    print("(For best results, provide camera calibration)")
    pipeline = OrthoPipeline(
        image_size=(width, height),
        gsd_target=args.gsd
    )

# Add all images with valid GPS
valid_count = 0
skipped = []

for img_path in sorted(image_paths):
    metadata = load_drone_image_metadata(img_path)
    
    if metadata['gps'] is None:
        skipped.append((img_path.name, "no GPS"))
        continue
    
    # Load image
    image = cv2.imread(str(img_path))
    if image is None:
        skipped.append((img_path.name, "load failed"))
        continue
    
    # Add to pipeline
    pipeline.add_image(
        image_path=img_path,
        gps=metadata['gps'],
        gimbal=metadata['gimbal'],
        image=image
    )
    
    lat, lon, alt = metadata['gps']
    yaw, pitch, roll = metadata['gimbal']
    print(f"  ✓ {img_path.name}: ({lat:.6f}, {lon:.6f}) @ {alt:.1f}m | Gimbal: ({yaw:.0f}°, {pitch:.0f}°, {roll:.0f}°)")
    valid_count += 1

if valid_count < 2:
    print(f"\nError: Need at least 2 images with GPS, found {valid_count}")
    if skipped:
        print("\nSkipped images:")
        for name, reason in skipped[:10]:
            print(f"  - {name}: {reason}")
    sys.exit(1)

print(f"\nProcessing {valid_count} images...")
print("=" * 60)

# Run pipeline
try:
    result = pipeline.run(str(args.output))
    
    print("\n" + "=" * 60)
    print("✓ SUCCESS!")
    print("=" * 60)
    
    # Show output files
    import os
    output_base = args.output.with_suffix('')
    
    print("\nOutput files:")
    for ext, desc in [
        ('.tif', 'GeoTIFF orthomosaic'),
        ('.kml', 'Google Earth overlay'),
        ('.json', 'Processing metadata')
    ]:
        path = Path(str(output_base) + ext)
        if path.exists():
            size = os.path.getsize(path)
            print(f"  {path.name}")
            print(f"    Size: {size:,} bytes ({size/1024/1024:.2f} MB)")
            print(f"    Type: {desc}")
    
    print(f"\nTo view in Google Earth:")
    print(f"  Open {output_base}.kml in Google Earth Pro")
    print(f"\nTo use in GIS software:")
    print(f"  Load {output_base}.tif (EPSG:{pipeline.utm_transformer.epsg_code})")
    
except Exception as e:
    print(f"\nError during processing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
