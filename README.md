# Professional Orthomosaic Generator

A mathematically rigorous photogrammetry pipeline for generating perfect orthomosaics from drone imagery, with precise UTM zone handling and Google Earth compatibility.

## Mathematical Foundation

### Camera Models

The system implements rigorous camera geometry using the **Brown-Conrady distortion model**:

```
r² = x² + y²

Radial distortion:
  Δr = k₁r² + k₂r⁴ + k₃r⁶

Tangential distortion:
  Δx = p₁(r² + 2x²) + 2p₂xy
  Δy = p₂(r² + 2y²) + 2p₁xy

Distorted coordinates:
  x' = x(1 + Δr) + Δx
  y' = y(1 + Δr) + Δy
```

### Collinearity Equations

The fundamental projection equation transforms 3D world coordinates to image coordinates:

```
u = cx - f * (r₁₁(X-Xc) + r₂₁(Y-Yc) + r₃₁(Z-Zc)) / (r₁₃(X-Xc) + r₂₃(Y-Yc) + r₃₃(Z-Zc))
v = cy - f * (r₁₂(X-Xc) + r₂₂(Y-Yc) + r₃₂(Z-Zc)) / (r₁₃(X-Xc) + r₂₃(Y-Yc) + r₃₃(Z-Zc))
```

Where:
- (X, Y, Z): World coordinates of ground point
- (Xc, Yc, Zc): Camera position
- rᵢⱼ: Elements of rotation matrix R
- f: Focal length in pixels
- (cx, cy): Principal point

### Bundle Adjustment

Sparse bundle adjustment minimizes reprojection error:

```
minimize: Σᵢ Σⱼ ||xᵢⱼ - π(Pᵢ, Xⱼ)||²
```

Where:
- xᵢⱼ: Observed image point j in image i
- Pᵢ: Camera parameters for image i
- Xⱼ: 3D point j
- π: Perspective projection function

### UTM Projection

For perfect georeferencing, coordinates are transformed using the correct UTM zone:

```
zone = ⌊(longitude + 180) / 6⌋ + 1

Easting calculation with scale factor k₀ = 0.9996:
  E = k₀ * N * (A + (1-T+C)A³/6 + (5-18T+T²+72C-58e'²)A⁵/120) + 500000

Northing calculation:
  N = k₀ * (M + N*tan(φ)*(A²/2 + (5-T+9C+4C²)A⁴/24 + (61-58T+T²+600C-330e'²)A⁶/720))
```

## Features

- **Rigorous Camera Models**: Brown-Conrady distortion correction
- **Bundle Adjustment**: Sparse Levenberg-Marquardt optimization
- **Dense Matching**: Semi-Global Matching (SGM) and plane-sweep stereo
- **Perfect UTM Handling**: Automatic zone detection with grid convergence correction
- **Google Earth Compatible**: GeoTIFF with KML overlay generation
- **Terrain-Corrected**: Uses DEM for true orthorectification

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Pipeline

```python
from orthomosaic import OrthoPipeline

# Initialize with camera calibration
pipeline = OrthoPipeline(
    camera_matrix=K,           # 3x3 intrinsic matrix
    dist_coeffs=dist,          # [k1, k2, p1, p2, k3]
    image_size=(4000, 3000),   # (width, height)
    gsd_target=0.05            # 5cm per pixel
)

# Add images with GPS metadata
for image_path in drone_images:
    pipeline.add_image(
        image_path=path,
        gps=(lat, lon, alt),           # WGS84 coordinates
        gimbal=(yaw, pitch, roll)     # Gimbal angles
    )

# Run complete pipeline
output_path = pipeline.run("output_orthomosaic.tif")
```

### Custom Processing

```python
# Initialize
pipeline = OrthoPipeline(gsd_target=0.03)

# Add images
for img_data in images:
    pipeline.add_image(**img_data)

# Step-by-step processing
pipeline.initialize_poses_from_gps()
pipeline.run_bundle_adjustment(max_iterations=100)
dem, bounds = pipeline.generate_dem()
pipeline.generate_orthomosaic("output.tif", dem, bounds)
```

### Direct API Usage

```python
from orthomosaic import BrownConradyCamera, Pose, Orthorectifier

# Create camera model
camera = BrownConradyCamera(
    width=4000, height=3000,
    fx=2850, fy=2850, cx=2000, cy=1500,
    k1=0.012, k2=-0.035, p1=0.001, p2=-0.002
)

# Create pose from GPS/IMU
pose = Pose.from_euler_angles(
    omega=roll_rad,    # Roll
    phi=pitch_rad,     # Pitch
    kappa=yaw_rad,     # Yaw (heading)
    position=np.array([easting, northing, -altitude])
)

# Orthorectify single image
ortho_params = OrthoParams(
    gsd=0.05,
    output_bounds=(xmin, ymin, xmax, ymax),
    elevation_model=dem
)

rectifier = Orthorectifier(ortho_params)
ortho_image, mask = rectifier.orthorectify_image(image, pose, camera)
```

## Output Files

The pipeline generates three files:

1. **GeoTIFF** (`.tif`): Orthorectified image with embedded georeferencing
2. **KML** (`.kml`): Google Earth overlay file
3. **Metadata** (`.json`): Processing parameters and statistics

## UTM Zone Handling

The system automatically determines the correct UTM zone:

```python
from orthomosaic import UTMTransformer

# From reference longitude
utm = UTMTransformer(reference_lon=15.5)  # Auto-detects zone 33

# Or explicit zone
utm = UTMTransformer(zone=33, northern_hemisphere=True)

# Transform coordinates
easting, northing = utm.latlon_to_utm(45.5, 15.5)
lat, lon = utm.utm_to_latlon(easting, northing)

# Grid convergence for accurate orientation
convergence = utm.compute_grid_convergence(lat, lon)
```

## Camera Calibration

For best results, provide calibrated camera parameters:

```python
# From checkerboard calibration
import cv2

# Calibration target
objp = np.zeros((6*9, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * square_size

# Collect corners from multiple images
ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, (w, h), None, None
)

# Use in pipeline
pipeline = OrthoPipeline(camera_matrix=K, dist_coeffs=dist)
```

## Architecture

```
orthomosaic/
├── camera.py           # Camera models (Pinhole, Brown-Conrady)
├── pose.py             # Pose estimation and triangulation
├── bundle_adjustment.py # Sparse bundle adjustment
├── dense_matcher.py    # Dense stereo matching
├── orthorectifier.py   # Orthorectification with terrain
├── georeference.py     # UTM and GeoTIFF handling
└── pipeline.py         # Complete processing pipeline
```

## Performance Considerations

- **Bundle Adjustment**: Complexity O(N_cameras + N_points)³
- **Dense Matching**: Memory-intensive; use SSD or RAM disk
- **Orthorectification**: GPU acceleration recommended for large datasets
- **DEM Resolution**: Half of ortho GSD is usually sufficient

## References

- Hartley & Zisserman, "Multiple View Geometry in Computer Vision"
- Kraus, "Photogrammetry: Geometry from Images and Laser Scans"
- DJI SDK Documentation for camera calibration parameters
- USGS UTM projection formulas
