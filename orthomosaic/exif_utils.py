"""
EXIF metadata extraction from drone images.

Extracts GPS coordinates, gimbal orientation, and camera parameters
from image metadata.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from pathlib import Path
import json


def extract_gps_from_exif(image_path: Path) -> Optional[Tuple[float, float, float]]:
    """
    Extract GPS coordinates from image EXIF data.
    
    Returns:
        (latitude, longitude, altitude) or None if not found
    """
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS, GPSTAGS
        
        img = Image.open(image_path)
        exif = img._getexif()
        
        if exif is None:
            return None
        
        # Find GPS info
        gps_info = None
        for tag_id, value in exif.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag == 'GPSInfo':
                gps_info = value
                break
        
        if gps_info is None:
            return None
        
        # Parse GPS coordinates
        def convert_to_degrees(value):
            """Convert GPS coordinates to decimal degrees."""
            d = float(value[0])
            m = float(value[1])
            s = float(value[2])
            return d + (m / 60.0) + (s / 3600.0)
        
        lat = convert_to_degrees(gps_info[2])  # GPSLatitude
        lat_ref = gps_info[1]  # GPSLatitudeRef
        if lat_ref == 'S':
            lat = -lat
        
        lon = convert_to_degrees(gps_info[4])  # GPSLongitude
        lon_ref = gps_info[3]  # GPSLongitudeRef
        if lon_ref == 'W':
            lon = -lon
        
        # Altitude
        alt = float(gps_info[6])  # GPSAltitude
        alt_ref = gps_info[5]  # GPSAltitudeRef
        if alt_ref == 1:  # Below sea level
            alt = -alt
        
        return (lat, lon, alt)
        
    except Exception as e:
        print(f"Could not extract GPS from {image_path}: {e}")
        return None


def extract_dji_metadata(image_path: Path) -> Dict:
    """
    Extract DJI-specific metadata from XMP.
    
    DJI drones store additional data in XMP tags including:
    - Gimbal orientation (Yaw, Pitch, Roll)
    - Flight orientation
    - Relative altitude
    """
    metadata = {}
    
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        
        img = Image.open(image_path)
        
        # Try to get XMP data
        if hasattr(img, 'info') and 'xmp' in img.info:
            xmp = img.info['xmp']
            # Parse XMP for DJI tags
            # This is simplified - full XMP parsing would use xml library
            xmp_str = xmp.decode('utf-8', errors='ignore') if isinstance(xmp, bytes) else str(xmp)
            
            # Extract DJI gimbal angles
            if 'GimbalYawDegree' in xmp_str:
                import re
                yaw_match = re.search(r'GimbalYawDegree="([^"]+)"', xmp_str)
                pitch_match = re.search(r'GimbalPitchDegree="([^"]+)"', xmp_str)
                roll_match = re.search(r'GimbalRollDegree="([^"]+)"', xmp_str)
                
                if yaw_match:
                    metadata['gimbal_yaw'] = float(yaw_match.group(1))
                if pitch_match:
                    metadata['gimbal_pitch'] = float(pitch_match.group(1))
                if roll_match:
                    metadata['gimbal_roll'] = float(roll_match.group(1))
        
        # Also try EXIF for standard orientation
        exif = img._getexif()
        if exif:
            for tag_id, value in exif.items():
                tag = TAGS.get(tag_id, tag_id)
                if tag == 'Orientation':
                    metadata['orientation'] = value
                    
    except Exception as e:
        print(f"Could not extract DJI metadata from {image_path}: {e}")
    
    return metadata


def extract_camera_parameters(image_path: Path) -> Dict:
    """
    Extract camera intrinsic parameters from EXIF.
    
    Returns focal length, sensor size, etc.
    """
    params = {}
    
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        
        img = Image.open(image_path)
        exif = img._getexif()
        
        if exif is None:
            return params
        
        for tag_id, value in exif.items():
            tag = TAGS.get(tag_id, tag_id)
            
            if tag == 'FocalLength':
                # Focal length in mm
                if isinstance(value, tuple):
                    params['focal_length_mm'] = float(value[0]) / float(value[1])
                else:
                    params['focal_length_mm'] = float(value)
            
            elif tag == 'FocalPlaneXResolution':
                params['focal_plane_x_res'] = value
            
            elif tag == 'FocalPlaneYResolution':
                params['focal_plane_y_res'] = value
            
            elif tag == 'FocalPlaneResolutionUnit':
                params['focal_plane_unit'] = value  # 2 = inch, 3 = cm
            
            elif tag == 'Make':
                params['make'] = str(value)
            
            elif tag == 'Model':
                params['model'] = str(value)
        
        # Compute pixel size if we have focal plane resolution
        if 'focal_plane_x_res' in params and 'focal_plane_unit' in params:
            # Convert to pixels per mm
            if params['focal_plane_unit'] == 2:  # inch
                ppmm = params['focal_plane_x_res'] / 25.4
            else:  # cm
                ppmm = params['focal_plane_x_res'] / 10
            
            params['pixel_size_mm'] = 1.0 / ppmm
        
        # Image dimensions
        params['width'], params['height'] = img.size
        
    except Exception as e:
        print(f"Could not extract camera parameters: {e}")
    
    return params


def compute_intrinsic_matrix(params: Dict) -> Optional[np.ndarray]:
    """
    Compute camera intrinsic matrix from EXIF parameters.
    
    K = [[fx, 0, cx],
         [0, fy, cy],
         [0,  0,  1]]
    """
    if 'focal_length_mm' not in params:
        return None
    
    focal_mm = params['focal_length_mm']
    width = params.get('width', 4000)
    height = params.get('height', 3000)
    
    # Estimate sensor size if not provided
    # Common drone sensors:
    # - DJI Phantom 4: 1" sensor = 13.2 x 8.8 mm
    # - DJI Mavic: 1/2.3" sensor ≈ 6.3 x 4.7 mm
    
    if 'pixel_size_mm' in params:
        pixel_size = params['pixel_size_mm']
        sensor_width = width * pixel_size
    else:
        # Assume 1" sensor for unknown cameras
        sensor_width = 13.2
        pixel_size = sensor_width / width
    
    # Focal length in pixels
    fx = focal_mm * width / sensor_width
    fy = fx  # Assume square pixels
    
    # Principal point (center of image)
    cx = width / 2
    cy = height / 2
    
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    
    return K


def load_drone_image_metadata(image_path: Path) -> Dict:
    """
    Load all relevant metadata from a drone image.
    
    Returns dictionary with:
    - gps: (lat, lon, alt)
    - gimbal: (yaw, pitch, roll)
    - camera: intrinsic matrix
    - dimensions: (width, height)
    """
    metadata = {
        'path': image_path,
        'gps': None,
        'gimbal': (0, -90, 0),  # Default nadir
        'camera_matrix': None,
        'dimensions': None
    }
    
    # Extract GPS
    gps = extract_gps_from_exif(image_path)
    if gps:
        metadata['gps'] = gps
    
    # Extract DJI gimbal data
    dji_meta = extract_dji_metadata(image_path)
    if 'gimbal_yaw' in dji_meta:
        metadata['gimbal'] = (
            dji_meta.get('gimbal_yaw', 0),
            dji_meta.get('gimbal_pitch', -90),
            dji_meta.get('gimbal_roll', 0)
        )
    
    # Extract camera parameters
    cam_params = extract_camera_parameters(image_path)
    if cam_params:
        metadata['camera_matrix'] = compute_intrinsic_matrix(cam_params)
        metadata['dimensions'] = (cam_params.get('width'), cam_params.get('height'))
    
    return metadata


def create_metadata_from_csv(csv_path: Path) -> List[Dict]:
    """
    Load image metadata from CSV file.
    
    Expected columns:
    image_path, latitude, longitude, altitude, yaw, pitch, roll
    """
    import csv
    
    metadata_list = []
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metadata = {
                'path': Path(row['image_path']),
                'gps': (
                    float(row['latitude']),
                    float(row['longitude']),
                    float(row['altitude'])
                ),
                'gimbal': (
                    float(row.get('yaw', 0)),
                    float(row.get('pitch', -90)),
                    float(row.get('roll', 0))
                )
            }
            metadata_list.append(metadata)
    
    return metadata_list
