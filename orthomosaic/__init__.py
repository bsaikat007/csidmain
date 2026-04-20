"""
Professional Orthomosaic Generation from Drone Imagery

Mathematically rigorous photogrammetry pipeline for perfect orthorectification
with UTM zone handling and Google Earth compatible output.
"""

from .camera import Camera, PinholeCamera, BrownConradyCamera
from .pose import Pose, compute_relative_pose, triangulate_points
from .bundle_adjustment import BundleAdjuster
from .dense_matcher import DenseMatcher
from .orthorectifier import Orthorectifier
from .georeference import UTMTransformer, GeoTIFFWriter
from .pipeline import OrthoPipeline
from .exif_utils import (
    extract_gps_from_exif,
    extract_dji_metadata,
    load_drone_image_metadata
)
from .hardware import (
    HardwareManager,
    TiledProcessor,
    get_hardware_manager
)
from .memory_efficient import StreamingOrthorectifier, BatchProcessor, ProcessingConfig

__all__ = [
    'Camera', 'PinholeCamera', 'BrownConradyCamera',
    'Pose', 'compute_relative_pose', 'triangulate_points',
    'BundleAdjuster',
    'DenseMatcher',
    'Orthorectifier',
    'UTMTransformer', 'GeoTIFFWriter',
    'OrthoPipeline',
    'extract_gps_from_exif', 'extract_dji_metadata', 'load_drone_image_metadata',
    'HardwareManager', 'TiledProcessor', 'ProcessingConfig', 'get_hardware_manager',
    'StreamingOrthorectifier', 'BatchProcessor'
]
