"""
Georeferencing and coordinate transformations.

Handles UTM zone conversion and GeoTIFF generation for Google Earth compatibility.

Mathematical foundation:
- UTM projection: Transverse Mercator projection with specific zone
- Zone determined from longitude: zone = floor((lon + 180) / 6) + 1
- Central meridian: λ0 = (zone - 1) * 6 - 180 + 3
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
import math
from pyproj import Transformer, CRS
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS as RioCRS
from datetime import datetime


@dataclass
class GeoBounds:
    """Geographic bounds with coordinate system."""
    left: float
    bottom: float
    right: float
    top: float
    crs: str  # EPSG code or WKT
    
    def width(self) -> float:
        return self.right - self.left
    
    def height(self) -> float:
        return self.top - self.bottom
    
    def center(self) -> Tuple[float, float]:
        return ((self.left + self.right) / 2, 
                (self.bottom + self.top) / 2)


class UTMTransformer:
    """
    Handles coordinate transformations to/from UTM zones.
    
    For perfect orthomosaic placement:
    1. Determine correct UTM zone from longitude
    2. Transform all coordinates to UTM
    3. Ensure consistent zone across entire project
    """
    
    def __init__(self, zone: Optional[int] = None, 
                 northern_hemisphere: bool = True,
                 reference_lon: Optional[float] = None):
        """
        Initialize UTM transformer.
        
        Args:
            zone: UTM zone number (1-60). If None, computed from reference_lon.
            northern_hemisphere: True for north, False for south
            reference_lon: Reference longitude for zone determination
        """
        if zone is None:
            if reference_lon is None:
                raise ValueError("Must provide either zone or reference_lon")
            zone = self.longitude_to_zone(reference_lon)
        
        self.zone = zone
        self.northern = northern_hemisphere
        
        # Build EPSG code for UTM zone
        # Northern: 32601-32660, Southern: 32701-32760
        if northern_hemisphere:
            self.epsg_code = 32600 + zone
        else:
            self.epsg_code = 32700 + zone
        
        self.crs_wgs84 = CRS.from_epsg(4326)  # WGS84
        self.crs_utm = CRS.from_epsg(self.epsg_code)
        
        # Create transformers
        self.wgs84_to_utm = Transformer.from_crs(
            self.crs_wgs84, self.crs_utm, always_xy=True
        )
        self.utm_to_wgs84 = Transformer.from_crs(
            self.crs_utm, self.crs_wgs84, always_xy=True
        )
        
        # Central meridian for this zone
        self.central_meridian = (zone - 1) * 6 - 180 + 3
        
        print(f"UTM Zone {zone}{'N' if northern_hemisphere else 'S'} "
              f"(EPSG:{self.epsg_code}), Central Meridian: {self.central_meridian}°")
    
    @staticmethod
    def longitude_to_zone(longitude: float) -> int:
        """
        Compute UTM zone from longitude.
        
        Formula: zone = ⌊(lon + 180) / 6⌋ + 1
        Special cases:
        - Zone 32V (Norway)
        - Zone 31X, 33X, 35X, 37X (Svalbard)
        """
        # Handle special Svalbard zones
        if 72 <= longitude < 84:
            # Svalbard special zones
            if 0 <= longitude < 9:
                return 31
            elif 9 <= longitude < 21:
                return 33
            elif 21 <= longitude < 33:
                return 35
            elif 33 <= longitude < 42:
                return 37
        
        zone = int((longitude + 180) / 6) + 1
        return max(1, min(60, zone))  # Clamp to valid range
    
    @classmethod
    def from_coordinates(cls, 
                         lats: List[float], 
                         lons: List[float]) -> 'UTMTransformer':
        """
        Create transformer from list of coordinates.
        
        Automatically determines optimal zone based on coordinate distribution.
        """
        # Compute mean longitude
        mean_lon = np.mean(lons)
        zone = cls.longitude_to_zone(mean_lon)
        
        # Determine hemisphere from mean latitude
        mean_lat = np.mean(lats)
        northern = mean_lat >= 0
        
        return cls(zone=zone, northern_hemisphere=northern)
    
    def latlon_to_utm(self, 
                     lat: float, 
                     lon: float) -> Tuple[float, float]:
        """
        Transform WGS84 lat/lon to UTM easting/northing.
        
        Returns:
            (easting, northing) in meters
        """
        easting, northing = self.wgs84_to_utm.transform(lon, lat)
        return easting, northing
    
    def batch_latlon_to_utm(self,
                           lats: np.ndarray,
                           lons: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Batch transform lat/lon to UTM."""
        eastings, northings = self.wgs84_to_utm.transform(lons, lats)
        return np.array(eastings), np.array(northings)
    
    def utm_to_latlon(self,
                     easting: float,
                     northing: float) -> Tuple[float, float]:
        """
        Transform UTM easting/northing to WGS84 lat/lon.
        
        Returns:
            (latitude, longitude) in degrees
        """
        lon, lat = self.utm_to_wgs84.transform(easting, northing)
        return lat, lon
    
    def batch_utm_to_latlon(self,
                           eastings: np.ndarray,
                           northings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Batch transform UTM to lat/lon."""
        lons, lats = self.utm_to_wgs84.transform(eastings, northings)
        return np.array(lats), np.array(lons)
    
    def compute_grid_convergence(self,
                                 lat: float,
                                 lon: float) -> float:
        """
        Compute grid convergence angle at given location.
        
        Grid convergence is the angle between true north and grid north.
        Important for accurate orientation of drone images.
        
        Formula: γ = arctan(tan(λ - λ0) * sin(φ))
        where φ = latitude, λ = longitude, λ0 = central meridian
        """
        d_lon = np.radians(lon - self.central_meridian)
        lat_rad = np.radians(lat)
        
        convergence = np.arctan(
            np.tan(d_lon) * np.sin(lat_rad)
        )
        
        return np.degrees(convergence)
    
    def compute_scale_factor(self,
                            lat: float,
                            lon: float) -> float:
        """
        Compute UTM scale factor at given location.
        
        Scale factor k = 0.9996 at central meridian
        Increases away from central meridian
        
        Formula accounts for projection distortion.
        """
        d_lon = np.radians(lon - self.central_meridian)
        lat_rad = np.radians(lat)
        
        # Scale factor formula for Transverse Mercator
        A = np.cos(lat_rad) * np.sin(d_lon)
        k = 0.9996 / np.sqrt(1 - A**2)
        
        return k


class GeoTIFFWriter:
    """
    Write GeoTIFF files compatible with Google Earth and GIS software.
    
    Properly encodes:
    - GeoTIFF tags for spatial reference
    - World file transformation (GeoTransform)
    - Projection information
    """
    
    def __init__(self, crs: str = "EPSG:32633"):
        """
        Initialize writer with coordinate reference system.
        
        Args:
            crs: CRS string (EPSG code or WKT)
        """
        self.crs = crs
    
    def write_orthomosaic(self,
                         output_path: str,
                         image: np.ndarray,
                         bounds: GeoBounds,
                         gsd: Optional[float] = None,
                         compress: str = 'lzw',
                         nodata: Optional[int] = None) -> None:
        """
        Write orthomosaic as GeoTIFF.
        
        Args:
            output_path: Output file path
            image: Orthomosaic image (H x W x C or H x W)
            bounds: Geographic bounds
            gsd: Ground sample distance (computed from bounds if not provided)
            compress: Compression method ('lzw', 'deflate', 'none')
            nodata: No-data value
        """
        # Determine dimensions
        if len(image.shape) == 3:
            height, width, count = image.shape
        else:
            height, width = image.shape
            count = 1
        
        # Compute resolution
        if gsd is None:
            gsd_x = bounds.width() / width
            gsd_y = bounds.height() / height
            gsd = (gsd_x + gsd_y) / 2
        else:
            gsd_x = gsd_y = gsd
        
        # Build GeoTransform
        # GeoTransform: (left, pixel_width, 0, top, 0, -pixel_height)
        # Note: top-left origin, y increases downward
        transform = from_origin(
            bounds.left,
            bounds.top,
            gsd_x,
            gsd_y
        )
        
        # Prepare data for rasterio
        if count == 1:
            # Single band
            write_data = image[np.newaxis, :, :]
        else:
            # Multi-band: rasterio expects (band, y, x)
            write_data = np.transpose(image, (2, 0, 1))
        
        # Determine dtype
        dtype = image.dtype
        
        # Build profile
        profile = {
            'driver': 'GTiff',
            'height': height,
            'width': width,
            'count': count,
            'dtype': dtype,
            'crs': bounds.crs,
            'transform': transform,
            'compress': compress,
            'tiled': True,
            'blockxsize': 256,
            'blockysize': 256,
        }
        
        if nodata is not None:
            profile['nodata'] = nodata
        
        # Write
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(write_data)
            
            # Write additional metadata
            dst.update_tags(
                CREATED=datetime.now().isoformat(),
                SOFTWARE='Professional Orthomosaic Generator',
                DESCRIPTION='Orthorectified drone imagery'
            )
        
        print(f"Wrote GeoTIFF: {output_path}")
        print(f"  Dimensions: {width}x{height}")
        print(f"  Bands: {count}")
        print(f"  CRS: {bounds.crs}")
        print(f"  GSD: {gsd:.3f}m")
        print(f"  Bounds: [{bounds.left:.2f}, {bounds.bottom:.2f}] to "
              f"[{bounds.right:.2f}, {bounds.top:.2f}]")
    
    def create_kml_overlay(self,
                          output_path: str,
                          geotiff_path: str,
                          bounds: GeoBounds,
                          name: str = "Orthomosaic") -> None:
        """
        Create KML file for Google Earth overlay.
        
        Creates a KML GroundOverlay that references the GeoTIFF.
        """
        lat_min, lon_min = bounds.bottom, bounds.left
        lat_max, lon_max = bounds.top, bounds.right
        
        # If bounds are in UTM, convert to lat/lon
        if 'EPSG:32' in bounds.crs:  # UTM
            zone = int(bounds.crs.split(':')[1][-2:])
            northern = bounds.crs.startswith('EPSG:326')
            transformer = UTMTransformer(zone=zone, northern_hemisphere=northern)
            
            lat_min, lon_min = transformer.utm_to_latlon(bounds.left, bounds.bottom)
            lat_max, lon_max = transformer.utm_to_latlon(bounds.right, bounds.top)
        
        kml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <GroundOverlay>
    <name>{name}</name>
    <description>Orthomosaic from drone imagery</description>
    <Icon>
      <href>{geotiff_path}</href>
    </Icon>
    <LatLonBox>
      <north>{lat_max}</north>
      <south>{lat_min}</south>
      <east>{lon_max}</east>
      <west>{lon_min}</west>
    </LatLonBox>
  </GroundOverlay>
</kml>"""
        
        with open(output_path, 'w') as f:
            f.write(kml_content)
        
        print(f"Wrote KML overlay: {output_path}")
    
    def write_world_file(self,
                        output_path: str,
                        bounds: GeoBounds,
                        width: int,
                        height: int) -> None:
        """
        Write ESRI World File (.tfw).
        
        Provides georeferencing information for use with standard TIFF.
        Format (6 lines):
        1. Pixel size in x direction
        2. Rotation term (row 0, column 1) - usually 0
        3. Rotation term (row 1, column 0) - usually 0
        4. Pixel size in y direction (negative)
        5. X coordinate of center of top-left pixel
        6. Y coordinate of center of top-left pixel
        """
        gsd_x = bounds.width() / width
        gsd_y = bounds.height() / height
        
        # Top-left pixel center
        x_center = bounds.left + gsd_x / 2
        y_center = bounds.top - gsd_y / 2
        
        world_content = f"""{gsd_x}
0.0
0.0
{-gsd_y}
{x_center}
{y_center}
"""
        
        with open(output_path, 'w') as f:
            f.write(world_content)
        
        print(f"Wrote World File: {output_path}")


def compute_optimal_utm_zone(gps_data: List[Tuple[float, float, float]]) -> Tuple[int, bool]:
    """
    Compute optimal UTM zone for a set of GPS coordinates.
    
    Args:
        gps_data: List of (lat, lon, alt) tuples
        
    Returns:
        (zone, is_northern)
    """
    lons = [lon for _, lon, _ in gps_data]
    lats = [lat for lat, _, _ in gps_data]
    
    mean_lon = np.mean(lons)
    mean_lat = np.mean(lats)
    
    zone = UTMTransformer.longitude_to_zone(mean_lon)
    northern = mean_lat >= 0
    
    return zone, northern
