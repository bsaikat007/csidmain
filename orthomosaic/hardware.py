"""
Hardware detection and acceleration management.

Automatically detects available hardware (CUDA, CPU) and provides
memory-efficient processing with automatic fallback.
"""

import numpy as np
import os
from typing import Optional, Tuple, Literal
import warnings

# Hardware detection flags
HAS_CUDA = False
HAS_CUPY = False
HAS_TORCH = False
CUDA_DEVICE_COUNT = 0

# Try to detect CUDA availability
try:
    import torch
    if torch.cuda.is_available():
        HAS_TORCH = True
        CUDA_DEVICE_COUNT = torch.cuda.device_count()
        HAS_CUDA = True
except ImportError:
    pass

try:
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() > 0:
        HAS_CUPY = True
        CUDA_DEVICE_COUNT = max(CUDA_DEVICE_COUNT, cp.cuda.runtime.getDeviceCount())
        HAS_CUDA = True
except Exception:
    pass

# CPU detection
CPU_COUNT = os.cpu_count() or 4


class HardwareManager:
    """
    Manages hardware resources with automatic fallback.
    
    Features:
    - Automatic CUDA/CPU detection
    - Memory monitoring and OOM prevention
    - Tiled processing for large datasets
    - Automatic batch size adjustment
    """
    
    def __init__(self, 
                 prefer_gpu: bool = True,
                 memory_fraction: float = 0.8,
                 max_tile_size: int = 2048):
        """
        Initialize hardware manager.
        
        Args:
            prefer_gpu: Prefer GPU if available
            memory_fraction: Fraction of GPU memory to use (0-1)
            max_tile_size: Maximum tile size for processing
        """
        self.prefer_gpu = prefer_gpu and HAS_CUDA
        self.memory_fraction = memory_fraction
        self.max_tile_size = max_tile_size
        
        # Device info
        self.device = 'cuda' if (HAS_CUDA and prefer_gpu) else 'cpu'
        self.device_id = 0
        
        # Memory tracking
        self.gpu_memory_total = 0
        self.gpu_memory_available = 0
        
        if self.device == 'cuda':
            self._init_cuda()
        
        print(f"Hardware: {self.get_hardware_info()}")
    
    def _init_cuda(self):
        """Initialize CUDA and query memory."""
        if HAS_TORCH:
            try:
                props = torch.cuda.get_device_properties(0)
                self.gpu_memory_total = props.total_memory
                # Reserve some memory for system
                self.gpu_memory_available = int(self.gpu_memory_total * self.memory_fraction)
                print(f"GPU: {props.name}, {self.gpu_memory_total/1e9:.1f} GB")
            except Exception as e:
                print(f"CUDA init warning: {e}")
                self.device = 'cpu'
        
        if HAS_CUPY and self.device == 'cuda':
            try:
                cp.cuda.Device(0).use()
                mem_info = cp.cuda.runtime.memGetInfo()
                self.gpu_memory_available = min(
                    self.gpu_memory_available,
                    int(mem_info[0] * self.memory_fraction)
                )
            except Exception as e:
                print(f"CuPy init warning: {e}")
    
    def get_hardware_info(self) -> str:
        """Get hardware summary."""
        if self.device == 'cuda':
            if HAS_TORCH:
                name = torch.cuda.get_device_name(0)
                return f"CUDA: {name}"
            return "CUDA: Available"
        return f"CPU: {CPU_COUNT} cores"
    
    def estimate_memory_usage(self, 
                             shape: Tuple[int, ...], 
                             dtype=np.float32) -> int:
        """Estimate memory usage in bytes for array."""
        itemsize = np.dtype(dtype).itemsize
        return int(np.prod(shape) * itemsize)
    
    def get_optimal_tile_size(self, 
                             image_shape: Tuple[int, int],
                             num_channels: int = 3) -> int:
        """
        Calculate optimal tile size based on available memory.
        
        Ensures we don't exceed GPU memory during processing.
        """
        if self.device == 'cpu':
            return self.max_tile_size
        
        # Conservative estimate: need 4x tile size for processing
        bytes_per_pixel = num_channels * 4  # float32
        
        # Account for intermediate buffers
        safety_factor = 8
        
        max_tile_pixels = self.gpu_memory_available / (bytes_per_pixel * safety_factor)
        max_tile = int(np.sqrt(max_tile_pixels))
        
        # Clamp to reasonable range
        tile_size = max(512, min(max_tile, self.max_tile_size))
        
        return tile_size
    
    def array_to_device(self, arr: np.ndarray) -> np.ndarray:
        """Move array to compute device (GPU if available)."""
        if self.device == 'cuda' and HAS_CUPY:
            return cp.asarray(arr)
        return arr
    
    def array_to_host(self, arr) -> np.ndarray:
        """Move array back to CPU/host memory."""
        if HAS_CUPY and isinstance(arr, cp.ndarray):
            return cp.asnumpy(arr)
        return arr
    
    def empty_on_device(self, shape, dtype=np.float32):
        """Create empty array on compute device."""
        if self.device == 'cuda' and HAS_CUPY:
            return cp.empty(shape, dtype=dtype)
        return np.empty(shape, dtype=dtype)
    
    def zeros_on_device(self, shape, dtype=np.float32):
        """Create zeros array on compute device."""
        if self.device == 'cuda' and HAS_CUPY:
            return cp.zeros(shape, dtype=dtype)
        return np.zeros(shape, dtype=dtype)
    
    def synchronize(self):
        """Synchronize device (for timing/profiling)."""
        if self.device == 'cuda' and HAS_CUPY:
            cp.cuda.Device(self.device_id).synchronize()
    
    def process_with_fallback(self, 
                             func, 
                             *args, 
                             **kwargs):
        """
        Execute function with automatic GPU->CPU fallback on OOM.
        
        Args:
            func: Function to execute
            *args, **kwargs: Arguments to function
            
        Returns:
            Function result
        """
        try:
            if self.device == 'cuda':
                return func(*args, device='cuda', **kwargs)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() or 'cuda' in str(e).lower():
                print(f"GPU OOM, falling back to CPU: {e}")
                # Clear cache
                if HAS_TORCH:
                    torch.cuda.empty_cache()
                if HAS_CUPY:
                    cp.get_default_memory_pool().free_all_blocks()
                # Retry on CPU
                return func(*args, device='cpu', **kwargs)
            raise
        
        # CPU path
        return func(*args, device='cpu', **kwargs)


class TiledProcessor:
    """
    Process large images in tiles to manage memory.
    
    Automatically handles:
    - Tile size optimization
    - Overlap for blending
    - Edge handling
    """
    
    def __init__(self, 
                 hardware: HardwareManager,
                 overlap: int = 64):
        """
        Initialize tiled processor.
        
        Args:
            hardware: HardwareManager instance
            overlap: Tile overlap in pixels (for blending)
        """
        self.hardware = hardware
        self.overlap = overlap
    
    def process_image(self,
                     image_shape: Tuple[int, int],
                     process_func,
                     output_shape: Optional[Tuple] = None,
                     num_channels: int = 3) -> np.ndarray:
        """
        Process image in tiles.
        
        Args:
            image_shape: (height, width) of input
            process_func: Function(tile_y, tile_x, tile_h, tile_w) -> tile_result
            output_shape: Optional output shape (defaults to input shape + channels)
            num_channels: Number of output channels
            
        Returns:
            Processed output array
        """
        h, w = image_shape[:2]
        
        # Determine optimal tile size
        tile_size = self.hardware.get_optimal_tile_size(
            (h, w), num_channels
        )
        
        # Setup output
        if output_shape is None:
            output_shape = (h, w, num_channels)
        
        output = np.zeros(output_shape, dtype=np.float32)
        weights = np.zeros((h, w), dtype=np.float32)
        
        # Process tiles
        tile_count = 0
        total_tiles = ((h + tile_size - 1) // tile_size) * \
                      ((w + tile_size - 1) // tile_size)
        
        for y in range(0, h, tile_size - self.overlap):
            for x in range(0, w, tile_size - self.overlap):
                # Compute tile bounds with clamping
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                tile_h = y_end - y
                tile_w = x_end - x
                
                # Process tile
                try:
                    tile_result = process_func(y, x, tile_h, tile_w)
                    
                    # Accumulate with weighting (feather edges)
                    weight = self._compute_tile_weight(tile_h, tile_w)
                    
                    output[y:y_end, x:x_end] += tile_result * weight[:, :, np.newaxis]
                    weights[y:y_end, x:x_end] += weight
                    
                    tile_count += 1
                    
                    if tile_count % 10 == 0:
                        print(f"  Processed {tile_count}/{total_tiles} tiles...")
                        
                except Exception as e:
                    print(f"Tile ({y}, {x}) failed: {e}")
                    continue
        
        # Normalize by weights
        weights = np.maximum(weights, 1e-8)
        for c in range(output_shape[2] if len(output_shape) > 2 else 1):
            if len(output_shape) > 2:
                output[:, :, c] /= weights
            else:
                output /= weights
        
        print(f"Completed {tile_count} tiles")
        
        return output
    
    def _compute_tile_weight(self, h: int, w: int) -> np.ndarray:
        """Compute blending weight for tile (feather edges)."""
        weight = np.ones((h, w), dtype=np.float32)
        
        # Feather overlap region
        fade = min(self.overlap // 2, 32)
        
        # Top edge
        weight[:fade, :] *= np.linspace(0, 1, fade)[:, np.newaxis]
        # Bottom edge
        weight[-fade:, :] *= np.linspace(1, 0, fade)[:, np.newaxis]
        # Left edge
        weight[:, :fade] *= np.linspace(0, 1, fade)[np.newaxis, :]
        # Right edge
        weight[:, -fade:] *= np.linspace(1, 0, fade)[np.newaxis, :]
        
        return weight


def get_optimal_num_workers() -> int:
    """Get optimal number of parallel workers."""
    return max(1, CPU_COUNT - 1)


# Global hardware manager (singleton)
_global_hardware: Optional[HardwareManager] = None

def get_hardware_manager(prefer_gpu: bool = True) -> HardwareManager:
    """Get or create global hardware manager."""
    global _global_hardware
    if _global_hardware is None:
        _global_hardware = HardwareManager(prefer_gpu=prefer_gpu)
    return _global_hardware
