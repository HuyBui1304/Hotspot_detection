"""Distribution-guided Mapper graph construction and hotspot detection."""

from .covers import GaussianMixtureCover, UniformCover
from .hotspots import Hotspot, detect_hotspots, node_attribute_means
from .mapper import MapperResult, build_mapper

__all__ = [
    "GaussianMixtureCover",
    "Hotspot",
    "MapperResult",
    "UniformCover",
    "build_mapper",
    "detect_hotspots",
    "node_attribute_means",
]

__version__ = "0.1.0"

