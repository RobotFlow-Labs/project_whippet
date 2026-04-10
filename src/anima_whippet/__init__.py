"""ANIMA WHIPPET package."""

from .config import WhippetConfig, load_config
from .device import DeviceInfo, get_device_info, resolve_backend
from .version import __version__

__all__ = [
    "__version__",
    "DeviceInfo",
    "WhippetConfig",
    "get_device_info",
    "load_config",
    "resolve_backend",
]
