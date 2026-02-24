from pathlib import Path
import sys


_VENDOR_ROOT = Path(__file__).resolve().parents[1] / "vendor"

_VENDOR_PATHS = [
    _VENDOR_ROOT / "tensordict",
    _VENDOR_ROOT / "rl",
]

for vendor_path in reversed(_VENDOR_PATHS):
    if vendor_path.exists() and str(vendor_path) not in sys.path:
        sys.path.insert(0, str(vendor_path))
