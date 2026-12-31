import importlib
import sys

from .point_rl import *  # noqa: F401,F403
from .point_rl import __all__ as _core_all

for _submodule in ("adapters", "algorithms", "config", "modules", "runner", "spec", "storage", "utils"):
    sys.modules[f"{__name__}.{_submodule}"] = importlib.import_module(f".point_rl.{_submodule}", __name__)

__all__ = list(_core_all)
