"""Local MuJoCo Sim-to-Sim deployment suite for SuperMimic x SUGAR (lazy imports -> zero eager torch/mujoco)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "G1_ISAACLAB_BFS_JOINT_NAMES",
    "SIM2SIM_TASK_SPECS",
    "Sim2SimTaskSpec",
    "build_mujoco_scene_xml",
    "resolve_task_spec",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import scene_builder as _sb

        return getattr(_sb, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
