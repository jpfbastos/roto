# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Central place task registration (all robots share the ``Place`` gym id)."""

import os

import gymnasium as gym

from . import agents
from .place import (
    PlaceCfg,
    PlaceShadowEnv,
    PlaceShadowLiteCfg,
    PlaceShadowLiteEnv,
)

_AGENTS_DIR = os.path.dirname(agents.__file__)

_SHADOW_VARIANT_FILES = {
    "default_cfg": "default.yaml",
    "rl_only_pt": "rl_only_pt.yaml",
}


def _variant_paths(robot_subdir: str, variant_files: dict[str, str]) -> dict[str, str]:
    base = os.path.join(_AGENTS_DIR, robot_subdir)
    return {key: os.path.join(base, filename) for key, filename in variant_files.items()}


def place_make_env(cfg, render_mode: str | None = None, **kwargs):
    """Instantiate the correct env class from the config type (set from ``--robot`` in training scripts)."""
    reg_keys = set(_SHADOW_VARIANT_FILES) | {"env_cfg_entry_point"}
    for k in reg_keys:
        kwargs.pop(k, None)
    if isinstance(cfg, PlaceShadowLiteCfg):
        return PlaceShadowLiteEnv(cfg=cfg, render_mode=render_mode, **kwargs)
    return PlaceShadowEnv(cfg=cfg, render_mode=render_mode, **kwargs)


# Default registry kwargs use Shadow paths; training scripts load Orca/Allegro via ``register_hand_task_to_hydra``.
gym.register(
    id="Place",
    entry_point=place_make_env,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": PlaceCfg,
        **_variant_paths("shadow", _SHADOW_VARIANT_FILES),
    },
)
