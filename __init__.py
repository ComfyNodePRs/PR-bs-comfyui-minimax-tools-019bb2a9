# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Bone-Studio Minimax Tools: custom nodes that make MiniMax H3 comfortable in ComfyUI.

They plan legal sizes and lengths, write prompts in the official grammar, keep reference labels and
wiring in step, and add quality helpers, for H3 video and for H3-Image. They are meant to be combined with
ComfyUI's own MiniMax H3 nodes and Nekodificador's NKD nodes, not to replace them: nothing else is needed.
"""
from .bs_minimax_tools.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
