# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Lets a node show some of its text outputs on the node itself (web/bs_h3_show_text.js draws them)."""
from __future__ import annotations


def attach(cls, outputs, output_node: bool = False):
    """Wrap the node's function so the named outputs are also sent to the UI as text.

    The original method stays available under its own name (and as cls.IMPL), so code and tests can keep
    calling it and getting a plain tuple.
    """
    impl = cls.FUNCTION
    indexes = [cls.RETURN_NAMES.index(name) for name in outputs]

    def bs_run(self, **kwargs):
        result = getattr(self, impl)(**kwargs)
        texts = [str(result[i]) for i in indexes if result[i] not in (None, "")]
        return {"ui": {"text": texts}, "result": result}

    cls.IMPL = impl
    cls.bs_run = bs_run
    cls.FUNCTION = "bs_run"
    cls.SHOWS = tuple(outputs)
    if output_node:
        cls.OUTPUT_NODE = True
    return cls
