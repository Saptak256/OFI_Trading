"""Wrapper module exposing the local cv implementation as hft_ofi.models.cv."""

from cv import WalkForwardSplit, walk_forward_splits

__all__ = ["WalkForwardSplit", "walk_forward_splits"]
