"""png2ppt：把图片宣传页重建为可编辑 PPTX。"""
from ._version import __version__
from .spec import build_deck, load_spec

__all__ = ["build_deck", "load_spec", "__version__"]
