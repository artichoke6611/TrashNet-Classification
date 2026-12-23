"""Base 的兼容入口。

C 的 Base 已由 ``03_代码/model.py`` 的 ``TrashNetCNN`` 实现并有回归测试；
这里只做同名转发，不复制结构，避免出现两份可能不一致的 Base 定义。
"""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from model import TrashNetCNN

BaseCNN = TrashNetCNN

__all__ = ["BaseCNN", "TrashNetCNN"]
