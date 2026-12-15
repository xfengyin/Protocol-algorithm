"""随机源注入契约"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = ["RandomSource"]


@runtime_checkable
class RandomSource(Protocol):
    """Network 与协议共用的最小随机源接口。"""

    def shuffle(self, x: Any) -> None:
        """原地打乱序列。"""
        ...

    def random(self) -> float:
        """返回 [0, 1) 内的随机浮点数。"""
        ...

    def uniform(self, low: float, high: float) -> float:
        """返回 [low, high) 内的随机浮点数。"""
        ...


class _GlobalRandomSource:
    """默认随机源：委托全局 np.random，保留历史全局副作用。"""

    def shuffle(self, x: Any) -> None:
        np.random.shuffle(x)

    def random(self) -> float:
        return float(np.random.random())

    def uniform(self, low: float, high: float) -> float:
        return float(np.random.uniform(low, high))
