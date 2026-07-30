"""Protocol 4 distributed operators and Protocol 5 lifecycle entrypoints."""

from .distributed_engine import DistributedEngine

__all__ = ["DistributedEngine", "Protocol5Engine"]


def __getattr__(name: str):
    if name == "Protocol5Engine":
        from .protocol5_engine import Protocol5Engine

        return Protocol5Engine
    raise AttributeError(name)
