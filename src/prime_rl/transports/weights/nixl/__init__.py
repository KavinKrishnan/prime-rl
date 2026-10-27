"""NIXL weight broadcasting and transport-independent conversion helpers."""

__all__ = ["NIXLWeightReceiver", "NIXLWeightSender"]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from prime_rl.transports.weights.nixl.nixl import NIXLWeightReceiver, NIXLWeightSender

    return {"NIXLWeightReceiver": NIXLWeightReceiver, "NIXLWeightSender": NIXLWeightSender}[name]
