from typing import Protocol


class PhysicalModel(Protocol):
    def estimate_us(self, features: dict, hardware: dict) -> float: ...
