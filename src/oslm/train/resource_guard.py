from __future__ import annotations

from dataclasses import dataclass

import psutil


@dataclass
class ResourceStatus:
    rss_gb: float
    available_gb: float
    exceeds_cap: bool
    low_available: bool


class ResourceGuard:
    def __init__(self, memory_cap_gb: float, reserve_for_system_gb: float, safety_buffer_gb: float = 0.5) -> None:
        self.memory_cap_gb = memory_cap_gb
        self.reserve_for_system_gb = reserve_for_system_gb
        self.safety_buffer_gb = safety_buffer_gb

    def snapshot(self) -> ResourceStatus:
        proc = psutil.Process()
        vm = psutil.virtual_memory()
        rss_gb = proc.memory_info().rss / (1024**3)
        available_gb = vm.available / (1024**3)

        exceeds_cap = rss_gb > self.memory_cap_gb
        low_available = available_gb < (self.reserve_for_system_gb + self.safety_buffer_gb)
        return ResourceStatus(
            rss_gb=rss_gb,
            available_gb=available_gb,
            exceeds_cap=exceeds_cap,
            low_available=low_available,
        )

    def should_throttle(self) -> bool:
        status = self.snapshot()
        return status.exceeds_cap or status.low_available
