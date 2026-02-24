from __future__ import annotations

import json
import platform
import sys

import psutil
import torch


def run_preflight() -> dict:
    vm = psutil.virtual_memory()
    total_gb = vm.total / (1024**3)

    mps_ok = bool(torch.backends.mps.is_available())
    if mps_ok:
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    warnings: list[str] = []
    if total_gb < 8.0:
        warnings.append("RAM below 8GB may be insufficient for target profile")
    if not mps_ok and platform.machine().lower() == "arm64":
        warnings.append("MPS unavailable on Apple Silicon; CPU fallback required")

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": device,
        "mps_available": mps_ok,
        "ram_total_gb": round(total_gb, 2),
        "warnings": warnings,
    }


def main() -> None:
    print(json.dumps(run_preflight(), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
