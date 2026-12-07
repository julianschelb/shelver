"""Helpers of the research drivers, run in the environment of an out-of-process method.

The drivers import ``hmc.devscore`` (dev hF1 with a tuned threshold) as in the research repository.
Without a visible GPU, the CUDA-only bookkeeping calls of the drivers become no-ops, so that they can
also run on a CPU.
"""
try:
    import torch

    if not torch.cuda.is_available():
        for _name in ("synchronize", "reset_peak_memory_stats", "empty_cache"):
            setattr(torch.cuda, _name, lambda *a, **k: None)
        for _name in ("max_memory_allocated", "max_memory_reserved"):
            setattr(torch.cuda, _name, lambda *a, **k: 0)
        torch.cuda.current_device = lambda: 0
except ImportError:  # pragma: no cover - every driver environment has torch
    pass
