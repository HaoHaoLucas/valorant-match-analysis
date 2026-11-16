"""Copy between NumPy 2 and PyTorch when the C-API interop is broken.

Torch 2.1.x (built on NumPy 1) raises ``Numpy is not available`` on
``from_numpy`` / ``tensor.numpy()`` under NumPy 2. This module copies via
raw bytes so GPU training still works.
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

_TORCH = None
_TORCH_IMPORT_ERROR: BaseException | None = None


def torch_module():
    """Import torch once. Returns None if the package is missing."""
    global _TORCH, _TORCH_IMPORT_ERROR
    if _TORCH is not None:
        return _TORCH
    if _TORCH_IMPORT_ERROR is not None:
        return None
    try:
        import torch as _torch

        _TORCH = _torch
        return _TORCH
    except ImportError as exc:
        _TORCH_IMPORT_ERROR = exc
        return None


def _torch_dtype(torch: Any, dtype: np.dtype):
    mapping = {
        np.dtype(np.float32): torch.float32,
        np.dtype(np.float64): torch.float64,
        np.dtype(np.int64): torch.int64,
        np.dtype(np.int32): torch.int32,
        np.dtype(np.int16): torch.int16,
        np.dtype(np.uint8): torch.uint8,
        np.dtype(np.bool_): torch.bool,
    }
    if dtype not in mapping:
        raise TypeError(f"unsupported numpy dtype {dtype}")
    return mapping[dtype]


def _numpy_dtype(torch: Any, dtype) -> np.dtype:
    mapping = {
        torch.float32: np.float32,
        torch.float64: np.float64,
        torch.int64: np.int64,
        torch.int32: np.int32,
        torch.int16: np.int16,
        torch.uint8: np.uint8,
        torch.bool: np.bool_,
        torch.float16: np.float16,
    }
    if dtype not in mapping:
        raise TypeError(f"unsupported torch dtype {dtype}")
    return np.dtype(mapping[dtype])


def numpy_to_torch(arr: np.ndarray, device=None, dtype=None):
    """``ndarray`` → tensor without ``torch.from_numpy``."""
    torch = torch_module()
    if torch is None:
        raise ImportError("PyTorch is not installed")
    arr = np.ascontiguousarray(arr)
    td = dtype if dtype is not None else _torch_dtype(torch, arr.dtype)
    if arr.size == 0:
        t = torch.empty(arr.shape, dtype=td)
        return t.to(device) if device is not None else t
    buf = bytearray(arr.tobytes())
    t = torch.frombuffer(buf, dtype=td).clone().reshape(arr.shape)
    if device is not None:
        t = t.to(device, non_blocking=bool(getattr(device, "type", device) == "cuda"))
    return t


def torch_to_numpy(tensor, dtype: np.dtype | None = None) -> np.ndarray:
    """Tensor → ``ndarray`` without ``tensor.numpy()``."""
    torch = torch_module()
    if torch is None:
        raise ImportError("PyTorch is not installed")
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    shape = tuple(t.shape)
    if t.numel() == 0:
        np_dtype = dtype or _numpy_dtype(torch, t.dtype)
        return np.zeros(shape, dtype=np_dtype)
    n_bytes = int(t.numel() * t.element_size())
    raw = (ctypes.c_char * n_bytes).from_address(int(t.data_ptr()))
    np_dtype = _numpy_dtype(torch, t.dtype)
    out = np.frombuffer(bytes(raw), dtype=np_dtype).reshape(shape).copy()
    if dtype is not None and out.dtype != dtype:
        out = out.astype(dtype, copy=False)
    return out


__all__ = ["numpy_to_torch", "torch_module", "torch_to_numpy"]
