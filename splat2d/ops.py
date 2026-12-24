"""PyTorch front end for the kernels.

The kernels are plain C functions in a shared library, called through ctypes with raw pointers.
That avoids building against PyTorch's own headers. PyTorch allocates all memory, so its caching
allocator makes the per-frame buffers nearly free.

Everything runs on CUDA's default stream, which is also PyTorch's, so work happens in order.
"""

import ctypes
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_longlong, c_void_p
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch

BUILD = Path(__file__).resolve().parent.parent / "build"
TILE = 16
SPLAT_FLOATS = 10
MAX_OPACITY = 0.999  # the backward pass divides by (1 - alpha)


@cache
def _library(device: str) -> ctypes.CDLL:
    path = BUILD / f"libsplat_{device}.so"
    if not path.exists():
        raise RuntimeError(f"{path} is missing. Run: make {device}")
    lib = ctypes.CDLL(str(path))
    p, i, q, f = c_void_p, c_int, c_longlong, c_float
    floats, ints = POINTER(c_float), POINTER(c_int)
    lib.splat_error.argtypes, lib.splat_error.restype = [i], c_char_p
    lib.splat_scratch.argtypes, lib.splat_scratch.restype = [i, i, i, i], q
    lib.splat_prepare.argtypes = [p, i, p]
    lib.splat_count.argtypes = [p, i, i, i, p, p, q, ints]
    lib.splat_bin.argtypes = [p, i, i, i, p, i, p, p, p, p, q, ints]
    lib.splat_render.argtypes = [p, p, p, i, i, floats, f, p]
    lib.splat_render_naive.argtypes = [p, i, i, i, floats, p]
    lib.splat_backward.argtypes = [p, p, p, i, i, floats, f, p, i, p]
    return lib


def available(device: str) -> bool:
    return (BUILD / f"libsplat_{device}.so").exists() and (device == "cpu" or torch.cuda.is_available())


def _call(lib: ctypes.CDLL, name: str, *args) -> None:
    code = getattr(lib, name)(*args)
    if code:
        raise RuntimeError(f"{name}: {lib.splat_error(code).decode()}")


class Bins(NamedTuple):
    splats: torch.Tensor  # (N, 10) precomputed per-Gaussian values
    ids: torch.Tensor  # (pairs,) Gaussian of every (tile, Gaussian) pair, by tile, then front to back
    offsets: torch.Tensor  # (tiles + 1,) where each tile starts in ids


def _prepare(params: torch.Tensor) -> tuple[ctypes.CDLL, torch.Tensor]:
    if params.dtype != torch.float32 or params.ndim != 2 or params.shape[1] != 9:
        raise ValueError(f"params must be a float32 tensor of shape (N, 9), not {params.dtype} {tuple(params.shape)}")
    lib = _library(params.device.type)
    params = params.detach().contiguous()
    splats = params.new_empty(len(params), SPLAT_FLOATS)
    _call(lib, "splat_prepare", params.data_ptr(), len(params), splats.data_ptr())
    return lib, splats


def bin_tiles(params: torch.Tensor, width: int, height: int) -> Bins:
    """Find which Gaussians touch which tile."""
    lib, splats = _prepare(params)
    n, device = len(params), params.device
    n_tiles = -(-width // TILE) * -(-height // TILE)

    def ints(size):
        return torch.empty(size, dtype=torch.int32, device=device)

    offsets = ints(n_tiles + 1)
    pairs, half = c_int(), c_int()
    if n:
        first = ints(n + 1)
        scratch = torch.empty(max(1, lib.splat_scratch(n, 0, width, height)), dtype=torch.uint8, device=device)
        _call(
            lib,
            "splat_count",
            splats.data_ptr(),
            n,
            width,
            height,
            first.data_ptr(),
            scratch.data_ptr(),
            scratch.numel(),
            byref(pairs),
        )
    if not pairs.value:
        return Bins(splats, ints(0), offsets.zero_())
    m = pairs.value
    tiles, ids = ints(2 * m), ints(2 * m)
    scratch = torch.empty(max(1, lib.splat_scratch(n, m, width, height)), dtype=torch.uint8, device=device)
    _call(
        lib, "splat_bin", splats.data_ptr(), n, width, height, first.data_ptr(), m, tiles.data_ptr(), ids.data_ptr(),
        offsets.data_ptr(), scratch.data_ptr(), scratch.numel(), byref(half),
    )  # fmt: skip
    return Bins(splats, ids[half.value * m :][:m], offsets)


class _Render(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params, width, height, background, min_light, warp_sum):
        lib, bins = _library(params.device.type), bin_tiles(params, width, height)
        image = params.new_empty(height, width, 3)
        background = (c_float * 3)(*background)
        _call(
            lib, "splat_render", bins.splats.data_ptr(), bins.ids.data_ptr(), bins.offsets.data_ptr(), width, height,
            background, min_light, image.data_ptr(),
        )  # fmt: skip
        ctx.bins, ctx.args = bins, (width, height, background, min_light, warp_sum)
        return image

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, image_grad):
        bins, (width, height, background, min_light, warp_sum) = ctx.bins, ctx.args
        lib, image_grad = _library(image_grad.device.type), image_grad.contiguous()
        grad = image_grad.new_zeros(len(bins.splats), 9)
        _call(
            lib, "splat_backward", bins.splats.data_ptr(), bins.ids.data_ptr(), bins.offsets.data_ptr(), width, height,
            background, min_light, image_grad.data_ptr(), int(warp_sum), grad.data_ptr(),
        )  # fmt: skip
        return grad, None, None, None, None, None


def render(params, width, height, background=(0.0, 0.0, 0.0), min_light=1e-4, warp_sum=True) -> torch.Tensor:
    """Render Gaussians, front to back in index order. Differentiable in `params`.

    params (N, 9): mx, my, log_sx, log_sy, theta, r, g, b, opacity; positions and sizes in pixels.
    A pixel stops once less than `min_light` of the background would show through it.
    Opacity must stay at or below MAX_OPACITY. Returns (height, width, 3).
    """
    return _Render.apply(params, width, height, tuple(background), min_light, warp_sum)


def render_naive(params, width, height, background=(0.0, 0.0, 0.0)) -> torch.Tensor:
    """Every pixel visits every Gaussian. Only here to compare against; not differentiable."""
    lib, splats = _prepare(params)
    image = splats.new_empty(height, width, 3)
    _call(lib, "splat_render_naive", splats.data_ptr(), len(params), width, height, (c_float * 3)(*background), image.data_ptr())
    return image
