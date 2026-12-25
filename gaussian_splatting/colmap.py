"""Read a scene in COLMAP's binary format: photos, camera poses and a rough point cloud."""

import struct
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from .ops import Camera
from .reference import rotations


class View(NamedTuple):
    name: str
    camera: Camera
    photo: torch.Tensor  # (H, W, 3) uint8


def read_cameras(path: Path) -> dict[int, tuple]:
    """id -> width, height, fx, fy, cx, cy. Only pinhole cameras, which undistorted photos have."""
    data, at, cameras = path.read_bytes(), 8, {}
    for _ in range(struct.unpack_from("<Q", data)[0]):
        number, model, width, height = struct.unpack_from("<iiQQ", data, at)
        at += 24
        if model == 0:  # SIMPLE_PINHOLE
            f, cx, cy = struct.unpack_from("<3d", data, at)
            at, intrinsics = at + 24, (f, f, cx, cy)
        elif model == 1:  # PINHOLE
            at, intrinsics = at + 32, struct.unpack_from("<4d", data, at)
        else:
            raise ValueError("only undistorted pinhole cameras are supported; run COLMAP's image_undistorter first")
        cameras[number] = (width, height, *intrinsics)
    return cameras


def read_poses(path: Path) -> list[tuple]:
    """(name, camera id, quaternion, translation) for every photo, by name."""
    data, at, poses = path.read_bytes(), 8, []
    for _ in range(struct.unpack_from("<Q", data)[0]):
        _, *q, tx, ty, tz, camera = struct.unpack_from("<i7di", data, at)
        at += 64
        end = data.index(b"\0", at)
        name = data[at:end].decode()
        points = struct.unpack_from("<Q", data, end + 1)[0]
        at = end + 9 + 24 * points
        poses.append((name, camera, q, (tx, ty, tz)))
    return sorted(poses)


def read_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions (N, 3) and colours (N, 3) in 0..1."""
    data, at, xyz, rgb = path.read_bytes(), 8, [], []
    for _ in range(struct.unpack_from("<Q", data)[0]):
        _, x, y, z, r, g, b, _, track = struct.unpack_from("<Q3d3BdQ", data, at)
        at += 51 + 8 * track
        xyz.append((x, y, z))
        rgb.append((r, g, b))
    return np.array(xyz, np.float32), np.array(rgb, np.float32) / 255


def load_scene(folder: Path, images: str = "images_4") -> tuple[list[View], torch.Tensor, torch.Tensor]:
    """All views, then the point cloud's positions and colours."""
    sparse = folder / "sparse" / "0"
    cameras, views = read_cameras(sparse / "cameras.bin"), []
    for name, number, quaternion, translation in read_poses(sparse / "images.bin"):
        photo = torch.from_numpy(np.array(Image.open(folder / images / name).convert("RGB")))
        height, width = photo.shape[:2]
        w, h, fx, fy, cx, cy = cameras[number]
        sx, sy = width / w, height / h  # the photos may be smaller than the ones COLMAP saw
        rotation = rotations(torch.tensor([quaternion], dtype=torch.float64))[0].float()
        camera = Camera(rotation, torch.tensor(translation).float(), fx * sx, fy * sy, cx * sx, cy * sy, width, height)
        views.append(View(name, camera, photo))
    return views, *(torch.from_numpy(a) for a in read_points(sparse / "points3D.bin"))
