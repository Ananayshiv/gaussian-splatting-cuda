"""Every test runs on the CPU build, and again on the GPU if there is one."""

import struct

import pytest
import torch

from gaussian_splatting import (
    MAX_OPACITY,
    Camera,
    available,
    bin_tiles,
    colmap,
    project,
    project_reference,
    render,
    render_3d,
    render_naive,
    render_reference,
)  # fmt: skip
from gaussian_splatting.colmap import View
from gaussian_splatting.train import Scene, evaluate, train

DEVICES = [d for d in ("cpu", "cuda") if available(d)]
pytestmark = pytest.mark.parametrize("device", DEVICES)
W, H = 70, 45  # not a multiple of the tile size
BACKGROUND = (0.2, 0.5, 0.9)


def scene(n, seed=0, max_opacity=0.95, sizes=(1.0, 12.0)):
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(n, 9, generator=g)
    p = torch.empty(n, 9)
    p[:, 0], p[:, 1] = r[:, 0] * (W + 20) - 10, r[:, 1] * (H + 20) - 10  # some lie off the screen
    a, b = (sizes[0] + (sizes[1] - sizes[0]) * r[:, 2:4]).square().unbind(1)
    c, s = (r[:, 4] * 6.28).cos(), (r[:, 4] * 6.28).sin()
    p[:, 2], p[:, 3], p[:, 4] = c * c * a + s * s * b, c * s * (a - b), s * s * a + c * c * b
    p[:, 5:8] = r[:, 5:8]
    p[:, 8] = 0.05 + (max_opacity - 0.05) * r[:, 8]
    return p


def test_one_gaussian_by_hand(device):
    # Centred on the middle of pixel (20, 10), sx = 4, sy = 2, white, opacity 0.5.
    p = torch.tensor([[20.5, 10.5, 16.0, 0, 4.0, 1, 1, 1, 0.5]])
    image = render(p.to(device), W, H).cpu()[..., 0]
    e = torch.tensor(1.0).exp()
    assert image[10, 20] == pytest.approx(0.5)
    assert image[10, 24] == pytest.approx(0.5 * e**-0.5)  # one sigma along x
    assert image[12, 20] == pytest.approx(0.5 * e**-0.5)  # one sigma along y
    assert image[10, 33] == 0  # past three sigma


def test_index_order_is_depth_order(device):
    p = torch.tensor([[20.5, 10.5, 7.4, 0, 7.4, 1, 0, 0, 0.9], [20.5, 10.5, 7.4, 0, 7.4, 0, 1, 0, 0.9]], device=device)
    assert render(p, W, H)[10, 20].tolist() == pytest.approx([0.9, 0.09, 0])
    assert render(p.flip(0), W, H)[10, 20].tolist() == pytest.approx([0.09, 0.9, 0])


@pytest.mark.parametrize("n", [1, 40, 300])
def test_image_matches_reference(device, n):
    p = scene(n)
    expected = render_reference(p.double(), W, H, BACKGROUND).float()
    torch.testing.assert_close(render(p.to(device), W, H, BACKGROUND, min_light=0).cpu(), expected, atol=2e-5, rtol=0)
    torch.testing.assert_close(render_naive(p.to(device), W, H, BACKGROUND).cpu(), expected, atol=2e-5, rtol=0)


@pytest.mark.parametrize("n", [1, 40, 300])
@pytest.mark.parametrize("warp_sum", [False, True])
def test_gradient_matches_autograd(device, n, warp_sum):
    p = scene(n)
    weight = torch.randn(H, W, 3, generator=torch.Generator().manual_seed(1))
    ours = p.clone().to(device).requires_grad_()
    (render(ours, W, H, BACKGROUND, min_light=0, warp_sum=warp_sum) * weight.to(device)).sum().backward()
    theirs = p.double().requires_grad_()
    (render_reference(theirs, W, H, BACKGROUND) * weight).sum().backward()
    # Compare each of the nine parameters on its own scale.
    for i in range(9):
        a, b = ours.grad[:, i].cpu().double(), theirs.grad[:, i]
        assert (a - b).abs().max() <= 1e-3 * b.abs().max() + 1e-6, f"parameter {i}"


def test_nearly_opaque_gaussians_keep_accurate_gradients(device):
    p = scene(60, max_opacity=0.95)
    p[:, 8] = MAX_OPACITY
    ours, theirs = p.clone().to(device).requires_grad_(), p.double().requires_grad_()
    render(ours, W, H, BACKGROUND, min_light=0).square().sum().backward()
    render_reference(theirs, W, H, BACKGROUND).square().sum().backward()
    assert torch.isfinite(ours.grad).all()
    error = (ours.grad.cpu().double() - theirs.grad).norm() / theirs.grad.norm()
    assert error < 0.01


def test_stopping_early_changes_little(device):
    p = scene(400, max_opacity=MAX_OPACITY).to(device)
    assert (render(p, W, H, min_light=1e-4) - render(p, W, H, min_light=0)).abs().max() < 2e-4


def test_tiles_list_exactly_the_gaussians_that_touch_them(device):
    p = scene(120)
    bins = bin_tiles(p.to(device), W, H)
    ids, offsets = bins.ids.cpu(), bins.offsets.cpu()
    across, down = -(-W // 16), -(-H // 16)
    assert len(offsets) == across * down + 1 and offsets[0] == 0 and offsets[-1] == len(ids)
    one_each = p.clone()
    one_each[:, 5:] = 1
    for t in range(across * down):
        listed = ids[offsets[t] : offsets[t + 1]]
        assert (listed.diff() > 0).all()  # depth order, no repeats
        y, x = t // across * 16, t % across * 16
        for i in range(len(p)):
            if render_reference(one_each[i : i + 1], W, H)[y : y + 16, x : x + 16].any():
                assert i in listed


def test_empty_and_invisible_scenes(device):
    p = scene(5)
    p[:, 0] = -500
    p[4] = float("nan")
    for q in (p[:0], p):
        q = q.to(device).requires_grad_()
        image = render(q, W, H, BACKGROUND)
        assert torch.allclose(image, torch.tensor(BACKGROUND, device=device))
        image.sum().backward()
        assert not q.grad.any()


def test_wrong_input_is_refused(device):
    with pytest.raises(ValueError, match="N, 9"):
        render(torch.zeros(3, 8, device=device), W, H)
    with pytest.raises(ValueError, match="float32"):
        render(torch.zeros(3, 9, device=device).double(), W, H)


# ---------- 3D ----------


def camera(width=W, height=H, seed=3):
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(seed)))
    return Camera(q * q.det().sign(), torch.tensor([0.1, -0.2, 4.0]), 60.0, 55.0, 34.0, 23.0, width, height)


def shapes_3d(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    position, log_size = torch.randn(n, 3, generator=g) * 0.6, torch.rand(n, 3, generator=g) * 2 - 3.5
    return torch.cat([position, log_size, torch.randn(n, 4, generator=g)], 1)


def test_projection_and_its_gradient_match_autograd(device):
    x, cam = shapes_3d(200), camera()
    weight = torch.randn(200, 5, generator=torch.Generator().manual_seed(1))
    ours, theirs = x.clone().to(device).requires_grad_(), x.double().requires_grad_()
    flat, _ = project(ours, cam)
    expected = project_reference(theirs, cam)
    torch.testing.assert_close(flat.detach().cpu(), expected.detach().float(), atol=1e-3, rtol=1e-4)
    (flat * weight.to(device)).sum().backward()
    (expected * weight).sum().backward()
    for i in range(10):
        a, b = ours.grad[:, i].cpu().double(), theirs.grad[:, i]
        assert (a - b).abs().max() <= 1e-3 * b.abs().max(), f"number {i}"


def test_nearer_gaussians_cover_farther_ones(device):
    cam = Camera(torch.eye(3), torch.zeros(3), 50.0, 50.0, 35.0, 22.5, W, H)
    ball = [-1.0, -1.0, -1.0, 1, 0, 0, 0]
    x = torch.tensor([[0, 0, 6.0, *ball], [0, 0, 3.0, *ball]], device=device)  # the far one is listed first
    image = render_3d(x, torch.eye(3, device=device)[:2], torch.full((2, 1), 0.9, device=device), cam)
    assert image[22, 34, 1] > 0.8 > 0.2 > image[22, 34, 0] > 0


def test_gaussians_behind_the_camera_do_nothing(device):
    cam = Camera(torch.eye(3), torch.zeros(3), 50.0, 50.0, 35.0, 22.5, W, H)
    x = torch.tensor([[0, 0, -3.0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0.0, 0, 0, 0, 1, 0, 0, 0]], device=device).requires_grad_()
    image = render_3d(x, torch.ones(2, 3, device=device), torch.full((2, 1), 0.9, device=device), cam)
    image.sum().backward()
    assert not image.any() and not x.grad.any()


def test_whole_3d_gradient_matches_autograd(device):
    x, cam = shapes_3d(60), camera()
    g = torch.Generator().manual_seed(2)
    colours, opacities = torch.rand(60, 3, generator=g), 0.1 + 0.8 * torch.rand(60, 1, generator=g)
    weight = torch.randn(H, W, 3, generator=g)
    ours = [t.clone().to(device).requires_grad_() for t in (x, colours, opacities)]
    theirs = [t.double().requires_grad_() for t in (x, colours, opacities)]
    (render_3d(*ours, cam) * weight.to(device)).sum().backward()
    depth = (theirs[0][:, :3] @ cam.rotation.double().T)[:, 2]
    params = torch.cat([project_reference(theirs[0], cam), theirs[1], theirs[2]], 1)[depth.argsort()]
    (render_reference(params, W, H) * weight).sum().backward()
    for a, b in zip(ours, theirs):
        assert (a.grad.cpu() - b.grad).abs().max() <= 3e-3 * b.grad.abs().max()


def test_training_rebuilds_a_scene_from_photos(device):
    """Photograph known Gaussians from all sides, then recover them from a rough start, adding detail on the way."""
    g = torch.Generator().manual_seed(0)
    truth = shapes_3d(60, seed=5).to(device)
    colours, opacities = torch.rand(60, 3, generator=g).to(device), torch.full((60, 1), 0.9, device=device)
    views = []
    for i in range(12):
        a = torch.tensor(i * 2 * torch.pi / 12)
        rotation = torch.tensor([[a.cos(), 0, a.sin()], [0, 1, 0], [-a.sin(), 0, a.cos()]])
        cam = Camera(rotation, torch.tensor([0, 0, 4.0]), 60.0, 60.0, 35.0, 22.5, W, H)
        views.append(View(str(i), cam, (render_3d(truth, colours, opacities, cam).clamp(0, 1) * 255).round().byte().cpu()))
    # A rough, incomplete point cloud, as COLMAP would give.
    scene = Scene(truth[:40, :3].cpu() + 0.05 * torch.randn(40, 3, generator=g), torch.full((40, 3), 0.5), device)
    before = evaluate(scene, views[::4])["psnr"]
    train(scene, [v for i, v in enumerate(views) if i % 4], steps=3000, limit=150)
    assert evaluate(scene, views[::4])["psnr"] > before + 8  # on views it was not trained on
    assert 40 < len(scene) <= 150
    assert all(len(t) == len(scene) for group in (scene.p, scene.mean, scene.square) for t in group.values())


def test_reading_colmap_files(device, tmp_path):
    (tmp_path / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 7, 1, 800, 600, 500, 510, 400, 300))
    pose = struct.pack("<i7di", 3, 1, 0, 0, 0, 0.1, 0.2, 0.3, 7)
    entries = [pose + name + b"\0" + struct.pack("<Q", 2) + bytes(48) for name in (b"b.jpg", b"a.jpg")]
    (tmp_path / "images.bin").write_bytes(struct.pack("<Q", 2) + b"".join(entries))
    point = struct.pack("<Q3d3BdQ", 1, 1, 2, 3, 255, 0, 51, 0.5, 3) + bytes(24)
    (tmp_path / "points3D.bin").write_bytes(struct.pack("<Q", 2) + point * 2)
    assert colmap.read_cameras(tmp_path / "cameras.bin") == {7: (800, 600, 500, 510, 400, 300)}
    poses = colmap.read_poses(tmp_path / "images.bin")
    assert [p[0] for p in poses] == ["a.jpg", "b.jpg"] and poses[0][3] == (0.1, 0.2, 0.3)
    xyz, rgb = colmap.read_points(tmp_path / "points3D.bin")
    assert xyz.tolist() == [[1, 2, 3]] * 2 and rgb[1].tolist() == pytest.approx([1, 0, 0.2])
