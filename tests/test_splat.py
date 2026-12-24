"""Every test runs on the CPU build, and again on the GPU if there is one."""

import pytest
import torch

from splat2d import MAX_OPACITY, available, bin_tiles, render, render_naive, render_reference

DEVICES = [d for d in ("cpu", "cuda") if available(d)]
pytestmark = pytest.mark.parametrize("device", DEVICES)
W, H = 70, 45  # not a multiple of the tile size
BACKGROUND = (0.2, 0.5, 0.9)


def scene(n, seed=0, max_opacity=0.95, sizes=(1.0, 12.0)):
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(n, 9, generator=g)
    p = torch.empty(n, 9)
    p[:, 0], p[:, 1] = r[:, 0] * (W + 20) - 10, r[:, 1] * (H + 20) - 10  # some lie off the screen
    p[:, 2:4] = (sizes[0] + (sizes[1] - sizes[0]) * r[:, 2:4]).log()
    p[:, 4] = r[:, 4] * 6.28
    p[:, 5:8] = r[:, 5:8]
    p[:, 8] = 0.05 + (max_opacity - 0.05) * r[:, 8]
    return p


def test_one_gaussian_by_hand(device):
    # Centred on the middle of pixel (20, 10), sx = 4, sy = 2, white, opacity 0.5.
    p = torch.tensor([[20.5, 10.5, 4.0, 2.0, 0, 1, 1, 1, 0.5]])
    p[:, 2:4] = p[:, 2:4].log()
    image = render(p.to(device), W, H).cpu()[..., 0]
    e = torch.tensor(1.0).exp()
    assert image[10, 20] == pytest.approx(0.5)
    assert image[10, 24] == pytest.approx(0.5 * e**-0.5)  # one sigma along x
    assert image[12, 20] == pytest.approx(0.5 * e**-0.5)  # one sigma along y
    assert image[10, 33] == 0  # past three sigma


def test_index_order_is_depth_order(device):
    p = torch.tensor([[20.5, 10.5, 1.0, 1.0, 0, 1, 0, 0, 0.9], [20.5, 10.5, 1.0, 1.0, 0, 0, 1, 0, 0.9]], device=device)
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
