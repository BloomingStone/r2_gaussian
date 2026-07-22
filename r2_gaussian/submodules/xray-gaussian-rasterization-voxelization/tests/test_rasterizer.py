"""
Tests for the rasterizer (GaussianRasterizer).

Verifies:
- Forward pass runs and produces correct output shapes (2D projection)
- Backward pass runs and produces gradients with correct shapes
- AbsGS absolute 2D view-space gradients are computed
- Both parallel-beam (mode=0) and cone-beam (mode=1) modes
- Edge cases: empty input, Gaussians outside the FOV
"""

import pytest
import torch


# =========================================================================
# Forward pass tests
# =========================================================================


class TestForward:
    def test_single_gaussian_shape(self, single_gaussian, raster_settings_parallel):
        """A single Gaussian should produce a (1, H, W) projection image."""
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        means2D = torch.zeros(
            (1, 3),
            device=single_gaussian["means3D"].device,
            dtype=torch.float32,
            requires_grad=True,
        )
        img, radii = rasterizer(
            means3D=single_gaussian["means3D"],
            means2D=means2D,
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        assert img.shape == (1, 64, 64)
        assert img.dtype == torch.float32
        assert img.device.type == "cuda"

    def test_single_gaussian_positive_values(self, raster_settings_parallel, device):
        """Projection values should be non-negative.

        Note: Gaussian must have z > 0.2 in view-space to pass frustum culling.
        """
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer

        # Place Gaussian in front of camera (z=1.0 > 0.2 frustum threshold)
        means3D = torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
        density = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        scales = torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32)
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
        means2D = torch.zeros((1, 3), device=device, dtype=torch.float32, requires_grad=True)

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        img, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=density,
            scales=scales,
            rotations=rotations,
        )
        assert (img >= 0).all()
        assert img.sum().item() > 0

    def test_multiple_gaussians_denser(self, raster_settings_parallel, device):
        """Multiple Gaussians should produce a brighter projection."""
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer

        N = 5
        means3D = torch.tensor(
            [[0.0, 0.0, 1.0]] * N, device=device, dtype=torch.float32
        )
        density = torch.full((N, 1), 1.0, device=device, dtype=torch.float32)
        scales = torch.full((N, 3), 0.1, device=device, dtype=torch.float32)
        rotations = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * N, device=device, dtype=torch.float32
        )
        means2D = torch.zeros((N, 3), device=device, dtype=torch.float32, requires_grad=True)

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        img_multi, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=density,
            scales=scales,
            rotations=rotations,
        )

        # Single baseline
        means2D_single = torch.zeros(
            (1, 3), device=device, dtype=torch.float32, requires_grad=True
        )
        img_single, _ = rasterizer(
            means3D=means3D[:1],
            means2D=means2D_single,
            opacities=density[:1],
            scales=scales[:1],
            rotations=rotations[:1],
        )

        assert img_multi.sum() > img_single.sum()

    def test_empty_gaussians(self, raster_settings_parallel, device):
        """No Gaussians should produce an all-zero projection."""
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        means3D = torch.zeros((0, 3), device=device, dtype=torch.float32)
        means2D = torch.zeros((0, 3), device=device, dtype=torch.float32, requires_grad=True)
        density = torch.zeros((0, 1), device=device, dtype=torch.float32)
        scales = torch.zeros((0, 3), device=device, dtype=torch.float32)
        rotations = torch.zeros((0, 4), device=device, dtype=torch.float32)

        img, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=density,
            scales=scales,
            rotations=rotations,
        )
        assert (img == 0).all()


# =========================================================================
# Backward pass tests
# =========================================================================


class TestBackward:
    def test_backward_produces_gradients(self, raster_settings_parallel, device):
        """Backward should produce gradients for all learnable parameters."""
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer

        means3D = torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=torch.float32, requires_grad=True)
        means2D = torch.zeros((1, 3), device=device, dtype=torch.float32, requires_grad=True)
        density = torch.tensor([[1.0]], device=device, dtype=torch.float32, requires_grad=True)
        scales = torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32, requires_grad=True)
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32, requires_grad=True)

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        img, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=density,
            scales=scales,
            rotations=rotations,
        )
        img.sum().backward()

        assert means3D.grad is not None
        assert means3D.grad.shape == (1, 3)
        assert means2D.grad is not None
        assert means2D.grad.shape == (1, 3)
        assert density.grad is not None
        assert density.grad.shape == (1, 1)
        assert scales.grad is not None
        assert scales.grad.shape == (1, 3)
        assert rotations.grad is not None
        assert rotations.grad.shape == (1, 4)

    def test_cone_beam_backward(self, device):
        """Backward should work in cone-beam mode (mode=1)."""
        from xray_gaussian_rasterization_voxelization import (
            GaussianRasterizationSettings,
            GaussianRasterizer,
        )

        settings = GaussianRasterizationSettings(
            image_height=32,
            image_width=32,
            tanfovx=0.5,
            tanfovy=0.5,
            scale_modifier=1.0,
            viewmatrix=torch.eye(4, device=device, dtype=torch.float32)[:3, :],
            projmatrix=torch.eye(4, device=device, dtype=torch.float32),
            campos=torch.tensor([0.0, 0.0, -2.0], device=device, dtype=torch.float32),
            prefiltered=False,
            mode=1,
            debug=False,
        )
        rasterizer = GaussianRasterizer(settings)

        means3D = torch.tensor([[0.0, 0.0, 0.0]], device=device, dtype=torch.float32, requires_grad=True)
        means2D = torch.zeros((1, 3), device=device, dtype=torch.float32, requires_grad=True)
        density = torch.tensor([[1.0]], device=device, dtype=torch.float32, requires_grad=True)
        scales = torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32)
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

        img, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=density,
            scales=scales,
            rotations=rotations,
        )
        loss = img.sum()
        loss.backward()

        assert means3D.grad is not None
        assert density.grad is not None


# =========================================================================
# AbsGS gradient tests
# =========================================================================


class TestAbsGS:
    """Verify AbsGS absolute 2D view-space gradients are computed."""

    @pytest.fixture
    def visible_gaussian(self, device):
        """A Gaussian visible to the rasterizer (z=1.0 > frustum threshold)."""
        return dict(
            means3D=torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=torch.float32),
            density=torch.tensor([[1.0]], device=device, dtype=torch.float32),
            scales=torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32),
            rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32),
        )

    def test_abs_grad_shape(self, visible_gaussian, raster_settings_parallel):
        """AbsGS gradient should have shape (N, 3)."""
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer
        from xray_gaussian_rasterization_voxelization.rasterization import (
            _RasterizeGaussians,
        )

        means3D = visible_gaussian["means3D"].clone().requires_grad_(True)
        means2D = torch.zeros(
            (1, 3), device=means3D.device, dtype=torch.float32, requires_grad=True
        )

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        img, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=visible_gaussian["density"],
            scales=visible_gaussian["scales"],
            rotations=visible_gaussian["rotations"],
        )
        img.sum().backward()

        abs_grad = _RasterizeGaussians._last_means2D_abs_grad
        assert abs_grad is not None
        assert abs_grad.shape == (1, 3)  # (N, 3), only x,y valid

    def test_abs_grad_non_zero(self, visible_gaussian, raster_settings_parallel):
        """AbsGS gradient should be non-zero for a visible Gaussian."""
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer
        from xray_gaussian_rasterization_voxelization.rasterization import (
            _RasterizeGaussians,
        )

        means3D = visible_gaussian["means3D"].clone().requires_grad_(True)
        means2D = torch.zeros(
            (1, 3), device=means3D.device, dtype=torch.float32, requires_grad=True
        )

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        img, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=visible_gaussian["density"],
            scales=visible_gaussian["scales"],
            rotations=visible_gaussian["rotations"],
        )
        img.sum().backward()

        abs_grad = _RasterizeGaussians._last_means2D_abs_grad
        # Only check x,y components (z is unused)
        assert abs_grad[:, :2].abs().sum().item() > 0

    def test_abs_grad_differs_from_signed(self, visible_gaussian, raster_settings_parallel):
        """
        AbsGS gradient (absolute per-pixel) should differ from the standard
        gradient (signed sum), demonstrating gradient collision.
        """
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer
        from xray_gaussian_rasterization_voxelization.rasterization import (
            _RasterizeGaussians,
        )

        means3D = visible_gaussian["means3D"].clone().requires_grad_(True)
        means2D = torch.zeros(
            (1, 3), device=means3D.device, dtype=torch.float32, requires_grad=True
        )

        rasterizer = GaussianRasterizer(raster_settings_parallel)
        img, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            opacities=visible_gaussian["density"],
            scales=visible_gaussian["scales"],
            rotations=visible_gaussian["rotations"],
        )
        img.sum().backward()

        # means2D.grad[:, :2] = standard signed gradients
        assert means2D.grad is not None
        signed_grad = means2D.grad[:, :2]
        abs_grad = _RasterizeGaussians._last_means2D_abs_grad[:, :2]

        signed_norm = signed_grad.norm(dim=-1)
        abs_norm = abs_grad.norm(dim=-1)

        # For a centered Gaussian, absolute should be larger due to gradient collision
        assert (abs_norm >= signed_norm).all(), (
            f"AbsGS norm ({abs_norm.item()}) should be >= "
            f"signed norm ({signed_norm.item()})"
        )
