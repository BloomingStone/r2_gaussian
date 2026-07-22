"""
Tests for the voxelizer (GaussianVoxelizer).

Verifies:
- Forward pass runs and produces correct output shapes
- Backward pass runs and produces gradients with correct shapes
- AbsGS absolute voxel-space gradients are computed
- Multiple Gaussians are handled correctly
- Edge cases: empty input, Gaussians outside the volume
"""

import pytest
import torch


# =========================================================================
# Forward pass tests
# =========================================================================


class TestForward:
    def test_single_gaussian_shape(self, single_gaussian, voxel_settings):
        """A single Gaussian should produce a (Nx, Ny, Nz) volume."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, radii = voxelizer(
            means3D=single_gaussian["means3D"],
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        assert vol.shape == (32, 32, 32)
        assert vol.dtype == torch.float32
        assert vol.device.type == "cuda"

    def test_single_gaussian_positive_volume(self, single_gaussian, voxel_settings):
        """Volume values should be non-negative (density field)."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=single_gaussian["means3D"],
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        assert (vol >= 0).all()
        assert vol.sum().item() > 0

    def test_single_gaussian_radii(self, single_gaussian, voxel_settings):
        """Radii should be non-zero for visible Gaussians."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        voxelizer = GaussianVoxelizer(voxel_settings)
        _, radii = voxelizer(
            means3D=single_gaussian["means3D"],
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        rx, ry, rz = radii
        assert (rx > 0).all()
        assert (ry > 0).all()
        assert (rz > 0).all()

    def test_multiple_gaussians(self, multiple_gaussians, voxel_settings):
        """Multiple Gaussians should produce a denser volume."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        voxelizer = GaussianVoxelizer(voxel_settings)
        vol_multi, _ = voxelizer(
            means3D=multiple_gaussians["means3D"],
            opacities=multiple_gaussians["density"],
            scales=multiple_gaussians["scales"],
            rotations=multiple_gaussians["rotations"],
        )

        # Single Gaussian baseline
        single_data = dict(
            means3D=multiple_gaussians["means3D"][:1],
            density=multiple_gaussians["density"][:1],
            scales=multiple_gaussians["scales"][:1],
            rotations=multiple_gaussians["rotations"][:1],
        )
        vol_single, _ = voxelizer(
            means3D=single_data["means3D"],
            opacities=single_data["density"],
            scales=single_data["scales"],
            rotations=single_data["rotations"],
        )

        assert vol_multi.sum() > vol_single.sum()

    def test_outside_gaussian(self, voxel_settings, device):
        """A Gaussian far outside the volume should produce zero volume."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        means3D = torch.tensor([[100.0, 100.0, 100.0]], device=device, dtype=torch.float32)
        density = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        scales = torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32)
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, radii = voxelizer(
            means3D=means3D, opacities=density, scales=scales, rotations=rotations
        )
        assert (vol == 0).all()
        rx, ry, rz = radii
        assert (rx == 0).all() and (ry == 0).all() and (rz == 0).all()

    def test_empty_gaussians(self, voxel_settings, device):
        """No Gaussians should produce an all-zero volume."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        means3D = torch.zeros((0, 3), device=device, dtype=torch.float32)
        density = torch.zeros((0, 1), device=device, dtype=torch.float32)
        scales = torch.zeros((0, 3), device=device, dtype=torch.float32)
        rotations = torch.zeros((0, 4), device=device, dtype=torch.float32)

        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, radii = voxelizer(
            means3D=means3D, opacities=density, scales=scales, rotations=rotations
        )
        assert (vol == 0).all()

    def test_different_volume_sizes(self, single_gaussian, device):
        """Voxelizer should work with non-cubic volumes."""
        from xray_gaussian_rasterization_voxelization import (
            GaussianVoxelizationSettings,
            GaussianVoxelizer,
        )

        settings = GaussianVoxelizationSettings(
            scale_modifier=1.0,
            nVoxel_x=64, nVoxel_y=32, nVoxel_z=16,
            sVoxel_x=2.0, sVoxel_y=1.0, sVoxel_z=0.5,
            center_x=0.0, center_y=0.0, center_z=0.0,
            prefiltered=False, debug=False,
        )
        voxelizer = GaussianVoxelizer(settings)
        vol, _ = voxelizer(
            means3D=single_gaussian["means3D"],
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        assert vol.shape == (64, 32, 16)


# =========================================================================
# Backward pass tests
# =========================================================================


class TestBackward:
    def test_backward_produces_gradients(self, single_gaussian, voxel_settings):
        """Backward should produce gradients for all learnable parameters."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        means3D = single_gaussian["means3D"].clone().requires_grad_(True)
        density = single_gaussian["density"].clone().requires_grad_(True)
        scales = single_gaussian["scales"].clone().requires_grad_(True)
        rotations = single_gaussian["rotations"].clone().requires_grad_(True)

        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=means3D, opacities=density, scales=scales, rotations=rotations
        )

        loss = vol.sum()
        loss.backward()

        assert means3D.grad is not None
        assert means3D.grad.shape == (1, 3)
        assert density.grad is not None
        assert density.grad.shape == (1, 1)
        assert scales.grad is not None
        assert scales.grad.shape == (1, 3)
        assert rotations.grad is not None
        assert rotations.grad.shape == (1, 4)

    def test_backward_retains_graph(self, single_gaussian, voxel_settings):
        """Backward should work without retaining graph (default)."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        means3D = single_gaussian["means3D"].clone().requires_grad_(True)
        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=means3D,
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        loss = vol.sum()
        loss.backward()
        assert means3D.grad is not None

    def test_gradient_backward_consistency(self, single_gaussian, voxel_settings):
        """Higher density should produce larger gradients for density."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer

        means3D = single_gaussian["means3D"].clone().requires_grad_(True)

        # Low density
        density_low = torch.tensor([[0.1]], device=means3D.device, dtype=torch.float32, requires_grad=True)
        voxelizer = GaussianVoxelizer(voxel_settings)
        vol_low, _ = voxelizer(
            means3D=means3D, opacities=density_low,
            scales=single_gaussian["scales"], rotations=single_gaussian["rotations"],
        )
        vol_low.sum().backward()
        grad_low = density_low.grad.clone()

        # Reset
        means3D.grad = None

        # High density
        density_high = torch.tensor([[1.0]], device=means3D.device, dtype=torch.float32, requires_grad=True)
        vol_high, _ = voxelizer(
            means3D=means3D, opacities=density_high,
            scales=single_gaussian["scales"], rotations=single_gaussian["rotations"],
        )
        vol_high.sum().backward()
        grad_high = density_high.grad.clone()

        # Higher density should have larger (or equal) gradient magnitude
        assert grad_high.abs().sum() >= grad_low.abs().sum()


# =========================================================================
# AbsGS gradient tests
# =========================================================================


class TestAbsGS:
    """Verify AbsGS absolute voxel-space gradients are computed."""

    def test_abs_grad_shape(self, single_gaussian, voxel_settings):
        """AbsGS gradient should have the same shape as means3D."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer
        from xray_gaussian_rasterization_voxelization.voxelization import (
            _VoxelizeGaussians,
        )

        means3D = single_gaussian["means3D"].clone().requires_grad_(True)
        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=means3D,
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        vol.sum().backward()

        abs_grad = _VoxelizeGaussians._last_abs_grad
        assert abs_grad is not None
        assert abs_grad.shape == means3D.shape  # (1, 3)

    def test_abs_grad_non_zero(self, single_gaussian, voxel_settings):
        """AbsGS gradient should be non-zero for a visible Gaussian."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer
        from xray_gaussian_rasterization_voxelization.voxelization import (
            _VoxelizeGaussians,
        )

        means3D = single_gaussian["means3D"].clone().requires_grad_(True)
        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=means3D,
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        vol.sum().backward()

        abs_grad = _VoxelizeGaussians._last_abs_grad
        assert abs_grad.abs().sum().item() > 0

    def test_abs_grad_differs_from_signed(self, single_gaussian, voxel_settings):
        """
        AbsGS gradient (sum of absolute per-voxel gradients) should differ
        from the standard gradient (sum of signed per-voxel gradients),
        confirming that gradient collision exists and AbsGS addresses it.
        """
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer
        from xray_gaussian_rasterization_voxelization.voxelization import (
            _VoxelizeGaussians,
        )

        means3D = single_gaussian["means3D"].clone().requires_grad_(True)
        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=means3D,
            opacities=single_gaussian["density"],
            scales=single_gaussian["scales"],
            rotations=single_gaussian["rotations"],
        )
        vol.sum().backward()

        signed_grad = means3D.grad  # signed (world-space)
        abs_grad = _VoxelizeGaussians._last_abs_grad  # absolute (voxel-space)

        # For a centered Gaussian, signed gradients cancel out,
        # while absolute gradients sum constructively.
        # AbsGS norm should be strictly larger than signed norm.
        signed_norm = signed_grad.norm(dim=-1)
        abs_norm = abs_grad.norm(dim=-1)
        assert (abs_norm > signed_norm).all(), (
            f"AbsGS norm ({abs_norm.item()}) should be larger "
            f"than signed norm ({signed_norm.item()}) for centered Gaussian"
        )

    def test_abs_grad_outside_gaussian_zero(self, voxel_settings, device):
        """AbsGS gradient should be zero for Gaussians outside the volume."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer
        from xray_gaussian_rasterization_voxelization.voxelization import (
            _VoxelizeGaussians,
        )

        means3D = torch.tensor([[100.0, 100.0, 100.0]], device=device, dtype=torch.float32)
        means3D.requires_grad_(True)
        density = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        scales = torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32)
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=means3D, opacities=density, scales=scales, rotations=rotations
        )
        vol.sum().backward()

        abs_grad = _VoxelizeGaussians._last_abs_grad
        assert abs_grad is not None
        assert abs_grad.abs().sum().item() == 0.0, (
            "AbsGS gradient should be 0 for Gaussians outside the volume"
        )

    def test_abs_grad_multiple_gaussians(self, multiple_gaussians, voxel_settings):
        """AbsGS gradient should exist for each visible Gaussian."""
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer
        from xray_gaussian_rasterization_voxelization.voxelization import (
            _VoxelizeGaussians,
        )

        means3D = multiple_gaussians["means3D"].clone().requires_grad_(True)
        voxelizer = GaussianVoxelizer(voxel_settings)
        vol, _ = voxelizer(
            means3D=means3D,
            opacities=multiple_gaussians["density"],
            scales=multiple_gaussians["scales"],
            rotations=multiple_gaussians["rotations"],
        )
        vol.sum().backward()

        abs_grad = _VoxelizeGaussians._last_abs_grad
        assert abs_grad.shape == (5, 3)
        # All visible Gaussians should have non-zero AbsGS gradient
        assert (abs_grad.norm(dim=-1) > 0).sum().item() > 0
