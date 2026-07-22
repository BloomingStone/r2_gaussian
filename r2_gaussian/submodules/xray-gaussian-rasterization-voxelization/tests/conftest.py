"""Shared fixtures for voxelizer and rasterizer tests."""

import pytest
import torch


def pytest_configure(config):
    """Verify CUDA is available once at test collection time."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required but not available. "
            "Run tests inside the pixi environment: pixi run pytest"
        )


@pytest.fixture(scope="session")
def device():
    return torch.device("cuda:0")


@pytest.fixture
def single_gaussian(device):
    """A single Gaussian centered at origin with isotropic scale."""
    return dict(
        means3D=torch.tensor([[0.0, 0.0, 0.0]], device=device, dtype=torch.float32),
        density=torch.tensor([[1.0]], device=device, dtype=torch.float32),
        scales=torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32),
        rotations=torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32
        ),
    )


@pytest.fixture
def multiple_gaussians(device):
    """Multiple Gaussians scattered in space for richer testing."""
    N = 5
    means3D = torch.tensor(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, -0.2, 0.0]],
        device=device,
        dtype=torch.float32,
    )
    return dict(
        means3D=means3D,
        density=torch.full((N, 1), 1.0, device=device, dtype=torch.float32),
        scales=torch.full((N, 3), 0.1, device=device, dtype=torch.float32),
        rotations=torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * N, device=device, dtype=torch.float32
        ),
    )


@pytest.fixture
def voxel_settings():
    """Default voxelization settings for a small volume."""
    from xray_gaussian_rasterization_voxelization import GaussianVoxelizationSettings

    return GaussianVoxelizationSettings(
        scale_modifier=1.0,
        nVoxel_x=32,
        nVoxel_y=32,
        nVoxel_z=32,
        sVoxel_x=1.0,
        sVoxel_y=1.0,
        sVoxel_z=1.0,
        center_x=0.0,
        center_y=0.0,
        center_z=0.0,
        prefiltered=False,
        debug=False,
    )


@pytest.fixture
def raster_settings_parallel(device):
    """Default rasterization settings for parallel-beam mode."""
    from xray_gaussian_rasterization_voxelization import GaussianRasterizationSettings

    return GaussianRasterizationSettings(
        image_height=64,
        image_width=64,
        tanfovx=1.0,
        tanfovy=1.0,
        scale_modifier=1.0,
        viewmatrix=torch.eye(4, device=device, dtype=torch.float32)[:3, :],
        projmatrix=torch.eye(4, device=device, dtype=torch.float32),
        campos=torch.tensor([0.0, 0.0, 0.0], device=device, dtype=torch.float32),
        prefiltered=False,
        mode=0,
        debug=False,
    )
