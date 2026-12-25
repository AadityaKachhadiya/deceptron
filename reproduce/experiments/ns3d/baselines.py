"""FNO and CNN-branch DeepONet used in the full-volume inverse benchmark."""

import os
import torch
from torch import nn


def fno(config, device):
    from neuralop.models import FNO

    return FNO(**config).to(device)


def coordinates(indices, resolution, device):
    xyz = (
        torch.stack(
            (
                indices // resolution**2,
                (indices // resolution) % resolution,
                indices % resolution,
            ),
            dim=1,
        ).float()
        / resolution
    )
    frequencies = torch.tensor([1, 2, 4, 8], dtype=torch.float32, device=device)
    phase = 2 * torch.pi * xyz[:, :, None] * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)


def deeponet(resolution, width, rank, device):
    os.environ["DDE_BACKEND"] = "pytorch"
    import deepxde as dde

    if dde.backend.backend_name != "pytorch":
        raise RuntimeError("DeepXDE must use the PyTorch backend")
    from deepxde.nn.pytorch import DeepONetCartesianProd

    branch = nn.Sequential(
        nn.Conv3d(5, width, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv3d(width, 2 * width, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv3d(
            2 * width, 4 * width, 3, stride=2, padding=1, padding_mode="circular"
        ),
        nn.GELU(),
        nn.Conv3d(
            4 * width, 4 * width, 3, stride=2, padding=1, padding_mode="circular"
        ),
        nn.GELU(),
        nn.Flatten(),
        nn.Linear(4 * width * (resolution // 16) ** 3, 256),
        nn.GELU(),
        nn.Linear(256, 3 * rank),
    )
    nn.init.zeros_(branch[-1].weight)
    nn.init.zeros_(branch[-1].bias)
    model = DeepONetCartesianProd(
        layer_sizes_branch=[5, 3 * rank],
        layer_sizes_trunk=[24, 128, 128, rank],
        activation="tanh",
        kernel_initializer="Glorot normal",
        num_outputs=3,
        multi_output_strategy="split_branch",
    )
    model.branch = branch
    return model.to(device)


def inputs(observed, lags):
    return torch.cat(
        (observed, lags[:, :, None, None, None].expand(-1, -1, *observed.shape[-3:])),
        dim=1,
    )


class DeepPrediction:
    """Cache the fixed-grid trunk, with an official-forward equivalence check."""

    def __init__(self, model, resolution, rank, device, chunk_size=16384):
        self.model, self.resolution, self.rank, self.device, self.chunk = (
            model,
            resolution,
            rank,
            device,
            chunk_size,
        )
        self.voxels = resolution**3
        with torch.no_grad():
            self.basis = torch.empty((self.voxels, rank), device=device)
            for start in range(0, self.voxels, self.chunk):
                stop = min(start + self.chunk, self.voxels)
                q = torch.arange(start, stop, device=device)
                self.basis[start:stop] = model.activation_trunk(
                    model.trunk(coordinates(q, resolution, device))
                )

    @torch.no_grad()
    def correction(self, x, start, stop):
        coefficients = self.model.branch(x).reshape(x.shape[0], 3, self.rank)
        return torch.einsum(
            "bcr,nr->bnc", coefficients, self.basis[start:stop]
        ) + torch.stack(list(self.model.b))

    @torch.no_grad()
    def check(self, observed, lags):
        x = inputs(observed, lags)
        n = min(64, self.voxels)
        q = torch.arange(n, device=self.device)
        torch.testing.assert_close(
            self.correction(x, 0, n),
            self.model((x, coordinates(q, self.resolution, self.device))),
            rtol=1e-4,
            atol=1e-5,
        )

    @torch.no_grad()
    def __call__(self, observed, lags):
        x = inputs(observed, lags)
        coefficients = self.model.branch(x).reshape(x.shape[0], 3, self.rank)
        flat = observed.flatten(2).transpose(1, 2)
        out = torch.empty_like(flat)
        bias = torch.stack(list(self.model.b))
        for start in range(0, self.voxels, self.chunk):
            stop = min(start + self.chunk, self.voxels)
            out[:, start:stop] = (
                flat[:, start:stop]
                + torch.einsum("bcr,nr->bnc", coefficients, self.basis[start:stop])
                + bias
            )
        return out.transpose(1, 2).reshape_as(observed)
