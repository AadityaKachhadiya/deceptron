import torch
from torch import nn


class ForwardSurrogate(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.lift = nn.Conv3d(5, width, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                    nn.GELU(),
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                )
                for _ in range(3)
            ]
        )
        self.head = nn.Conv3d(width, 6, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x0, offsets):
        lag_channels = offsets[:, :, None, None, None].expand(-1, -1, *x0.shape[-3:])
        h = self.lift(torch.cat((x0, lag_channels), dim=1))
        for block in self.blocks:
            h = h + block(h)
        correction = self.head(h).reshape(x0.shape[0], 2, 3, *x0.shape[-3:])
        return x0[:, None] + correction


class ReverseSurrogate(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.lift = nn.Conv3d(8, width, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                    nn.GELU(),
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                )
                for _ in range(3)
            ]
        )
        self.head = nn.Conv3d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, snapshots, offsets):
        fields = snapshots.flatten(1, 2)
        lag_channels = offsets[:, :, None, None, None].expand(
            -1, -1, *fields.shape[-3:]
        )
        h = self.lift(torch.cat((fields, lag_channels), dim=1))
        for block in self.blocks:
            h = h + block(h)
        return snapshots[:, 0] + self.head(h)
