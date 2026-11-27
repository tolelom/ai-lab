import torch
from torch import nn

from attention.transformer import Block


def patchify(images: torch.Tensor, patch: int) -> torch.Tensor:
    batch, channels, height, width = images.shape
    rows, cols = height // patch, width // patch
    patches = images.reshape(batch, channels, rows, patch, cols, patch)
    patches = patches.permute(0, 2, 4, 1, 3, 5)
    return patches.reshape(batch, rows * cols, channels * patch * patch)


class ViT(nn.Module):
    def __init__(
        self,
        image_size: int,
        patch: int,
        d_model: int,
        heads: int,
        layers: int,
        classes: int,
    ) -> None:
        super().__init__()
        self.patch = patch
        count = (image_size // patch) ** 2
        self.embed = nn.Linear(patch * patch, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position = nn.Parameter(torch.randn(1, count + 1, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            Block(d_model, heads, causal=False) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(patchify(images, self.patch))
        cls = self.cls.expand(len(images), -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.position
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0]))
