import torch
from torch import nn
from torch.nn.utils import parametrize
from torch.nn.utils.fusion import fuse_conv_bn_eval

from detection.grid import GridDetector


def fake_quantize(
    weight: torch.Tensor, bits: int, per_channel: bool
) -> torch.Tensor:
    low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    if per_channel:
        max_abs = weight.abs().amax(dim=(1, 2, 3), keepdim=True)
    else:
        max_abs = weight.abs().max()
    scale = max_abs / ((high - low) / 2)
    snapped = torch.clamp(torch.round(weight / scale), low, high) * scale
    return weight + (snapped - weight).detach()


class FakeQuantize(nn.Module):
    def __init__(self, bits: int, per_channel: bool) -> None:
        super().__init__()
        self.bits = bits
        self.per_channel = per_channel

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return fake_quantize(weight, self.bits, self.per_channel)


def conv_layers(model: nn.Module) -> list[nn.Conv2d]:
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)]


def fold_detector(model: GridDetector) -> GridDetector:
    layers = list(model.backbone)
    fused = [
        fuse_conv_bn_eval(conv, norm)
        for conv, norm in zip(layers, layers[1:])
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d)
    ]
    folded = GridDetector(batchnorm=False)
    with torch.no_grad():
        for target, source in zip(conv_layers(folded.backbone), fused):
            target.weight.copy_(source.weight)
            target.bias.copy_(source.bias)
        folded.head.load_state_dict(model.head.state_dict())
    return folded.eval()


def enable_qat(model: nn.Module, bits: int, per_channel: bool) -> None:
    for conv in conv_layers(model):
        parametrize.register_parametrization(
            conv, "weight", FakeQuantize(bits, per_channel)
        )


def finish_qat(model: nn.Module) -> None:
    for conv in conv_layers(model):
        parametrize.remove_parametrizations(
            conv, "weight", leave_parametrized=False
        )
