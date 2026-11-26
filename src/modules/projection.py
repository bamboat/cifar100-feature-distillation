"""Feature projection and layer-pair parsing for intermediate feature alignment."""
from typing import List, Tuple
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}


def parse_pairs(text: str) -> List[Tuple[str, str]]:
    pairs = [tuple(x.split(":")) for x in text.split(",")]
    if not pairs or any(len(x) != 2 or any(k not in CHANNELS for k in x) for x in pairs):
        raise ValueError("Use layer1..layer4 student:teacher pairs")
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate layer pairs")
    return pairs


class Projection(nn.Module):
    """Spatial adaptive pooling + optional bias-free 1x1 convolution (or identity)."""

    def __init__(self, student_channels: int, teacher_channels: int, kind: str = "conv1x1") -> None:
        super().__init__()
        if kind not in ("conv1x1", "identity"):
            raise ValueError("Unknown projection")
        if kind == "identity" and student_channels != teacher_channels:
            raise ValueError("Identity requires equal channels")
        self.map = (
            nn.Conv2d(student_channels, teacher_channels, kernel_size=1, bias=False)
            if kind == "conv1x1"
            else nn.Identity()
        )

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        if student.ndim != 4 or teacher.ndim != 4 or student.shape[0] != teacher.shape[0]:
            raise ValueError("Projection requires matching NCHW batches")
        return self.map(F.adaptive_avg_pool2d(student, teacher.shape[-2:]))
