"""Attention Transfer (AT) loss over L2-normalized spatial attention maps."""
import torch


def attention_vector(feature: torch.Tensor) -> torch.Tensor:
    if feature.ndim != 4:
        raise ValueError("AT requires NCHW tensor")
    a = feature.square().sum(dim=1).flatten(1)
    return a / a.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)


def attention_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    if student.shape[0] != teacher.shape[0] or student.shape[2:] != teacher.shape[2:]:
        raise ValueError("AT requires matching batch and spatial dimensions")
    return (attention_vector(student) - attention_vector(teacher.detach())).square().sum(dim=1).mean()
