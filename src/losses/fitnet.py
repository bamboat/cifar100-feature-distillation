"""Single-stage FitNets-style intermediate feature alignment loss."""
import torch
import torch.nn.functional as F


def fitnet_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    if student.ndim != 4 or student.shape != teacher.shape:
        raise ValueError("FitNet requires identical NCHW shapes after projection")
    return F.mse_loss(student, teacher.detach(), reduction="mean")
