"""Stable SO(3) and SE(3) logarithmic EMA updates."""

from __future__ import annotations

import torch


def _hat(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(vector.shape[:-1] + (3, 3))


def _vee(matrix: torch.Tensor) -> torch.Tensor:
    return torch.stack((matrix[..., 2, 1], matrix[..., 0, 2], matrix[..., 1, 0]), dim=-1)


def so3_exp(vector: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    skew = _hat(vector)
    theta2 = theta.square()
    a = torch.where(theta > 1.0e-6, torch.sin(theta) / theta, 1 - theta2 / 6 + theta2.square() / 120)
    b = torch.where(theta > 1.0e-6, (1 - torch.cos(theta)) / theta2, 0.5 - theta2 / 24 + theta2.square() / 720)
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device).expand(vector.shape[:-1] + (3, 3))
    return identity + a[..., None] * skew + b[..., None] * (skew @ skew)


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    cosine = ((torch.diagonal(rotation, dim1=-2, dim2=-1).sum(-1) - 1) * 0.5).clamp(-1, 1)
    theta = torch.acos(cosine)
    skew = 0.5 * (rotation - rotation.transpose(-1, -2))
    scale = torch.where(theta.abs() > 1.0e-6, theta / torch.clamp(torch.sin(theta), min=1.0e-8), 1 + theta.square() / 6)
    return scale[..., None] * _vee(skew)


def ema_so3(shadow: torch.Tensor, live: torch.Tensor, decay: float) -> torch.Tensor:
    delta = so3_log(shadow.transpose(-1, -2) @ live)
    result = shadow @ so3_exp((1 - decay) * delta)
    identity = torch.eye(3, dtype=result.dtype, device=result.device)
    residual = torch.linalg.matrix_norm(result.transpose(-1, -2) @ result - identity).max()
    if float(residual) > 1.0e-5 or bool((torch.linalg.det(result) <= 0).any()):
        raise FloatingPointError("SO(3) EMA left the rotation manifold")
    return result


def _left_jacobian(vector: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    skew = _hat(vector)
    theta2 = theta.square()
    a = torch.where(theta > 1.0e-6, (1 - torch.cos(theta)) / theta2, 0.5 - theta2 / 24)
    b = torch.where(theta > 1.0e-6, (theta - torch.sin(theta)) / torch.clamp(theta**3, min=1.0e-12), 1 / 6 - theta2 / 120)
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device).expand(vector.shape[:-1] + (3, 3))
    return identity + a[..., None] * skew + b[..., None] * (skew @ skew)


def se3_log(transform: torch.Tensor) -> torch.Tensor:
    rotation = transform[..., :3, :3]
    omega = so3_log(rotation)
    jacobian = _left_jacobian(omega)
    velocity = torch.linalg.solve(jacobian, transform[..., :3, 3].unsqueeze(-1)).squeeze(-1)
    return torch.cat((velocity, omega), dim=-1)


def se3_exp(twist: torch.Tensor) -> torch.Tensor:
    velocity, omega = twist[..., :3], twist[..., 3:]
    rotation = so3_exp(omega)
    translation = (_left_jacobian(omega) @ velocity.unsqueeze(-1)).squeeze(-1)
    result = torch.zeros(twist.shape[:-1] + (4, 4), dtype=twist.dtype, device=twist.device)
    result[..., :3, :3] = rotation
    result[..., :3, 3] = translation
    result[..., 3, 3] = 1
    return result


def ema_se3(shadow: torch.Tensor, live: torch.Tensor, decay: float) -> torch.Tensor:
    inverse = torch.linalg.inv(shadow)
    return shadow @ se3_exp((1 - decay) * se3_log(inverse @ live))
