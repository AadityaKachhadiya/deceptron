import math
import time
import random
from dataclasses import dataclass, asdict
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.func import jvp

@dataclass
class Heat3DCNNConfig:
    nx: int = 8
    ny: int = 8
    nz: int = 8
    dim: int = 512
    t_final: float = 0.012
    diffusivity: float = 0.1
    obs_blur_strength: float = 0.025
    obs_nonlinear_cubic: float = 0.02
    obs_nonlinear_sin: float = 0.008
    noise_std: float = 0.0015
    n_train: int = 4000
    n_val: int = 400
    n_test: int = 80
    modes_x: int = 3
    modes_y: int = 3
    modes_z: int = 3
    x_low: float = 0.0
    x_high: float = 1.0
    negative_slope: float = 0.1
    hidden_channels: int = 12
    batch_size: int = 32
    forward_epochs: int = 140
    reverse_epochs: int = 100
    reverse_jcp_epochs: int = 120
    forward_lr: float = 0.002
    reverse_lr: float = 0.002
    reverse_jcp_lr: float = 0.001
    forward_weight_decay: float = 1e-06
    reverse_weight_decay: float = 1e-06
    reverse_jcp_weight_decay: float = 1e-06
    reconstruction_weight: float = 1.0
    cycle_weight: float = 0.15
    probe_jcp_weight: float = 0.35
    jcp_num_probes_train: int = 1
    jcp_num_probes_eval: int = 2
    y_tilde_noise: float = 0.005
    gradient_clip: float = 5.0
    jcp_batch_subsample: int = 6
    max_iterations: int = 80
    tolerance_eps: float = 0.38
    armijo_c: float = 0.0001
    max_backtracking_steps: int = 8
    rho: float = 0.4
    dipg_step_size: float = 1.0
    gd_step_size: float = 1.0
    gn_step_size: float = 1.0
    lm_step_size: float = 1.0
    lm_damping: float = 0.01
    eval_subset_rjcp: int = 24

def clamp_box(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return torch.clamp(x, low, high)

def normalized_residual(forward_model: nn.Module, x: torch.Tensor, y_target_norm: torch.Tensor) -> torch.Tensor:
    residual = forward_model(x) - y_target_norm
    return torch.sqrt(torch.mean(residual * residual))

class ConvResidualBlock3D(nn.Module):

    def __init__(self, channels: int, negative_slope: float):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.leaky_relu(self.conv1(x), negative_slope=self.negative_slope)
        z = self.conv2(z)
        return F.leaky_relu(x + z, negative_slope=self.negative_slope)

class ForwardCNN3D(nn.Module):

    def __init__(self, nx: int, ny: int, nz: int, hidden_channels: int, negative_slope: float):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.negative_slope = negative_slope
        self.entry = nn.Conv3d(1, hidden_channels, kernel_size=3, padding=1)
        self.block1 = ConvResidualBlock3D(hidden_channels, negative_slope)
        self.block2 = ConvResidualBlock3D(hidden_channels, negative_slope)
        self.exit = nn.Conv3d(hidden_channels, 1, kernel_size=3, padding=1)

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        x = x_flat.view(-1, 1, self.nx, self.ny, self.nz)
        z = F.leaky_relu(self.entry(x), negative_slope=self.negative_slope)
        z = self.block1(z)
        z = self.block2(z)
        y = self.exit(z)
        return y.view(y.shape[0], -1)

class ReverseCNN3D(nn.Module):

    def __init__(self, nx: int, ny: int, nz: int, hidden_channels: int, negative_slope: float):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.negative_slope = negative_slope
        self.entry = nn.Conv3d(1, hidden_channels, kernel_size=3, padding=1)
        self.block1 = ConvResidualBlock3D(hidden_channels, negative_slope)
        self.block2 = ConvResidualBlock3D(hidden_channels, negative_slope)
        self.exit = nn.Conv3d(hidden_channels, 1, kernel_size=3, padding=1)

    def forward(self, y_flat: torch.Tensor) -> torch.Tensor:
        y = y_flat.view(-1, 1, self.nx, self.ny, self.nz)
        z = F.leaky_relu(self.entry(y), negative_slope=self.negative_slope)
        z = self.block1(z)
        z = self.block2(z)
        x = self.exit(z)
        return x.view(x.shape[0], -1)

class DeceptronCNN3DModel(nn.Module):

    def __init__(self, nx: int, ny: int, nz: int, hidden_channels: int, negative_slope: float):
        super().__init__()
        self.forward_map = ForwardCNN3D(nx, ny, nz, hidden_channels, negative_slope)
        self.reverse_map = ReverseCNN3D(nx, ny, nz, hidden_channels, negative_slope)

    def f(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_map(x)

    def g(self, y: torch.Tensor) -> torch.Tensor:
        return self.reverse_map(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)

def single_sample_probe_jcp(model: DeceptronCNN3DModel, x: torch.Tensor, num_probes: int=1) -> torch.Tensor:
    x = x.reshape(-1)
    dimension = x.numel()
    total = x.new_tensor(0.0)

    def f_single(inp: torch.Tensor) -> torch.Tensor:
        inp = inp.reshape(-1)
        return model.f(inp.unsqueeze(0)).reshape(-1)

    def g_single(inp: torch.Tensor) -> torch.Tensor:
        inp = inp.reshape(-1)
        return model.g(inp.unsqueeze(0)).reshape(-1)
    for _ in range(num_probes):
        xi = torch.empty(dimension, device=x.device).bernoulli_(0.5).mul_(2.0).sub_(1.0)
        y = f_single(x)
        _, jf_xi = jvp(f_single, (x,), (xi,))
        _, jg_jf_xi = jvp(g_single, (y,), (jf_xi,))
        total = total + torch.mean((jg_jf_xi - xi) ** 2)
    return total / num_probes

def phi_value(forward_model: nn.Module, x: torch.Tensor, y_target_norm: torch.Tensor) -> torch.Tensor:
    x = x.reshape(-1)
    y_target_norm = y_target_norm.reshape(-1)
    residual = forward_model(x.unsqueeze(0)).reshape(-1) - y_target_norm
    return 0.5 * torch.mean(residual * residual)

def phi_grad(forward_model: nn.Module, x: torch.Tensor, y_target_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_req = x.detach().clone().reshape(-1).requires_grad_(True)
    y_target_norm = y_target_norm.reshape(-1)
    y_pred = forward_model(x_req.unsqueeze(0)).reshape(-1)
    residual = y_pred - y_target_norm
    phi = 0.5 * torch.mean(residual * residual)
    grad = torch.autograd.grad(phi, x_req)[0]
    return (phi.detach(), grad.detach().reshape(-1), residual.detach().reshape(-1))

def full_jacobian_single_output_model(forward_model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x_req = x.detach().clone().reshape(-1).requires_grad_(True)

    def f_single(inp: torch.Tensor) -> torch.Tensor:
        inp = inp.reshape(-1)
        return forward_model(inp.unsqueeze(0)).reshape(-1)
    J = torch.autograd.functional.jacobian(f_single, x_req, vectorize=True)
    return J.detach()

def solve_linear_system(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    try:
        return torch.linalg.solve(A, b)
    except RuntimeError:
        return torch.linalg.lstsq(A, b).solution

def armijo_accept(forward_model: nn.Module, x_t: torch.Tensor, p: torch.Tensor, y_target_norm: torch.Tensor, rho: float, c: float, x_low: float, x_high: float):
    x_t = x_t.reshape(-1)
    p = p.reshape(-1)
    y_target_norm = y_target_norm.reshape(-1)
    phi_t, grad_t, _ = phi_grad(forward_model, x_t, y_target_norm)
    x_trial = clamp_box((1.0 - rho) * x_t + rho * (x_t + p), x_low, x_high)
    phi_trial = phi_value(forward_model, x_trial, y_target_norm)
    rhs = phi_t + c * rho * torch.dot(grad_t.reshape(-1), p.reshape(-1))
    return (x_trial.reshape(-1), phi_trial, rhs)

def solve_dipg(model: DeceptronCNN3DModel, y_target_norm: torch.Tensor, x0: torch.Tensor, config: Heat3DCNNConfig, num_probes_eval: int=2) -> Dict:
    model.eval()
    x = x0.clone().to(device).reshape(-1)
    accepted_steps = 0
    residual_drop_sum = 0.0
    accepted_alpha_sum = 0.0
    accepted_step_norm_sum = 0.0
    accepted_cosine_sum = 0.0
    accepted_count = 0
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, grad_t, residual_t = phi_grad(model.f, x, y_target_norm)
        normalized_residual_value = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if normalized_residual_value <= config.tolerance_eps:
            break
        alpha = config.dipg_step_size
        accepted = False
        y_t = model.f(x.unsqueeze(0)).reshape(-1)
        for _ in range(config.max_backtracking_steps + 1):
            y_proposed = y_t - alpha * residual_t
            x_proposed = model.g(y_proposed.unsqueeze(0)).reshape(-1)
            p = x_proposed - x
            x_trial, phi_trial, rhs = armijo_accept(model.f, x, p, y_target_norm, config.rho, config.armijo_c, config.x_low, config.x_high)
            if phi_trial <= rhs:
                x_new = x_trial.detach()
                with torch.no_grad():
                    new_residual = normalized_residual(model.f, x_new.unsqueeze(0), y_target_norm.unsqueeze(0)).item()
                    old_residual = normalized_residual_value
                    residual_drop_sum += old_residual - new_residual
                    step_vector = (x_new - x).flatten()
                    grad_vector = grad_t.flatten()
                    step_norm = torch.norm(step_vector).item()
                    grad_norm = torch.norm(grad_vector).item()
                    if step_norm > 0.0 and grad_norm > 0.0:
                        cosine = torch.dot(step_vector, -grad_vector).item() / (step_norm * grad_norm + 1e-12)
                    else:
                        cosine = 0.0
                    accepted_alpha_sum += alpha
                    accepted_step_norm_sum += step_norm
                    accepted_cosine_sum += cosine
                    accepted_count += 1
                x = x_new
                accepted = True
                accepted_steps += 1
                break
            alpha *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    final_residual = normalized_residual(model.f, x.unsqueeze(0), y_target_norm.unsqueeze(0)).item()
    final_rjcp = float(single_sample_probe_jcp(model, x.detach().clone().requires_grad_(True), num_probes=num_probes_eval).detach().item())
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(final_residual <= config.tolerance_eps), 'final_residual': final_residual, 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed, 'final_rjcp': final_rjcp, 'mean_residual_drop_per_accept': residual_drop_sum / max(accepted_count, 1), 'mean_alpha_accept': accepted_alpha_sum / max(accepted_count, 1), 'mean_step_norm_accept': accepted_step_norm_sum / max(accepted_count, 1), 'mean_cosine_with_neg_grad': accepted_cosine_sum / max(accepted_count, 1)}

def solve_gradient_descent(forward_model: nn.Module, y_target_norm: torch.Tensor, x0: torch.Tensor, config: Heat3DCNNConfig) -> Dict:
    x = x0.clone().to(device).reshape(-1)
    accepted_steps = 0
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, grad_t, residual_t = phi_grad(forward_model, x, y_target_norm)
        normalized_residual_value = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if normalized_residual_value <= config.tolerance_eps:
            break
        eta = config.gd_step_size
        accepted = False
        for _ in range(config.max_backtracking_steps + 1):
            p = -eta * grad_t
            x_trial, phi_trial, rhs = armijo_accept(forward_model, x, p, y_target_norm, config.rho, config.armijo_c, config.x_low, config.x_high)
            if phi_trial <= rhs:
                x = x_trial.detach()
                accepted = True
                accepted_steps += 1
                break
            eta *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    final_residual = normalized_residual(forward_model, x.unsqueeze(0), y_target_norm.unsqueeze(0)).item()
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(final_residual <= config.tolerance_eps), 'final_residual': final_residual, 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed}

def solve_gauss_newton(forward_model: nn.Module, y_target_norm: torch.Tensor, x0: torch.Tensor, config: Heat3DCNNConfig) -> Dict:
    x = x0.clone().to(device).reshape(-1)
    accepted_steps = 0
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, _, residual_t = phi_grad(forward_model, x, y_target_norm)
        normalized_residual_value = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if normalized_residual_value <= config.tolerance_eps:
            break
        J = full_jacobian_single_output_model(forward_model, x)
        JTJ = J.T @ J / J.shape[0]
        JTr = J.T @ residual_t / J.shape[0]
        dx = solve_linear_system(JTJ, -JTr)
        alpha = config.gn_step_size
        accepted = False
        for _ in range(config.max_backtracking_steps + 1):
            p = alpha * dx
            x_trial, phi_trial, rhs = armijo_accept(forward_model, x, p, y_target_norm, config.rho, config.armijo_c, config.x_low, config.x_high)
            if phi_trial <= rhs:
                x = x_trial.detach()
                accepted = True
                accepted_steps += 1
                break
            alpha *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    final_residual = normalized_residual(forward_model, x.unsqueeze(0), y_target_norm.unsqueeze(0)).item()
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(final_residual <= config.tolerance_eps), 'final_residual': final_residual, 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed}

def solve_levenberg_marquardt(forward_model: nn.Module, y_target_norm: torch.Tensor, x0: torch.Tensor, config: Heat3DCNNConfig) -> Dict:
    x = x0.clone().to(device).reshape(-1)
    accepted_steps = 0
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, _, residual_t = phi_grad(forward_model, x, y_target_norm)
        normalized_residual_value = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if normalized_residual_value <= config.tolerance_eps:
            break
        J = full_jacobian_single_output_model(forward_model, x)
        JTJ = J.T @ J / J.shape[0]
        JTr = J.T @ residual_t / J.shape[0]
        A = JTJ + config.lm_damping * torch.eye(JTJ.shape[0], device=JTJ.device)
        dx = solve_linear_system(A, -JTr)
        alpha = config.lm_step_size
        accepted = False
        for _ in range(config.max_backtracking_steps + 1):
            p = alpha * dx
            x_trial, phi_trial, rhs = armijo_accept(forward_model, x, p, y_target_norm, config.rho, config.armijo_c, config.x_low, config.x_high)
            if phi_trial <= rhs:
                x = x_trial.detach()
                accepted = True
                accepted_steps += 1
                break
            alpha *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    final_residual = normalized_residual(forward_model, x.unsqueeze(0), y_target_norm.unsqueeze(0)).item()
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(final_residual <= config.tolerance_eps), 'final_residual': final_residual, 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed}