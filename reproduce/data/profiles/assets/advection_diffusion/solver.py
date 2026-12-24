import math
import time
import random
from dataclasses import dataclass, asdict
from typing import Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.func import jvp

@dataclass
class AdvDiffDegradedConfig:
    nx: int = 32
    ny: int = 32
    x_channels: int = 1
    y_channels: int = 1
    velocity_x: float = 1.0
    velocity_y: float = -0.7
    diffusion_eps: float = 0.0008
    final_time: float = 0.28
    blur_sigma: float = 1.0
    downsample_factor: int = 2
    noise_std: float = 0.01
    n_train: int = 2000
    n_val: int = 240
    n_test: int = 80
    hidden_channels: int = 48
    num_res_blocks: int = 4
    negative_slope: float = 0.1
    batch_size: int = 64
    forward_epochs: int = 120
    reverse_epochs: int = 80
    reverse_jcp_epochs: int = 40
    forward_lr: float = 0.002
    reverse_lr: float = 0.001
    reverse_jcp_lr: float = 0.0005
    forward_weight_decay: float = 1e-06
    reverse_weight_decay: float = 1e-06
    reverse_jcp_weight_decay: float = 1e-06
    reconstruction_weight: float = 1.0
    cycle_weight: float = 0.05
    probe_jcp_weight: float = 0.01
    jcp_num_probes_train: int = 1
    jcp_num_probes_eval: int = 2
    y_tilde_noise: float = 0.01
    gradient_clip: float = 5.0
    jcp_batch_subsample: int = 8
    recon_guard_factor: float = 1.005
    max_iterations: int = 80
    tolerance_eps: float = 0.12
    armijo_c: float = 0.0001
    max_backtracking_steps: int = 8
    rho: float = 0.4
    dipg_step_size: float = 1.0
    gd_step_size: float = 1.0
    gn_step_size: float = 1.0
    lm_step_size: float = 1.0
    lm_damping: float = 0.01
    lbfgs_lr: float = 1.0
    lbfgs_max_iter: int = 80
    lbfgs_history_size: int = 20
    lbfgs_tolerance_grad: float = 1e-07
    lbfgs_tolerance_change: float = 1e-09
    cg_max_iter: int = 30
    cg_tol: float = 1e-06
    eval_subset_rjcp: int = 24
    success_rmse_threshold: float = 0.1

class ConvResidualBlock(nn.Module):

    def __init__(self, channels: int, negative_slope: float):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='circular')
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='circular')
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.leaky_relu(self.conv1(x), negative_slope=self.negative_slope)
        z = self.conv2(z)
        return F.leaky_relu(x + z, negative_slope=self.negative_slope)

class ForwardCNN(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int, num_res_blocks: int, negative_slope: float):
        super().__init__()
        self.negative_slope = negative_slope
        self.entry = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, padding_mode='circular')
        self.blocks = nn.ModuleList([ConvResidualBlock(hidden_channels, negative_slope) for _ in range(num_res_blocks)])
        self.exit = nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1, padding_mode='circular')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.leaky_relu(self.entry(x), negative_slope=self.negative_slope)
        for block in self.blocks:
            z = block(z)
        return self.exit(z)

class ReverseCNN(nn.Module):

    def __init__(self, in_channels: int, hidden_channels: int, num_res_blocks: int, negative_slope: float):
        super().__init__()
        self.negative_slope = negative_slope
        self.entry = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, padding_mode='circular')
        self.blocks = nn.ModuleList([ConvResidualBlock(hidden_channels, negative_slope) for _ in range(num_res_blocks)])
        self.exit = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1, padding_mode='circular')

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        z = F.leaky_relu(self.entry(y), negative_slope=self.negative_slope)
        for block in self.blocks:
            z = block(z)
        return torch.sigmoid(self.exit(z))

class DeceptronAdvDiffModel(nn.Module):

    def __init__(self, x_channels: int, y_channels: int, hidden_channels: int, num_res_blocks: int, negative_slope: float):
        super().__init__()
        self.forward_map = ForwardCNN(x_channels, y_channels, hidden_channels, num_res_blocks, negative_slope)
        self.reverse_map = ReverseCNN(y_channels, hidden_channels, num_res_blocks, negative_slope)

    def f(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_map(x)

    def g(self, y: torch.Tensor) -> torch.Tensor:
        return self.reverse_map(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)

def single_sample_probe_jcp(model: DeceptronAdvDiffModel, x: torch.Tensor, num_probes: int=1) -> torch.Tensor:
    x_shape = tuple(x.shape)
    x_vec = x.reshape(-1)
    total = x_vec.new_tensor(0.0)

    def f_single(inp: torch.Tensor) -> torch.Tensor:
        inp_reshaped = inp.reshape(1, *x_shape)
        return model.f(inp_reshaped).reshape(-1)
    y0 = f_single(x_vec)

    def g_single(inp: torch.Tensor) -> torch.Tensor:
        inp_reshaped = inp.reshape(1, cfg.y_channels, cfg.nx, cfg.ny)
        return model.g(inp_reshaped).reshape(-1)
    for _ in range(num_probes):
        xi = torch.empty_like(x_vec).bernoulli_(0.5).mul_(2.0).sub_(1.0)
        _, jf_xi = jvp(f_single, (x_vec,), (xi,))
        _, jg_jf_xi = jvp(g_single, (y0,), (jf_xi,))
        total = total + torch.mean((jg_jf_xi - xi) ** 2)
    return total / num_probes

def phi_value(forward_model: nn.Module, x: torch.Tensor, y_target: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.mean((forward_model(x) - y_target) ** 2)

def phi_grad(forward_model: nn.Module, x: torch.Tensor, y_target: torch.Tensor):
    x_req = x.detach().clone().requires_grad_(True)
    residual = forward_model(x_req) - y_target
    phi = 0.5 * torch.mean(residual * residual)
    grad = torch.autograd.grad(phi, x_req)[0]
    return (phi.detach(), grad.detach(), residual.detach())

def normalized_residual(forward_model: nn.Module, x: torch.Tensor, y_target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((forward_model(x) - y_target) ** 2))

def clamp_box(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)

def armijo_accept(forward_model: nn.Module, x_t: torch.Tensor, p: torch.Tensor, y_target: torch.Tensor, rho: float, c: float):
    phi_t, grad_t, _ = phi_grad(forward_model, x_t, y_target)
    x_trial = clamp_box((1.0 - rho) * x_t + rho * (x_t + p))
    phi_trial = phi_value(forward_model, x_trial, y_target)
    rhs = phi_t + c * rho * torch.sum(grad_t * p)
    return (x_trial, phi_trial, rhs)

def jvp_forward(forward_model: nn.Module, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:

    def f_single(inp):
        return forward_model(inp)
    _, jv = jvp(f_single, (x,), (v,))
    return jv

def vjp_forward(forward_model: nn.Module, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    x_req = x.detach().clone().requires_grad_(True)
    y = forward_model(x_req)
    scalar = torch.sum(y * u)
    return torch.autograd.grad(scalar, x_req)[0]

def normal_matvec(forward_model: nn.Module, x: torch.Tensor, v: torch.Tensor, damping: float=0.0) -> torch.Tensor:
    jv = jvp_forward(forward_model, x, v)
    jt_j_v = vjp_forward(forward_model, x, jv)
    return jt_j_v / float(jv.numel()) + damping * v

def conjugate_gradient(matvec, b, max_iter=30, tol=1e-06):
    x = torch.zeros_like(b)
    r = b - matvec(x)
    p = r.clone()
    rs_old = torch.sum(r * r)
    for _ in range(max_iter):
        Ap = matvec(p)
        alpha = rs_old / torch.sum(p * Ap).clamp_min(1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.sum(r * r)
        if torch.sqrt(rs_new).item() < tol:
            break
        p = r + rs_new / rs_old.clamp_min(1e-12) * p
        rs_old = rs_new
    return x

def solve_dipg(model: DeceptronAdvDiffModel, y_target: torch.Tensor, x0: torch.Tensor, config: AdvDiffDegradedConfig, num_probes_eval: int=2) -> Dict:
    model.eval()
    x = x0.clone().to(device)
    accepted_steps = 0
    alpha_accept = []
    step_norm_accept = []
    cosine_accept = []
    residual_drop_accept = []
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, grad_t, residual_t = phi_grad(model.f, x, y_target)
        residual_before = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if residual_before <= config.tolerance_eps:
            break
        grad_flat = grad_t.reshape(-1)
        grad_norm = torch.norm(grad_flat).item()
        alpha = config.dipg_step_size
        accepted = False
        y_t = model.f(x)
        for _ in range(config.max_backtracking_steps + 1):
            y_proposed = y_t - alpha * residual_t
            x_proposed = model.g(y_proposed)
            p = x_proposed - x
            x_trial, phi_trial, rhs = armijo_accept(model.f, x, p, y_target, config.rho, config.armijo_c)
            if phi_trial <= rhs:
                step_flat = p.reshape(-1)
                step_norm = torch.norm(step_flat).item()
                cos_val = np.nan
                if grad_norm > 1e-12 and step_norm > 1e-12:
                    cos_val = torch.dot(step_flat, -grad_flat) / (torch.norm(step_flat) * torch.norm(grad_flat))
                    cos_val = float(cos_val.item())
                x = x_trial.detach()
                residual_after = normalized_residual(model.f, x, y_target).item()
                accepted = True
                accepted_steps += 1
                alpha_accept.append(alpha)
                step_norm_accept.append(step_norm)
                cosine_accept.append(cos_val)
                residual_drop_accept.append(residual_before - residual_after)
                break
            alpha *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    final_residual = normalized_residual(model.f, x, y_target).item()
    final_rjcp = float(single_sample_probe_jcp(model, x.detach().squeeze(0), num_probes=num_probes_eval).detach().item())
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(False), 'final_residual': final_residual, 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed, 'final_rjcp': final_rjcp, 'residual_drop_per_accept': float(np.mean(residual_drop_accept)) if len(residual_drop_accept) else np.nan, 'alpha_accept': float(np.mean(alpha_accept)) if len(alpha_accept) else np.nan, 'step_norm_accept': float(np.mean(step_norm_accept)) if len(step_norm_accept) else np.nan, 'cosine_with_neg_grad': float(np.mean(cosine_accept)) if len(cosine_accept) else np.nan}

def solve_gradient_descent(forward_model: nn.Module, y_target: torch.Tensor, x0: torch.Tensor, config: AdvDiffDegradedConfig) -> Dict:
    x = x0.clone().to(device)
    accepted_steps = 0
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, grad_t, residual_t = phi_grad(forward_model, x, y_target)
        residual_before = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if residual_before <= config.tolerance_eps:
            break
        alpha = config.gd_step_size
        accepted = False
        for _ in range(config.max_backtracking_steps + 1):
            p = -alpha * grad_t
            x_trial, phi_trial, rhs = armijo_accept(forward_model, x, p, y_target, config.rho, config.armijo_c)
            if phi_trial <= rhs:
                x = x_trial.detach()
                accepted = True
                accepted_steps += 1
                break
            alpha *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(False), 'final_residual': normalized_residual(forward_model, x, y_target).item(), 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed, 'final_rjcp': np.nan, 'residual_drop_per_accept': np.nan, 'alpha_accept': np.nan, 'step_norm_accept': np.nan, 'cosine_with_neg_grad': np.nan}

def solve_gauss_newton(forward_model: nn.Module, y_target: torch.Tensor, x0: torch.Tensor, config: AdvDiffDegradedConfig) -> Dict:
    x = x0.clone().to(device)
    accepted_steps = 0
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, _, residual_t = phi_grad(forward_model, x, y_target)
        residual_value = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if residual_value <= config.tolerance_eps:
            break
        rhs = -vjp_forward(forward_model, x, residual_t) / float(residual_t.numel())

        def A_fn(v):
            return normal_matvec(forward_model, x, v, damping=0.0)
        dx = conjugate_gradient(A_fn, rhs, max_iter=config.cg_max_iter, tol=config.cg_tol)
        alpha = config.gn_step_size
        accepted = False
        for _ in range(config.max_backtracking_steps + 1):
            p = alpha * dx
            x_trial, phi_trial, rhs_armijo = armijo_accept(forward_model, x, p, y_target, config.rho, config.armijo_c)
            if phi_trial <= rhs_armijo:
                x = x_trial.detach()
                accepted = True
                accepted_steps += 1
                break
            alpha *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(False), 'final_residual': normalized_residual(forward_model, x, y_target).item(), 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed, 'final_rjcp': np.nan, 'residual_drop_per_accept': np.nan, 'alpha_accept': np.nan, 'step_norm_accept': np.nan, 'cosine_with_neg_grad': np.nan}

def solve_lm(forward_model: nn.Module, y_target: torch.Tensor, x0: torch.Tensor, config: AdvDiffDegradedConfig) -> Dict:
    x = x0.clone().to(device)
    accepted_steps = 0
    t0 = time.perf_counter()
    for iteration in range(config.max_iterations):
        _, _, residual_t = phi_grad(forward_model, x, y_target)
        residual_value = torch.sqrt(torch.mean(residual_t * residual_t)).item()
        if residual_value <= config.tolerance_eps:
            break
        rhs = -vjp_forward(forward_model, x, residual_t) / float(residual_t.numel())

        def A_fn(v):
            return normal_matvec(forward_model, x, v, damping=config.lm_damping)
        dx = conjugate_gradient(A_fn, rhs, max_iter=config.cg_max_iter, tol=config.cg_tol)
        alpha = config.lm_step_size
        accepted = False
        for _ in range(config.max_backtracking_steps + 1):
            p = alpha * dx
            x_trial, phi_trial, rhs_armijo = armijo_accept(forward_model, x, p, y_target, config.rho, config.armijo_c)
            if phi_trial <= rhs_armijo:
                x = x_trial.detach()
                accepted = True
                accepted_steps += 1
                break
            alpha *= 0.5
        if not accepted:
            break
    elapsed = time.perf_counter() - t0
    return {'x_hat': x.detach().cpu(), 'iters': iteration + 1, 'success': float(False), 'final_residual': normalized_residual(forward_model, x, y_target).item(), 'accepted_frac': accepted_steps / max(iteration + 1, 1), 'time_sec': elapsed, 'final_rjcp': np.nan, 'residual_drop_per_accept': np.nan, 'alpha_accept': np.nan, 'step_norm_accept': np.nan, 'cosine_with_neg_grad': np.nan}

def solve_lbfgs(forward_model: nn.Module, y_target: torch.Tensor, x0: torch.Tensor, config: AdvDiffDegradedConfig) -> Dict:
    x = nn.Parameter(x0.clone().to(device).contiguous())
    y_target = y_target.to(device).contiguous()
    optimizer = torch.optim.LBFGS([x], lr=config.lbfgs_lr, max_iter=config.lbfgs_max_iter, history_size=config.lbfgs_history_size, tolerance_grad=config.lbfgs_tolerance_grad, tolerance_change=config.lbfgs_tolerance_change, line_search_fn='strong_wolfe')
    iteration_counter = {'n': 0}
    t0 = time.perf_counter()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        x_clamped = torch.clamp(x, 0.0, 1.0).contiguous()
        loss = 0.5 * torch.mean((forward_model(x_clamped) - y_target) ** 2)
        loss.backward()
        if x.grad is not None:
            x.grad = x.grad.contiguous()
        iteration_counter['n'] += 1
        return loss
    optimizer.step(closure)
    with torch.no_grad():
        x_final = torch.clamp(x.detach(), 0.0, 1.0).contiguous()
    elapsed = time.perf_counter() - t0
    return {'x_hat': x_final.cpu(), 'iters': iteration_counter['n'], 'success': float(False), 'final_residual': normalized_residual(forward_model, x_final, y_target).item(), 'accepted_frac': 1.0, 'time_sec': elapsed, 'final_rjcp': np.nan, 'residual_drop_per_accept': np.nan, 'alpha_accept': np.nan, 'step_norm_accept': np.nan, 'cosine_with_neg_grad': np.nan}