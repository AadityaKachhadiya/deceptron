import unittest
from pathlib import Path
import ast
import torch
from torch import nn
from models import ForwardSurrogate, ReverseSurrogate
from solvers import bind
from baselines import DeepPrediction, coordinates
from rollout import operators


class ScriptTests(unittest.TestCase):
    def test_observations_ignore_default_device(self):
        import numpy as np
        from data import Cases

        cases = Cases.__new__(Cases)
        cases.resolution = 64
        cases.ids = np.array([[0, 1, 2]])
        cases.offsets = np.array([[0.071960, 0.143920]])
        cases.obs = dict(
            noise_seed=20261116,
            noise_std_by_component=[0.02, 0.03, 0.04],
            plane_indices=[1, 2],
        )
        cases.planes = np.ones((1, 3, 2, 4, 4), dtype=np.float32)
        cases.frame = lambda _: np.ones((3, 4, 4, 4), dtype=np.float32)
        previous = torch.get_default_device()
        try:
            torch.set_default_device("cpu")
            expected = cases[0]
            # A non-CPU default exposes the same placement bug without requiring CUDA.
            torch.set_default_device("meta")
            actual = cases[0]
        finally:
            torch.set_default_device(previous)
        for a, b in zip(actual, expected):
            self.assertEqual(a.device.type, "cpu")
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_surrogate_shapes(self):
        f = ForwardSurrogate(2)
        g = ReverseSurrogate(2)
        x = torch.randn(1, 3, 4, 4, 4)
        lags = torch.zeros(1, 2)
        y = f(x, lags)
        self.assertEqual(y.shape, (1, 2, 3, 4, 4, 4))
        self.assertEqual(g(y, lags).shape, x.shape)

    def test_extracted_solvers(self):
        def forward(x, lags):
            return torch.stack((x, x), dim=1)

        class Reverse(nn.Module):
            def forward(self, pair, lags):
                return pair[:, 0]

        settings = dict(
            measurement_rmse_target=0.005,
            max_outer_steps=16,
            max_backtracks=8,
            dipg_alpha0=1.6,
            dipg_relaxation=0.4,
            armijo_c=1e-4,
        )
        x = torch.zeros(1, 3, 2, 2, 2)
        obs = torch.full_like(x, 0.2)
        lags = torch.zeros(1, 2)
        for n in [64, 128]:
            dipg, lm = bind(forward, n, 1.0, settings)
            a = (
                dipg(x, lags, obs, Reverse())
                if n == 128
                else dipg(x, lags, obs, Reverse(), 0.005)
            )
            with torch.no_grad():
                b = (
                    lm(x, lags, obs, 0.01)
                    if n == 128
                    else lm(x, lags, obs, 0.01, 0.005)
                )
            self.assertLessEqual(float((a[0] - obs).square().mean().sqrt()), 0.005)
            self.assertLessEqual(float((b[0] - obs).square().mean().sqrt()), 0.005)

    def test_cached_deeponet_arithmetic(self):
        class FakeDeep(nn.Module):
            def __init__(self):
                super().__init__()
                self.branch = nn.Sequential(nn.Flatten(), nn.Linear(5 * 4**3, 9))
                self.trunk = nn.Linear(24, 3)
                self.activation_trunk = torch.tanh
                self.b = nn.ParameterList(
                    [nn.Parameter(torch.randn(())) for _ in range(3)]
                )

            def forward(self, pair):
                x, q = pair
                return torch.einsum(
                    "bcr,nr->bnc",
                    self.branch(x).reshape(-1, 3, 3),
                    torch.tanh(self.trunk(q)),
                ) + torch.stack(list(self.b))

        model = FakeDeep().eval()
        runner = DeepPrediction(model, 4, 3, torch.device("cpu"), chunk_size=17)
        obs = torch.randn(1, 3, 4, 4, 4)
        lags = torch.randn(1, 2)
        runner.check(obs, lags)
        self.assertEqual(runner(obs, lags).shape, obs.shape)

    def test_constant_velocity_rollout(self):
        op = operators(8, 0.0022, torch.device("cpu"))
        x = torch.zeros(3, 8, 8, 8)
        x[0] = 0.25
        h = op["projected_fft"](x)
        final = op["advance"](h, 0.01, 0.0025)
        torch.testing.assert_close(final, h)

    def test_viscous_vortex(self):
        import math

        n = 8
        axis = torch.arange(n) * 2 * math.pi / n
        z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
        u = torch.stack((x.sin() * y.cos(), -x.cos() * y.sin(), torch.zeros_like(x)))
        nu = 0.0022
        duration = 0.01
        op = operators(n, nu, torch.device("cpu"))
        initial = op["projected_fft"](u)
        final = op["advance"](initial, duration, 0.0025)
        torch.testing.assert_close(
            final, initial * math.exp(-2 * nu * duration), rtol=2e-5, atol=2e-7
        )

    def test_python_sources(self):
        for f in Path(__file__).parent.rglob("*.py"):
            ast.parse(f.read_text())


if __name__ == "__main__":
    unittest.main()
