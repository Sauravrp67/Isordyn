"""Synthetic analytic ODE fixtures, not research measurements."""

import math
import pytest
import torch
from policy import integrate
from lerobot.policies.common.flow_matching import euler_integrate


@pytest.mark.parametrize(
    "method", ["euler", "ab2", "midpoint", "heun", "power_half", "power_two"]
)
@pytest.mark.parametrize("nfe", [2, 4])
def test_constant_velocity_sign_call_count_and_noise(method, nfe):
    calls = []
    noise = torch.ones(1, 3, 2)

    def velocity(x, t):
        calls.append(t.clone())
        assert ((t >= 0) & (t <= 1)).all()
        return torch.full_like(x, 2.0)

    result = integrate(velocity, noise, nfe, method)
    torch.testing.assert_close(result, -noise)
    assert len(calls) == nfe and torch.equal(noise, torch.ones_like(noise))


@pytest.mark.parametrize("method", ["ab2", "midpoint", "heun"])
def test_second_order_convergence_on_linear_ode(method):
    noise = torch.ones(1, 1, 1, dtype=torch.float64)
    errors = [
        abs(integrate(lambda x, t: x, noise, n, method).item() - math.exp(-1))
        for n in [32, 64]
    ]
    assert 3.7 < errors[0] / errors[1] < 4.3


def test_uniform_euler_exact_upstream_parity():

    noise = torch.randn(2, 4, 3)
    velocity = lambda x, t: 0.3 * x + t[:, None, None]
    for n in [2, 4, 10, 40]:
        assert torch.equal(
            integrate(velocity, noise, n, "euler"), euler_integrate(velocity, noise, n)
        )


def test_invalid_method_and_nfe():
    v = lambda x, t: x
    noise = torch.ones(1, 1, 1)
    for n, method in [(0, "euler"), (3, "heun"), (3, "midpoint"), (2, "unknown")]:
        with pytest.raises(ValueError):
            integrate(v, noise, n, method)
