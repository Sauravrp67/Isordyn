"""Unmodified upstream inference with explicit noise and checkpoint processors."""

import math
from pathlib import Path
from unittest.mock import patch

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import (
    PolicyProcessorPipeline,
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from safetensors.torch import load_model

BUDGETS = (1, 2, 4, 6, 10)


def configure_reproducibility(seed=0):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class SmolVLAAdapter:
    def __init__(
        self,
        checkpoint="artifacts/checkpoint",
        vlm="artifacts/vlm",
        device="cuda",
        precision="checkpoint",
    ):
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.device = "cpu"
        # Preserve checkpoint load_vlm_weights=True: upstream uses it to set VLM BF16.
        # Skipping the base load changes vision dtype even when final weights are complete.
        config.vlm_model_name = str(Path(vlm).resolve())
        self.policy = SmolVLAPolicy(config).eval()
        if precision not in ("checkpoint", "fp32"):
            raise ValueError("Unknown model precision contract")
        if precision == "fp32":
            # Promote BEFORE loading to avoid rounding FP32 checkpoint weights
            # through the upstream VLM constructor's BF16 modules.
            self.policy.float()
        # Match upstream default loading: allow module-directed dtype conversion,
        # but reject every missing/unexpected key instead of merely logging it.
        missing, unexpected = load_model(
            self.policy, str(Path(checkpoint) / "model.safetensors"), strict=False
        )
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: {missing=}, {unexpected=}")
        self.loading = {
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
        }
        self.parameter_dtypes = {}
        for parameter in self.policy.parameters():
            dtype = str(parameter.dtype)
            self.parameter_dtypes[dtype] = (
                self.parameter_dtypes.get(dtype, 0) + parameter.numel()
            )
        self.policy.requires_grad_(False).to(device)
        self.policy.config.device = device
        self.device = device
        self.pre = PolicyProcessorPipeline.from_pretrained(
            checkpoint,
            config_filename="policy_preprocessor.json",
            overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": config.vlm_model_name},
            },
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        self.post = PolicyProcessorPipeline.from_pretrained(
            checkpoint,
            config_filename="policy_postprocessor.json",
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )

    def noise(self, seed):
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        cfg = self.policy.config
        return torch.randn(
            (1, cfg.chunk_size, cfg.max_action_dim),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )

    @torch.inference_mode()
    def predict(self, observation, steps, noise):
        if steps not in BUDGETS:
            raise ValueError(f"Invalid budget: {steps}")
        if tuple(noise.shape) != (
            1,
            self.policy.config.chunk_size,
            self.policy.config.max_action_dim,
        ):
            raise ValueError("Unexpected noise shape")
        self.policy.config.num_steps = int(steps)
        batch = self.pre(dict(observation))
        normalized = self.policy.predict_action_chunk(batch, noise=noise)
        actions = self.post(normalized)
        if actions.shape != (1, 50, 7) or not torch.isfinite(actions).all():
            raise RuntimeError("Invalid action output")
        return actions, normalized


class _CountedVelocity:
    def __init__(self, velocity):
        self.velocity = velocity
        self.calls = 0

    def __call__(self, state, time):
        self.calls += 1
        return self.velocity(state, time)


class _SolverPatch:
    def __init__(self, solve):
        self.solve = solve
        self.latent = None
        self.calls = 0

    def __call__(self, velocity, initial, num_steps, **kwargs):
        if kwargs.get("rtc_enabled") or kwargs.get("rtc_processor") is not None:
            raise ValueError("RTC is outside this execution contract")
        counted = _CountedVelocity(velocity)
        self.latent = self.solve(counted, initial)
        self.calls = counted.calls
        return self.latent


class _ConfiguredIntegration:
    def __init__(self, evaluations, solver):
        self.evaluations = evaluations
        self.solver = solver

    def __call__(self, velocity, initial):
        return integrate(velocity, initial, self.evaluations, self.solver)


class _StageEvaluator:
    def __init__(self, velocity, trace):
        self.velocity = velocity
        self.trace = trace
        self.calls = 0

    def __call__(self, state, time, interval, stage):
        value = self.velocity(state, time)
        self.calls += 1
        if self.trace is not None:
            self.trace(
                dict(
                    interval=interval,
                    stage=stage,
                    nfe=self.calls,
                    time=time.detach().clone(),
                    state=state.detach().clone(),
                    velocity=value.detach().clone(),
                )
            )
        return value


@torch.inference_mode()
def predict_custom(adapter, observation, noise, solve):
    """Study-only solver injection with actual NFE and full latent endpoint.

    ``solve(velocity, initial)`` uses a fixed integration rule. The
    processor boundary and source-noise immutability are checked on every call.
    """
    original = noise.clone()
    replacement = _SolverPatch(solve)
    with patch(
        "lerobot.policies.smolvla.modeling_smolvla.euler_integrate", replacement
    ):
        normalized = adapter.policy.predict_action_chunk(
            adapter.pre(dict(observation)), noise=noise
        )
    normalized = normalized.clone()
    actions = adapter.post(normalized.clone())
    if (
        replacement.latent is None
        or replacement.calls == 0
        or actions.shape != (1, 50, 7)
        or not torch.equal(noise, original)
        or not all(
            torch.isfinite(x).all()
            for x in (actions, normalized, replacement.latent)
        )
    ):
        raise RuntimeError("Custom solver/output/noise contract failed")
    return actions, normalized, replacement.latent, replacement.calls


@torch.inference_mode()
def predict_counted(adapter, observation, noise, solver, evaluations):
    """Count actual expert calls, including uniform Euler and dense references."""
    replacement = _SolverPatch(_ConfiguredIntegration(evaluations, solver))
    with patch(
        "lerobot.policies.smolvla.modeling_smolvla.euler_integrate", replacement
    ):
        normalized = adapter.policy.predict_action_chunk(
            adapter.pre(dict(observation)), noise=noise
        )
    actions = adapter.post(normalized)
    if (
        replacement.calls != evaluations
        or actions.shape != (1, 50, 7)
        or not torch.isfinite(actions).all()
    ):
        raise RuntimeError("Solver/output contract failed")
    return actions, normalized, replacement.calls


STAGES = {
    "euler": 1,
    "ab2": 1,
    "midpoint": 2,
    "heun": 2,
    "power_half": 1,
    "power_two": 1,
    "rk4": 4,
    "rk2": 2,
}


def grid_nodes(nfe, method):
    """Historical grids: (1-k/K)**gamma; gamma>1 clusters near zero."""
    if type(nfe) is not int or nfe < 1:
        raise ValueError("NFE must be a positive integer")
    if method not in STAGES or nfe % STAGES[method]:
        raise ValueError("Unknown method or incompatible NFE")
    intervals = nfe // STAGES[method]
    power = {"power_half": 0.5, "power_two": 2.0}.get(method, 1.0)
    return [(1.0 - k / intervals) ** power for k in range(intervals + 1)]


def validate_nodes(nodes, intervals):
    nodes = tuple(float(t) for t in nodes)
    if (
        len(nodes) != intervals + 1
        or nodes[0] != 1.0
        or nodes[-1] != 0.0
        or not all(math.isfinite(t) for t in nodes)
        or not all(a > b for a, b in zip(nodes, nodes[1:]))
    ):
        raise ValueError(
            "Grid must strictly descend from one to zero with NFE-compatible length"
        )
    return nodes


def integrate(velocity, noise, nfe, method, *, nodes=None, trace=None, alpha=None):
    """Optional callback gets detached stage copies; default arithmetic is unchanged.

    Explicit nodes define a new execution contract (last-bit differences from
    upstream's constant-dt arithmetic are possible). Variable-step AB2 uses the
    previous signed interval. Time tensors retain upstream's FP32 convention.
    """
    if method == "rk2":
        if alpha is None or not math.isfinite(alpha) or not 0.5 <= alpha <= 1.0:
            raise ValueError("RK2 alpha must be finite and in [0.5, 1]")
        # Preserve historical floating-point operation order at both endpoints.
        if alpha in (0.5, 1.0):
            return integrate(
                velocity,
                noise,
                nfe,
                "midpoint" if alpha == 0.5 else "heun",
                nodes=nodes,
                trace=trace,
            )
    elif alpha is not None:
        raise ValueError("alpha is only defined for rk2")
    grid_nodes(nfe, method)  # Validate even when legacy arithmetic is requested.
    intervals = nfe // STAGES[method]
    if nodes is not None:
        nodes = validate_nodes(nodes, intervals)
    previous_dt = None
    evaluate = _StageEvaluator(velocity, trace)
    power = {"power_half": 0.5, "power_two": 2.0}.get(method, 1.0)
    x, previous = noise, None
    for i in range(intervals):
        # Match upstream uniform arithmetic exactly, including Python float dt.
        t = (
            1.0 + i * (-1.0 / intervals)
            if power == 1.0
            else (1.0 - i / intervals) ** power
        )
        dt = (
            -1.0 / intervals
            if power == 1.0
            else (1.0 - (i + 1) / intervals) ** power - t
        )
        if nodes is not None:
            t, dt = nodes[i], nodes[i + 1] - nodes[i]
        time = torch.full(
            (noise.shape[0],), t, dtype=torch.float32, device=noise.device
        )
        v = evaluate(x, time, i, 0)
        if method == "midpoint":
            vm = evaluate(x + (dt / 2) * v, torch.full_like(time, t + dt / 2), i, 1)
            x = x + dt * vm
        elif method == "heun":
            ve = evaluate(x + dt * v, torch.full_like(time, t + dt), i, 1)
            x = x + (dt / 2) * (v + ve)
        elif method == "rk2":
            v2 = evaluate(
                x + (alpha * dt) * v, torch.full_like(time, t + alpha * dt), i, 1
            )
            weight = 1.0 / (2.0 * alpha)
            x = x + dt * ((1.0 - weight) * v + weight * v2)
        elif method == "rk4":
            v2 = evaluate(x + dt / 2 * v, torch.full_like(time, t + dt / 2), i, 1)
            v3 = evaluate(x + dt / 2 * v2, torch.full_like(time, t + dt / 2), i, 2)
            v4 = evaluate(x + dt * v3, torch.full_like(time, t + dt), i, 3)
            x = x + dt / 6 * (v + 2 * v2 + 2 * v3 + v4)
        elif method == "ab2" and previous is not None:
            ratio = dt / previous_dt if nodes is not None else 1.0
            x = x + dt * ((1 + ratio / 2) * v - ratio / 2 * previous)
        else:
            x = x + dt * v
        previous = v
        previous_dt = dt
    return x
