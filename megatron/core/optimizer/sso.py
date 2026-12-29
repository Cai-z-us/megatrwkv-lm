# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Spectral Sphere Optimizer with batched Newton–Schulz matrix-sign iterations."""

import math
from contextlib import contextmanager
from functools import lru_cache

import torch
from torch.optim.optimizer import ParamsT

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_pg_rank, get_pg_size, is_torch_min_version

# Polar Express (arXiv:2505.16932), with the safety factor applied in _coefficients.
_POLAR_EXPRESS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)

# Numerical coefficients from
# https://github.com/Triang-jyed-driung/i8muon/blob/master/coefficients/int8_safe.json
# (blob 328456a8b5e269eb7646b45c335a02414099fd99). Safety scaling is included.
_INT8_SAFE = (
    (5.8918421975177555, -16.720493089530553, 11.910583457755012),
    (2.494310935454493, -3.412126511826868, 1.2164669452497787),
    (3.5701187094532, -4.7395286854633145, 1.6544471296026368),
    (2.560082131384165, -3.449401536069734, 1.2608927815298547),
    (3.8985650931142084, -7.180169545826712, 4.424064562981702),
)

_NS_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _validate_sso_options(options, *, prefix=""):
    """Validate optimizer groups and the corresponding prefixed training config."""
    choices = {
        "radius_mode": ("spectral_mup", "identity", "initialize"),
        "scale_mode": ("spectral_mup", "align_adamw_rms", "shape_scaling"),
        "retract_mode": ("hard", "dynamic"),
        "coefficient_type": ("polar_express", "int8_safe"),
        "ns_precision": (*_NS_DTYPES, "int8"),
        "tp_mode": ("duplicated", "blockwise"),
        "scalar_optimizer": ("adam", "lion"),
    }
    for name, allowed in choices.items():
        key = prefix + name
        if key not in options:
            continue
        if options[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")

    for name in ("power_iteration_steps", "msign_steps", "solver_max_iterations"):
        key = prefix + name
        value = options[key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if options[prefix + "coefficient_type"] == "int8_safe" and options[prefix + "msign_steps"] < 5:
        raise ValueError(f"{prefix}msign_steps must be at least 5 for int8_safe")

    for name, minimum, inclusive in (
        ("solver_tol", 0.0, False),
        ("radius_scaler", 0.0, False),
        ("retract_alpha", 0.0, True),
        ("gram_aspect_threshold", 1.0, True),
        ("extra_scale_factor", 0.0, True),
        ("eps", 0.0, False),
        ("lr", 0.0, True),
        ("weight_decay", 0.0, True),
    ):
        key = prefix + name
        if key not in options:
            continue
        value = options[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < minimum
            or (not inclusive and value == minimum)
        ):
            operator = ">=" if inclusive else ">"
            raise ValueError(f"{key} must be finite and {operator} {minimum}")
    momentum = options[prefix + "momentum"]
    if type(momentum) not in (int, float) or not 0.0 <= momentum < 1.0:
        raise ValueError(f"{prefix}momentum must be in [0, 1)")
    reset = options[prefix + "gram_reset"]
    if not isinstance(reset, str) or not reset or set(reset) - {"0", "1"}:
        raise ValueError(f"{prefix}gram_reset must be a nonempty binary mask")
    for name in ("nesterov", "use_gram", "fp16_first", "split_qkv", "use_decoupled_weight_decay"):
        key = prefix + name
        if key in options and not isinstance(options[key], bool):
            raise ValueError(f"{key} must be a boolean")


@lru_cache(maxsize=32)
def _coefficients(kind, steps):
    if kind == "int8_safe":
        return _INT8_SAFE[:2] + (_INT8_SAFE[2],) * (steps - 4) + _INT8_SAFE[3:]
    scaled = tuple((a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in _POLAR_EXPRESS[:-1])
    return scaled[:steps] + (_POLAR_EXPRESS[-1],) * max(0, steps - len(scaled))


def _normalize(x, eps):
    x = x.float()
    return x / torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp_min(eps)


def _quantize(x):
    scale = x.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12) / 127
    return (x / scale).round().clamp_(-127, 127).to(torch.int8), scale


# PyTorch exposes INT8 GEMM as a matrix-only op. vmap avoids a Python loop over experts.
_vmapped_int_mm = torch.vmap(torch._int_mm)


def _int_bmm(a, b):
    if a.size(0) == 1:
        return torch._int_mm(a[0], b[0]).unsqueeze(0)
    return _vmapped_int_mm(a, b)


def _int8_stage(x, a, b, c):
    qx, sx = _quantize(x)
    qx = qx.contiguous()
    gram = _int_bmm(qx, qx.mT).float() * sx.square()
    diag = x.square().sum(dim=-1, keepdim=True)
    gram.diagonal(dim1=-2, dim2=-1).zero_()
    qg, sg = _quantize(gram)
    # (D + G)^2 = D^2 + DG + GD + G^2. Quantize only the off-diagonal parts.
    gram_sq = _int_bmm(qg.contiguous(), qg.mT).float() * sg.square()
    diag_sq = diag.square() + gram.square().sum(dim=-1, keepdim=True)
    gram_sq.diagonal(dim1=-2, dim2=-1).zero_()
    off_poly = b * gram + c * gram_sq + c * (diag + diag.mT) * gram
    qp, sp = _quantize(off_poly)
    product = _int_bmm(qp.contiguous(), qx.mT.contiguous().mT).float() * (sp * sx)
    return product + (a + b * diag + c * diag_sq) * x


@contextmanager
def _spectral_precision(device_type):
    """Keep Gram recurrences and the tangent constraint out of autocast and TF32."""
    precision = torch.get_float32_matmul_precision()
    with torch.autocast(device_type, enabled=False):
        if precision == "highest":
            yield
        else:
            torch.set_float32_matmul_precision("highest")
            try:
                yield
            finally:
                torch.set_float32_matmul_precision(precision)


def _matrix_sign(x, group):
    """Approximate the polar factor of each matrix in a batch."""
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    short, long = x.shape[-2:]
    gram_form = group["use_gram"] and long / short >= group["gram_aspect_threshold"]
    precision = group["ns_precision"]
    int8 = (
        precision == "int8"
        and not gram_form
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) >= (7, 5)
        and short > 16
        and short % 8 == 0
        and long % 8 == 0
    )
    dtype = torch.float16 if precision == "int8" else _NS_DTYPES[precision]
    x = _normalize(x, group["eps"])
    if int8 and (short % 16 or long % 16):
        # cuBLASLt can require 16-element leading dimensions for rectangular INT8
        # GEMMs even when PyTorch accepts dimensions divisible by eight.
        x = torch.nn.functional.pad(x, (0, (-long) % 16, 0, (-short) % 16))
    if not int8 or group["fp16_first"]:
        x = x.to(dtype)
    coefficients = _coefficients(group["coefficient_type"], group["msign_steps"])

    if gram_form:
        accumulator = None
        reset = group["gram_reset"]
        for i, (a, b, c) in enumerate(coefficients):
            if accumulator is None:
                # Rounding a nearly singular Gram matrix to BF16 can introduce
                # negative eigenvalues that the polynomial repeatedly amplifies.
                # Keep the small recurrence in FP32, including its initial product.
                if x.is_cuda and dtype != torch.float32 and is_torch_min_version("2.9"):
                    gram = torch.bmm(x, x.mT, out_dtype=torch.float32)
                else:
                    gram = x.float()
                    gram = gram.bmm(gram.mT)
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            poly.diagonal(dim1=-2, dim2=-1).add_(a)
            accumulator = poly if accumulator is None else poly.bmm(accumulator)
            if i == len(coefficients) - 1 or reset[i % len(reset)] == "1":
                # Apply before rounding: large coefficients on near-null
                # directions must cancel, especially at a Gram reset.
                x = accumulator.bmm(x.float()).to(dtype)
                accumulator = None
            else:
                gram = poly.bmm(gram).bmm(poly.mT)
    else:
        for i, (a, b, c) in enumerate(coefficients):
            if int8 and (i > 0 or not group["fp16_first"]):
                x = _int8_stage(x.float(), a, b, c)
            else:
                gram = x.bmm(x.mT)
                poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                x = torch.baddbmm(x, poly, x, beta=a)
    if int8:
        x = x[:, :short, :long]
    return x.mT if transpose else x


def _solve_tangent(momentum, u, v, prev_lambda, group, has_momentum=None, *, diagnostics=None):
    """Solve u.T @ sign(M + lambda * u @ v.T) @ v = 0 for each unit-norm M.

    Quantized matrix signs are discontinuous in lambda. At their resolution,
    solve the piecewise linear interpolant of the two bracketing polar factors
    in FP32. A convex combination preserves their spectral norm bound.
    """
    if has_momentum is None:
        has_momentum = momentum.ne(0).any(dim=(-2, -1))
    theta = u.bmm(v.mT)
    tol = group["solver_tol"]

    def residual(phi):
        return u.mT.bmm(phi.float().bmm(v)).flatten()

    def evaluate(multiplier):
        phi = _matrix_sign(torch.addcmul(momentum, multiplier[:, None, None], theta), group)
        return phi, residual(phi)

    # In bases starting with u and v, the multiplier changes only entry (0, 0).
    # Once it dominates the rest of its row and column, the polar factor has
    # the same sign there: replacing that row and column by a signed unit
    # entry would otherwise increase the polar objective. Check the bracket
    # explicitly since Newton-Schulz only approximates the polar factor.
    column = momentum.bmm(v)
    row = momentum.mT.bmm(u)
    center = -u.mT.bmm(column).flatten()
    width = column.norm(dim=(-2, -1)) + row.norm(dim=(-2, -1))
    lower, upper = center - width, center + width
    a = torch.where(has_momentum, prev_lambda.clamp(lower, upper), 0.0)
    phi_a, fa = evaluate(a)
    pending = has_momentum & (fa.abs() > tol)
    iterations = torch.zeros_like(a, dtype=torch.int32)
    # Only CPU may branch on tensor values. CUDA uses the same fixed schedule
    # in eager mode and during graph capture.
    if not momentum.is_cuda and not pending.any():
        b, phi_b, fb = a, phi_a, fa
    else:
        b = torch.where(pending, torch.where(fa > 0, lower, upper), a)
        phi_b, fb = evaluate(b)
    bracketed = (fa * fb) <= 0
    # Refine to one ulp relative to the row/column scale (initial span <= 2 * width).
    resolution = torch.finfo(phi_a.dtype).eps
    refinements = max(0, math.ceil(-math.log2(max(tol, resolution / 2))))
    for _ in range(min(group["solver_max_iterations"], refinements)):
        active = pending & bracketed & (fb.abs() > tol)
        if not momentum.is_cuda and not active.any():
            break
        mid = (a + b) * 0.5
        phi, fm = evaluate(mid)
        same_side = (fa > 0) == (fm > 0)
        move_a = active & same_side
        move_b = active & ~same_side
        a, fa = torch.where(move_a, mid, a), torch.where(move_a, fm, fa)
        b, fb = torch.where(move_b, mid, b), torch.where(move_b, fm, fb)
        phi_a = torch.where(move_a[:, None, None], phi, phi_a)
        phi_b = torch.where(move_b[:, None, None], phi, phi_b)
        del phi
        iterations += active
        pending = pending & (fa.abs() > tol)

    sample_error = torch.minimum(fa.abs(), fb.abs())
    interpolate = bracketed & (sample_error > tol) & (iterations == refinements)
    fraction = torch.where(interpolate, fa / (fa - fb), (fb.abs() < fa.abs()).float())
    multiplier = torch.lerp(a, b, fraction)
    phi = phi_a.float().lerp_(phi_b.float(), fraction[:, None, None])
    del phi_a, phi_b
    value = residual(phi)
    fallback = has_momentum & ~(value.abs() <= tol)
    # Project the best available direction on failure. A nonfinite polar
    # factor has no usable direction, so project the normalized momentum.
    phi = torch.where(torch.isfinite(value)[:, None, None], phi, momentum)
    phi.addcmul_(torch.where(fallback, residual(phi), 0.0)[:, None, None], theta, value=-1)
    if diagnostics is not None:
        diagnostics.update(
            solver_active=has_momentum,
            solver_iterations=iterations,
            solver_sample_residual=sample_error,
            solver_interpolated=interpolate,
            solver_residual=value.abs(),
            solver_fallback=fallback,
            tangent_residual=residual(phi).abs(),
        )
    return phi, multiplier.masked_fill(fallback, 0.0)


def _initial_direction(weight):
    """Get the dominant right singular direction once, including for clustered spectra."""
    weight = weight.float()
    wide = weight.size(-2) < weight.size(-1)
    x = weight if wide else weight.mT
    _, vectors = torch.linalg.eigh(x.bmm(x.mT))
    direction = vectors[..., -1:]
    if wide:
        direction = _normalize(weight.mT.bmm(direction), torch.finfo(weight.dtype).tiny)
        # A zero matrix has no preferred direction. Keep a unit vector for warm starts.
        direction = torch.where(
            direction.abs().amax(dim=-2, keepdim=True) > 0,
            direction,
            1.0 / math.sqrt(weight.size(-1)),
        )
    return direction


def _power_iteration(weight, v, steps):
    """Track the stronger of the warm start and an independent row direction."""
    tiny = torch.finfo(torch.float32).tiny
    weight = weight.float()
    # A new leading right singular vector can be orthogonal to the old one.
    # Seed a second column from the largest row residual without forming W - Wvv.T.
    residual_sq = weight.norm(dim=-1).square() - weight.bmm(v).squeeze(-1).square()
    row = residual_sq.argmax(dim=-1, keepdim=True)
    probe = weight.gather(1, row.unsqueeze(-1).expand(-1, 1, weight.size(-1))).mT
    probe = probe - v * v.mT.bmm(probe)
    v = torch.cat((v, probe), dim=-1)
    for _ in range(steps):
        u = torch.nn.functional.normalize(weight.bmm(v), dim=-2, eps=tiny)
        next_v = torch.nn.functional.normalize(weight.mT.bmm(u), dim=-2, eps=tiny)
        # For zero weights the first column retains the unit warm start.
        v = torch.where(next_v.abs().amax(dim=-2, keepdim=True) > 0, next_v, v)
    wv = weight.bmm(v)
    sigma, best = wv.norm(dim=-2, keepdim=True).max(dim=-1, keepdim=True)
    wv = wv.gather(-1, best.expand(-1, wv.size(-2), -1))
    v = v.gather(-1, best.expand(-1, v.size(-2), -1))
    return sigma.flatten(), wv / sigma.clamp_min(tiny), v


def _gather(x, group, dim, stride=1):
    x = x.contiguous()
    shards = [torch.empty_like(x) for _ in range(get_pg_size(group))]
    torch.distributed.all_gather(shards, x, group=group)
    if stride > 1:
        shards = [
            chunk
            for ranks in zip(*(shard.chunk(stride, dim) for shard in shards))
            for chunk in ranks
        ]
    return torch.cat(shards, dim=dim)


def _local_shard(x, group, dim, stride=1):
    size, rank = get_pg_size(group), get_pg_rank(group)
    shards = x.chunk(size * stride, dim)[rank::size]
    return shards[0] if stride == 1 else torch.cat(shards, dim=dim)


def _qkv_group_rows(qkv, rows):
    if (
        not isinstance(qkv, (list, tuple))
        or not qkv
        or any(type(size) is not int or size <= 0 for size in qkv)
    ):
        raise ValueError("SSO qkv_split_shapes must contain positive integers")
    group_rows = sum(qkv)
    if rows % group_rows != 0:
        raise ValueError(f"SSO QKV matrix has {rows} rows, which is not divisible by {group_rows}")
    return group_rows


class SpectralSphereOptimizer(torch.optim.Optimizer):
    """Apply spectral retraction and tangent updates to matrices and matrix batches.

    For fused QKV, each projection has its own spectral state. Duplicated TP
    reconstructs the logical matrix; blockwise TP uses per-rank matrix blocks.
    GTP rematerialization shards are reconstructed before either TP mode.
    """

    shard_local_state_keys = ("prev_lambda", "power_iter_v", "target_radius")

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        momentum: float = 0.9,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        use_decoupled_weight_decay: bool = True,
        eps: float = 1e-7,
        power_iteration_steps: int = 5,
        msign_steps: int = 8,
        solver_tol: float = 1e-6,
        solver_max_iterations: int = 20,
        radius_mode: str = "spectral_mup",
        radius_scaler: float = 1.0,
        scale_mode: str = "spectral_mup",
        retract_mode: str = "hard",
        retract_alpha: float = 0.05,
        coefficient_type: str = "polar_express",
        ns_precision: str = "bf16",
        use_gram: bool = True,
        gram_aspect_threshold: float = 5.0,
        gram_reset: str = "00100",
        fp16_first: bool = True,
        split_qkv: bool = False,
        is_qkv_fn=None,
        qkv_split_shapes=None,
        tp_mode: str = "duplicated",
        extra_scale_factor: float = 1.0,
        pg_collection: ProcessGroupCollection | None = None,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            eps=eps,
            power_iteration_steps=power_iteration_steps,
            msign_steps=msign_steps,
            solver_tol=solver_tol,
            solver_max_iterations=solver_max_iterations,
            radius_mode=radius_mode,
            radius_scaler=radius_scaler,
            scale_mode=scale_mode,
            retract_mode=retract_mode,
            retract_alpha=retract_alpha,
            coefficient_type=coefficient_type,
            ns_precision=ns_precision,
            use_gram=use_gram,
            gram_aspect_threshold=gram_aspect_threshold,
            gram_reset=gram_reset,
            fp16_first=fp16_first,
            split_qkv=split_qkv,
            tp_mode=tp_mode,
            extra_scale_factor=extra_scale_factor,
        )
        _validate_sso_options(defaults)
        self.pg_collection = pg_collection
        self.is_qkv_fn = is_qkv_fn or (lambda p: getattr(p, "is_qkv", False))
        self.qkv_split_shapes = qkv_split_shapes
        self._cold_params: set[torch.Tensor] = set()
        self._diagnostics: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        super().__init__(params, defaults)
        for group in self.param_groups:
            _validate_sso_options(group)

    def _layout(self, p, group):
        expert = getattr(p, "expert_tp", not getattr(p, "allreduce", True))
        tp = getattr(self.pg_collection, "expt_tp" if expert else "tp", None)
        dim = getattr(p, "partition_dim", -1)
        if group["tp_mode"] == "blockwise" or dim is None or dim == -1 or get_pg_size(tp) == 1:
            tp, dim = None, 0
        gtp = None
        pad = 0
        if getattr(p, "is_gtp_weight_remat", False):
            gtp = getattr(self.pg_collection, "expt_gtp_remat" if expert else "gtp_remat", None)
            if gtp is None:
                gtp = getattr(p, "group", None)
            pad = getattr(p, "pad_length", 0)
        qkv = None
        if group["split_qkv"] and self.is_qkv_fn(p):
            qkv = getattr(p, "qkv_split_shapes", None)
            if qkv is None:
                qkv = self.qkv_split_shapes
            if qkv is None:
                raise ValueError("SSO QKV splitting requires qkv_split_shapes")
        return tp, dim, gtp, pad, qkv

    def _init_param(self, p, group, layout):
        if p.ndim < 2 or p.numel() == 0:
            raise ValueError("SSO requires nonempty parameters with ndim >= 2")
        tp, dim, gtp, pad, qkv = layout
        shape = list(p.shape)
        shape[0] = shape[0] * get_pg_size(gtp) - pad
        shape[dim] *= get_pg_size(tp)
        batch = math.prod(shape[:-2])
        if qkv is not None:
            _qkv_group_rows(qkv, shape[-2])
            batch *= len(qkv)
        state = self.state[p]
        state["momentum_buffer"] = torch.zeros_like(p)
        state["prev_lambda"] = p.new_zeros(batch, dtype=torch.float32)
        state["power_iter_v"] = p.new_zeros((batch, shape[-1], 1), dtype=torch.float32)
        if group["radius_mode"] == "initialize":
            state["target_radius"] = p.new_zeros(batch, dtype=torch.float32)
        self._cold_params.add(p)

    def _init_group(self, group, skip_non_grad_params=False):
        """Materialize optimizer state for checkpoint loading or a first step."""
        for p in group["params"]:
            if (not skip_non_grad_params or p.grad is not None) and not self.state.get(p):
                self._init_param(p, group, self._layout(p, group))

    def load_state_dict(self, state_dict):
        """Restore the small spectral state in FP32, including for low-precision weights."""
        super().load_state_dict(state_dict)
        self._cold_params.clear()
        self._diagnostics.clear()
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for key, p in zip(saved_group["params"], group["params"], strict=True):
                saved = state_dict["state"].get(key, {})
                for name in self.shard_local_state_keys:
                    if name in saved:
                        self.state[p][name] = saved[name].to(p.device, torch.float32, copy=True)
                if "power_iter_v" in saved and not saved["power_iter_v"].any().item():
                    self._cold_params.add(p)

    def get_diagnostics(self) -> dict[torch.Tensor, dict[str, torch.Tensor]]:
        """Return device tensors for the last step, keyed by optimizer parameter.

        Each field has one entry per logical matrix in prev_lambda order (flatten
        batch dimensions, concatenate Q, K, V when split). Parameters without a
        gradient are absent. Diagnostics are transient and excluded from checkpoints.

        spectral_norm, target_radius, radius_rel_error and weight_norm describe the
        pre-decay weight. Relative errors are absolute, divided by max(target, eps).
        post_radius_rel_error uses one iteration from the current direction and a row probe.
        retraction_norm and tangent_update_norm measure the separate Frobenius
        changes after decay and after retraction, respectively.

        solver_active selects matrices with an effective tangent step. solver_iterations
        counts bisections per matrix, excluding the warm start and bracket evaluation.
        solver_sample_residual measures the closer endpoint, solver_residual the
        solution after optional FP32 interpolation (solver_interpolated), and
        tangent_residual the direction after any projection (solver_fallback).
        """
        return self._diagnostics

    @staticmethod
    def _step_batch(weight, momentum, v, multiplier, radius, group, cold):
        eps, lr = group["eps"], group["lr"]
        if cold:
            v.copy_(_initial_direction(weight))
        sigma, u, next_v = _power_iteration(
            weight, v, 1 if cold else group["power_iteration_steps"]
        )
        v.copy_(next_v)
        m, n = weight.shape[-2:]
        spectral_scale = math.sqrt(m / n)
        scaler = group["radius_scaler"]
        if group["radius_mode"] == "initialize":
            if cold:
                radius.copy_(sigma * scaler)
        else:
            target = spectral_scale if group["radius_mode"] == "spectral_mup" else 1.0
            radius = torch.full_like(sigma, scaler * target)

        def norm(x):
            return torch.linalg.vector_norm(x.float(), dim=(-2, -1))

        def radius_error(estimate):
            return (estimate - radius).abs() / radius.clamp_min(eps)

        diagnostics = {
            "spectral_norm": sigma,
            "target_radius": radius.clone(),
            "radius_rel_error": radius_error(sigma),
            "weight_norm": norm(weight),
        }
        if lr == 0.0:
            zero = torch.zeros_like(sigma)
            inactive = torch.zeros_like(sigma, dtype=torch.bool)
            return {
                **diagnostics,
                "post_radius_rel_error": diagnostics["radius_rel_error"],
                "retraction_norm": zero,
                "tangent_update_norm": zero,
                "solver_active": inactive,
                "solver_iterations": torch.zeros_like(sigma, dtype=torch.int32),
                "solver_sample_residual": zero,
                "solver_interpolated": inactive,
                "solver_residual": zero,
                "solver_fallback": inactive,
                "tangent_residual": zero,
            }

        # Check the effective momentum after Nesterov, coupled decay and sharding.
        # An unrouted expert can still have momentum or decoupled decay.
        momentum = momentum.float()
        magnitude = norm(momentum)
        has_momentum = (magnitude > eps) & (group["extra_scale_factor"] != 0)
        decay = 1.0 - lr * group["weight_decay"] if group["use_decoupled_weight_decay"] else 1.0
        active = has_momentum | (decay != 1.0)
        if decay != 1.0:
            weight.mul_(decay)
            sigma = sigma * abs(decay)
            if decay < 0:
                u = -u

        if group["retract_mode"] == "hard":
            tiny = torch.finfo(sigma.dtype).tiny
            skip_retraction = (sigma <= tiny) | ((sigma - radius).abs() <= eps)
            factor = torch.where(skip_retraction, 1.0, radius / sigma.clamp_min(tiny))
        else:
            bias = torch.where(sigma > radius, -1.0, 1.0)
            factor = (1.0 + group["retract_alpha"] * lr * bias).clamp_min(eps)
        factor = torch.where(active, factor, 1.0)
        # Mask during normalization to avoid retaining another full expert bank.
        inv_norm = torch.where(has_momentum, magnitude.reciprocal(), 0.0)
        momentum = momentum * inv_norm[:, None, None]
        phi, next_lambda = _solve_tangent(
            momentum, u, v, multiplier, group, has_momentum, diagnostics=diagnostics
        )
        multiplier.copy_(next_lambda)
        scale_mode = group["scale_mode"]
        if scale_mode == "spectral_mup":
            scale = spectral_scale
        elif scale_mode == "align_adamw_rms":
            scale = 0.2 * math.sqrt(max(m, n))
        else:
            scale = max(1.0, spectral_scale)
        retracted = (weight * factor[:, None, None]).to(weight.dtype)
        diagnostics["retraction_norm"] = norm(retracted.float() - weight)
        updated = retracted.float().add(phi, alpha=-lr * scale * group["extra_scale_factor"])
        weight.copy_(torch.where(has_momentum[:, None, None], updated.to(weight.dtype), retracted))
        post_sigma, _, _ = _power_iteration(weight, v, 1)
        return {
            **diagnostics,
            "tangent_update_norm": norm(weight.float() - retracted),
            "post_radius_rel_error": radius_error(post_sigma),
        }

    @torch.no_grad()
    def step(self, closure=None):
        """Retract each weight and take a step along its spectral tangent space."""
        self._diagnostics = {}
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                layout = self._layout(p, group)
                if not self.state.get(p):
                    self._init_param(p, group, layout)
                state = self.state[p]
                if not group["use_decoupled_weight_decay"] and group["weight_decay"]:
                    grad = grad.add(p, alpha=group["weight_decay"])
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1.0 - group["momentum"])
                momentum = grad.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                with _spectral_precision(p.device.type):
                    self._step_param(p, momentum, state, group, layout, p in self._cold_params)
                self._cold_params.discard(p)
        return loss

    def _step_param(self, p, momentum, state, group, layout, cold):
        tp, dim, gtp, pad, qkv = layout
        stride = getattr(p, "partition_stride", 1)
        weight = p
        if get_pg_size(gtp) > 1:
            weight = _gather(weight, gtp, 0)
            momentum = _gather(momentum, gtp, 0)
        if pad:
            padding = weight[-pad:]
            weight, momentum = weight[:-pad], momentum[:-pad]
        if tp is not None:
            weight = _gather(weight, tp, dim, stride)
            momentum = _gather(momentum, tp, dim, stride)

        shape = weight.shape
        batch = math.prod(shape[:-2])
        weight = weight.reshape(batch, *shape[-2:])
        momentum = momentum.reshape_as(weight)
        v, multiplier, radius = (
            state.get(key) for key in ("power_iter_v", "prev_lambda", "target_radius")
        )
        if qkv is not None:
            # Rows are laid out as [Q, K, V] for each query group.
            qkv_shape = (batch, -1, _qkv_group_rows(qkv, shape[-2]), shape[-1])
            weights = weight.reshape(qkv_shape).split(qkv, dim=2)
            momenta = momentum.reshape(qkv_shape).split(qkv, dim=2)
            updated = []
            diagnostics = []
            for i, (w, m) in enumerate(zip(weights, momenta, strict=True)):
                rows = slice(i * batch, (i + 1) * batch)
                result = w.reshape(batch, -1, shape[-1]).clone()
                diagnostics.append(
                    self._step_batch(
                        result,
                        m.reshape_as(result),
                        v[rows],
                        multiplier[rows],
                        radius[rows] if radius is not None else None,
                        group,
                        cold,
                    )
                )
                updated.append(result.reshape_as(w))
            self._diagnostics[p] = {
                key: torch.cat([part[key] for part in diagnostics]) for key in diagnostics[0]
            }
            weight = torch.cat(updated, dim=2)
        else:
            self._diagnostics[p] = self._step_batch(
                weight, momentum, v, multiplier, radius, group, cold
            )
        if group["lr"] == 0.0:
            return

        weight = weight.reshape(shape)
        if tp is not None:
            weight = _local_shard(weight, tp, dim, stride)
        if pad:
            weight = torch.cat((weight, padding), dim=0)
        if get_pg_size(gtp) > 1:
            weight = _local_shard(weight, gtp, 0)
        if tp is not None or gtp is not None or pad or qkv or not p.is_contiguous():
            p.copy_(weight)
