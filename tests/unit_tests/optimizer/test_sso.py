# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.optimizer import get_megatron_optimizer, sso
from megatron.core.optimizer.layer_wise_optimizer import is_managed_by_layer_wise_optimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.optimizer.sso import SpectralSphereOptimizer, _matrix_sign, _solve_tangent
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.test_utilities import Utils


def _weights():
    return torch.diag_embed(torch.tensor([[0.5, 0.1, 0.05], [3.0, 1.0, 0.3]]))


def _spectral_norm(weight):
    return torch.linalg.svdvals(weight)[..., 0]


def _step(optimizer, weight):
    weight.grad = torch.zeros_like(weight)
    optimizer.step()


@pytest.mark.parametrize("batched", [False, True])
def test_hard_retraction(batched, monkeypatch):
    def unexpected_solver(*args):
        pytest.fail("Zero learning rate should skip the tangent solver")

    monkeypatch.setattr(sso, "_solve_tangent", unexpected_solver)
    initial = torch.nn.functional.pad(_weights(), (0, 3))
    weight = torch.nn.Parameter(initial if batched else initial[0])
    optimizer = SpectralSphereOptimizer([weight], lr=0.0, radius_scaler=2.0)
    _step(optimizer, weight)
    norms = _spectral_norm(weight)
    torch.testing.assert_close(norms, torch.full_like(norms, 2**0.5), atol=1e-6, rtol=0)
    v = optimizer.state[weight]["power_iter_v"]
    torch.testing.assert_close(torch.linalg.vector_norm(v, dim=-2), torch.ones_like(v[:, 0]))


def test_dynamic_retraction():
    weight = torch.nn.Parameter(_weights())
    optimizer = SpectralSphereOptimizer([weight], lr=0.5, retract_mode="dynamic", retract_alpha=0.2)
    _step(optimizer, weight)
    torch.testing.assert_close(_spectral_norm(weight), torch.tensor([0.55, 2.7]))


@pytest.mark.parametrize(("retract_mode", "expected"), [("hard", 1.0), ("dynamic", 0.97869)])
def test_decoupled_decay_precedes_retraction(retract_mode, expected):
    weight = torch.nn.Parameter(torch.diag(torch.tensor([1.02, 0.3])))
    optimizer = SpectralSphereOptimizer(
        [weight],
        lr=0.1,
        weight_decay=0.5,
        radius_mode="identity",
        retract_mode=retract_mode,
        retract_alpha=0.1,
    )
    _step(optimizer, weight)
    # Decay puts the leading singular value below the target: 1.02 * 0.95 = 0.969.
    torch.testing.assert_close(_spectral_norm(weight), torch.tensor(expected))


@pytest.mark.parametrize("gradient", [0.0, 1e-9])
def test_unrouted_expert_ignores_stale_multiplier(gradient):
    initial = torch.zeros(2, 8, 8)
    initial[:, 0, 0] = 1.0
    weight = torch.nn.Parameter(initial.clone())
    optimizer = SpectralSphereOptimizer(
        [weight], momentum=0.0, lr=0.1, radius_mode="identity", ns_precision="fp32"
    )
    optimizer._init_group(optimizer.param_groups[0])
    optimizer.state[weight]["prev_lambda"][1] = 0.3
    weight.grad = torch.zeros_like(weight)
    weight.grad[0, 1, 1] = 1.0
    weight.grad[1, 1, 1] = gradient

    optimizer.step()

    torch.testing.assert_close(weight[0, 1, 1], torch.tensor(-0.1))
    torch.testing.assert_close(weight[1], initial[1], rtol=0, atol=0)
    assert optimizer.state[weight]["prev_lambda"][1].item() == 0.0


def test_initial_radius_survives_state_dict_roundtrip():
    weight = torch.nn.Parameter(_weights())
    optimizer = SpectralSphereOptimizer(
        [weight], lr=0.1, weight_decay=0.5, radius_mode="initialize", radius_scaler=1.5
    )
    target = _spectral_norm(weight.detach()) * 1.5
    _step(optimizer, weight)
    torch.testing.assert_close(_spectral_norm(weight), target)

    resumed = torch.nn.Parameter(weight.detach() * 2)
    restored = SpectralSphereOptimizer([resumed])
    restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    _step(restored, resumed)
    torch.testing.assert_close(_spectral_norm(resumed), target)
    torch.testing.assert_close(restored.state[resumed]["target_radius"], target)


def test_split_qkv_retracts_each_projection():
    weight = torch.nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 3.0], [4.0, 0.0], [0.0, 5.0]]))
    optimizer = SpectralSphereOptimizer(
        [weight],
        lr=0.0,
        split_qkv=True,
        is_qkv_fn=lambda _: True,
        qkv_split_shapes=(2, 1, 1),
        radius_mode="identity",
    )
    _step(optimizer, weight)
    torch.testing.assert_close(weight, torch.tensor([[2 / 3, 0], [0, 1], [1, 0], [0, 1.0]]))


@pytest.mark.parametrize(
    ("splits", "message"),
    [((2, 0, 1), "positive integers"), ((2, 1, 1), "5 rows.*not divisible by 4")],
)
def test_invalid_qkv_split_fails(splits, message):
    weight = torch.nn.Parameter(torch.ones(5, 3))
    weight.is_qkv = True
    optimizer = SpectralSphereOptimizer(
        [weight], split_qkv=True, qkv_split_shapes=splits, tp_mode="blockwise"
    )
    with pytest.raises(ValueError, match=message):
        _step(optimizer, weight)


def test_tangent_solver_brackets_distant_warm_starts(monkeypatch):
    rng = torch.Generator().manual_seed(331)
    momentum = torch.randn((3, 5, 7), generator=rng)
    momentum /= torch.linalg.vector_norm(momentum, dim=(-2, -1), keepdim=True)
    u = torch.nn.functional.normalize(torch.randn((3, 5, 1), generator=rng), dim=-2)
    v = torch.nn.functional.normalize(torch.randn((3, 7, 1), generator=rng), dim=-2)
    optimizer = SpectralSphereOptimizer(
        [torch.nn.Parameter(momentum)], ns_precision="fp32", solver_tol=1e-5
    )

    phi, multiplier = _solve_tangent(
        momentum, u, v, torch.tensor([-10.0, 10.0, 0.3]), optimizer.defaults
    )
    torch.testing.assert_close((u @ v.mT * phi).sum((-2, -1)), torch.zeros(3), atol=1e-5, rtol=0)
    # An already solved warm start needs one matrix sign evaluation.
    calls = []

    def counted_matrix_sign(x, group):
        calls.append(x.shape[0])
        return _matrix_sign(x, group)

    monkeypatch.setattr(sso, "_matrix_sign", counted_matrix_sign)
    phi_warm, _ = _solve_tangent(momentum, u, v, multiplier, optimizer.defaults)
    torch.testing.assert_close(phi_warm, phi, atol=1e-5, rtol=1e-5)
    assert calls == [3]


def test_gram_matches_regular_newton_schulz():
    matrix = torch.randn((4, 32, 256), generator=torch.Generator().manual_seed(23))
    optimizer = SpectralSphereOptimizer([torch.nn.Parameter(matrix)], ns_precision="fp32")
    gram = _matrix_sign(matrix, optimizer.defaults)
    regular = _matrix_sign(matrix, {**optimizer.defaults, "use_gram": False})
    torch.testing.assert_close(gram, regular, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device,shape", [("cpu", (2, 24, 32)), ("cuda", (2, 17, 32))])
def test_int8_falls_back_to_fp16(device, shape):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    matrix = torch.randn(shape, device=device)
    optimizer = SpectralSphereOptimizer(
        [torch.nn.Parameter(matrix)], ns_precision="int8", coefficient_type="int8_safe"
    )
    output = _matrix_sign(matrix, optimizer.defaults)
    fp16 = _matrix_sign(matrix, {**optimizer.defaults, "ns_precision": "fp16"})
    torch.testing.assert_close(output, fp16, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("fp16_first, shape", [(True, (2, 24, 32)), (False, (1, 32, 24))])
def test_cuda_int8_newton_schulz(fp16_first, shape):
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("INT8 tensor cores are unavailable")
    matrix = torch.randn(
        shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)
    )
    optimizer = SpectralSphereOptimizer(
        [torch.nn.Parameter(matrix)],
        ns_precision="int8",
        coefficient_type="int8_safe",
        fp16_first=fp16_first,
    )
    output = _matrix_sign(matrix, optimizer.defaults)
    reference = _matrix_sign(matrix, {**optimizer.defaults, "ns_precision": "fp32"})
    relative_error = (output - reference).norm() / reference.norm()
    assert output.dtype == torch.float32
    assert relative_error < 0.15


@pytest.fixture
def optimizer_process_group(tmp_path):
    owned = not torch.distributed.is_initialized()
    if owned and Utils.world_size > 1:
        Utils.initialize_distributed()
        owned = False
    elif owned:
        torch.distributed.init_process_group(
            "gloo",
            init_method=f"file://{tmp_path / 'rendezvous'}",
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=30),
        )
    yield torch.distributed.group.WORLD
    if owned:
        torch.distributed.destroy_process_group()


def test_megatron_factory_routes_sso_parameters(monkeypatch, optimizer_process_group):
    monkeypatch.setattr("megatron.core.optimizer.HAVE_EMERGING_OPTIMIZERS", False)
    model = torch.nn.Module()
    model.matrix = torch.nn.Parameter(torch.randn(4, 6))
    model.expert_bank = torch.nn.Parameter(torch.randn(2, 4, 6))
    model.expert_bank.use_sso = True
    model.control = torch.nn.Parameter(torch.randn(4, 2))
    model.control.use_sso = False
    model.embedding = torch.nn.Parameter(torch.randn(4, 6))
    model.embedding.is_embedding_or_output_parameter = True
    model.bias = torch.nn.Parameter(torch.randn(4))
    model.vector_tagged = torch.nn.Parameter(torch.randn(4))
    model.vector_tagged.use_sso = True

    collection = ProcessGroupCollection(tp=None, mp=optimizer_process_group)
    config = OptimizerConfig(optimizer="sso", lr=0.001)
    optimizer = get_megatron_optimizer(config, [model], pg_collection=collection)
    sso_params, adam_params = set(), set()
    for wrapper in optimizer.chained_optimizers:
        params = (
            sso_params if isinstance(wrapper.optimizer, SpectralSphereOptimizer) else adam_params
        )
        params.update(wrapper.get_parameters())
    assert sso_params == {model.matrix, model.expert_bank}
    assert adam_params == {model.control, model.embedding, model.bias, model.vector_tagged}
    assert sso_params == {p for p in model.parameters() if is_managed_by_layer_wise_optimizer(p)}


def test_megatron_factory_supplies_split_shapes_for_tagged_qkv(optimizer_process_group):
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_attention_heads=2, num_query_groups=1, kv_channels=1)
    model.fused_projection = torch.nn.Parameter(
        torch.tensor([[2.0, 0.0], [0.0, 3.0], [4.0, 0.0], [0.0, 5.0]])
    )
    model.fused_projection.is_qkv = True
    collection = ProcessGroupCollection(tp=None, mp=optimizer_process_group)
    config = OptimizerConfig(
        optimizer="sso", lr=0.0, sso_split_qkv=True, sso_radius_mode="identity"
    )
    optimizer = get_megatron_optimizer(config, [model], pg_collection=collection)
    _step(optimizer.chained_optimizers[0].optimizer, model.fused_projection)
    torch.testing.assert_close(
        model.fused_projection, torch.tensor([[2 / 3, 0], [0, 1], [1, 0], [0, 1.0]])
    )


def test_torch_dist_roundtrip(optimizer_process_group, tmp_path_dist_ckpt):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(_weights())
    model.weight.use_sso = True
    config = OptimizerConfig(optimizer="sso", lr=0.0, sso_radius_mode="initialize")
    collection = ProcessGroupCollection(tp=None, mp=optimizer_process_group)
    optimizer = get_megatron_optimizer(config, [model], pg_collection=collection)
    _step(optimizer.chained_optimizers[0].optimizer, model.weight)
    rank = torch.distributed.get_rank()
    model_state = {
        "weight": ShardedTensor.from_rank_offsets("weight", model.weight, replica_id=rank)
    }
    checkpoint = tmp_path_dist_ckpt / "sso"
    if rank == 0:
        checkpoint.mkdir()
    torch.distributed.barrier()
    dist_checkpointing.save(optimizer.sharded_state_dict(model_state), checkpoint)

    with torch.no_grad():
        model.weight.mul_(2)
    restored = get_megatron_optimizer(config, [model], pg_collection=collection)
    loaded = dist_checkpointing.load(
        restored.sharded_state_dict(model_state, is_loading=True), checkpoint
    )
    restored.load_state_dict(loaded)
    _step(restored.chained_optimizers[0].optimizer, model.weight)
    torch.testing.assert_close(_spectral_norm(model.weight), torch.tensor([0.5, 3.0]))


@pytest.mark.parametrize(
    ("kwargs", "invalid_field"),
    [
        ({"coefficient_type": "int8_safe", "msign_steps": 4}, "msign_steps"),
        ({"ns_precision": "fp8"}, "ns_precision"),
        ({"solver_tol": float("nan")}, "solver_tol"),
        ({"power_iteration_steps": 0}, "power_iteration_steps"),
        ({"gram_reset": "003"}, "gram_reset"),
        ({"momentum": 1.0}, "momentum"),
    ],
)
def test_optimizer_and_config_reject_invalid_sso_options(kwargs, invalid_field):
    with pytest.raises(ValueError, match=invalid_field):
        SpectralSphereOptimizer([torch.nn.Parameter(torch.ones(2, 2))], **kwargs)
    with pytest.raises(ValueError, match=f"sso_{invalid_field}"):
        OptimizerConfig(optimizer="sso", **{f"sso_{k}": v for k, v in kwargs.items()}).validate()
