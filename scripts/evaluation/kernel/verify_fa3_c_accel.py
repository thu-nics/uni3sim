"""Verify C FA3 schedule accelerator & opt-in trust_static_source parity vs pure Python."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.kernel.hardware_spec import HWSpec
import src.kernel.predictors.flash_attn as fa_mod
from src.serving.deployment.colocated import build_colocated_plan
from src.serving.deployment.deployment_config import DeploymentConfig, WorkerPoolConfig
from src.serving.execution import ServingExecutionContext
from src.serving.parallelism.parallel_config import ParallelConfig
from src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest
from src.serving.workload.graph_padding import GraphExecutionConfig
from src.serving.workload.model_config import load_model_config
from src.serving.workload.runtime_inputs import ExpertRoutingInput, RuntimeInputs

CAPTURE_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def make_ctx(*, trust_static_source: bool = False) -> ServingExecutionContext:
    hw = HWSpec("configs/hardware/nvidia_h200.yaml")
    model = load_model_config("configs/model/qwen3-8b.json")
    dep = build_colocated_plan(
        DeploymentConfig(
            mode="colocated",
            worker_pools=(
                WorkerPoolConfig(
                    name="main",
                    role="colocated",
                    hardware_id="nvidia_h200",
                    parallelism=ParallelConfig(tensor_parallel_size=1),
                ),
            ),
        ),
        num_layers=model.num_hidden_layers,
        num_experts=model.num_experts,
    )
    ri = RuntimeInputs(
        expert_routing=ExpertRoutingInput.not_applicable(),
        attention_kv_layout="paged_varlen",
        attention_kv_distribution="uniform",
        serving_framework="vllm",
        model_execution_version="vllm_0_30_0",
        symbolic_forward_source="cuda_eager_inplace",
        target_sampling_source="vllm_0_30_plain_greedy_bf16",
        graph_execution=GraphExecutionConfig(
            configured_mode="FULL_AND_PIECEWISE",
            piecewise_eager_workload_kinds=("flash_attn", "kv_update"),
            uniform_decode_query_len=1,
            capture_sizes=CAPTURE_SIZES,
        ),
    )
    return ServingExecutionContext(
        model,
        dep,
        {"nvidia_h200": hw},
        launch_policy="analytical_launch",
        prediction_method="midlayer",
        runtime_inputs=ri,
        execution_mode="fast",
        materialize_timeline_details=False,
        trust_static_source=trust_static_source,
    )


def make_step(step_id: str, is_decode: bool, reqs: list[tuple[int, int]]) -> ScheduleStep:
    kind = "decode" if is_decode else "prefill"
    return ScheduleStep(
        step_id,
        "main",
        tuple(ScheduledRequest(f"r{i}", kind, q, 0, p) for i, (q, p) in enumerate(reqs)),
    )


def main() -> None:
    assert fa_mod._load_fa3_schedule_c() is not None, "build/fa3_schedule.so must be compiled first"

    cases = [
        ("decode_bs1_p1024", True, [(1, 1024)]),
        ("decode_bs1_p32768", True, [(1, 32768)]),
        ("decode_bs8_hetero", True, [(1, 32768), (1, 1024)] + [(1, 1024)] * 6),
        ("decode_bs64_p16384", True, [(1, 16384)] * 64),
        ("prefill_q512_p0", False, [(512, 0)]),
        ("prefill_q4096_p0", False, [(4096, 0)]),
        ("prefill_q8192_p0", False, [(8192, 0)]),
        ("extend_8x_q1024_p8192", False, [(1024, 8192)] * 8),
        ("extend_64x_q1_p4096", False, [(1, 4096)] * 64),
    ]

    # 1. Pure Python reference (C disabled, trust_static_source=False)
    os.environ["UNI3SIM_DISABLE_C_FA3"] = "1"
    ctx_py = make_ctx(trust_static_source=False)
    for bs in (1, 8, 64):
        ctx_py.execute_step(make_step(f"wpy-{bs}", True, [(1, 512)] * bs))
    ref = {}
    for name, is_dec, reqs in cases:
        t0 = time.perf_counter()
        d = ctx_py.execute_step(make_step(f"py-{name}", is_dec, reqs)).execution_timeline.duration_s
        ref[name] = (d, (time.perf_counter() - t0) * 1000.0)

    # 2. C FA3 + trust_static_source=True
    os.environ.pop("UNI3SIM_DISABLE_C_FA3", None)
    ctx_fast = make_ctx(trust_static_source=True)
    for bs in (1, 8, 64):
        ctx_fast.execute_step(make_step(f"wfast-{bs}", True, [(1, 512)] * bs))

    print(f"{'Case':<24} | {'Pred(ms)':>8} | {'Py(ms)':>8} | {'Fast(ms)':>8} | {'Speedup':>7} | {'|Diff|(s)':>11}")
    print("-" * 82)
    max_diff = 0.0
    for name, is_dec, reqs in cases:
        t0 = time.perf_counter()
        d_fast = ctx_fast.execute_step(make_step(f"fast-{name}", is_dec, reqs)).execution_timeline.duration_s
        dt_fast = (time.perf_counter() - t0) * 1000.0
        d_py, dt_py = ref[name]
        diff = abs(d_fast - d_py)
        max_diff = max(max_diff, diff)
        assert diff <= 1e-10, f"Parity mismatch on {name}: diff={diff}"
        print(f"{name:<24} | {d_py*1000:8.3f} | {dt_py:8.2f} | {dt_fast:8.2f} | {dt_py/max(dt_fast,1e-6):6.1f}x | {diff:11.3e}")

    # 3. Verify invalid inputs still raise identical ValueError via Python fallback
    try:
        fa_mod._fa3_gqa_capacity_task_cost(
            1, 64, 64, qk=1e-6, pv=1e-6, first_online=1e-6, online=1e-6,
            conversion=1e-6, rescale=1e-6, finalize=1e-6, copy_bps=1e12, smem_bps=1e12,
            latency=1e-7, page_lookup=0.0, copy_issue=0.0, kv_tma=True, full_kv_tiles=True,
            warp_groups=99, output_dtype_bytes=2, qk_completion=1e-6, head_dim=128, block_n=128,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid warp_groups")

    print("-" * 82)
    print(f"ALL PARITY & ERROR-PATH CHECKS PASSED (max_diff={max_diff:.3e} s)")


if __name__ == "__main__":
    main()
