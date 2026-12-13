"""Identity-independent selection, evidence and software boundary checks."""
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import copy
import unittest

import yaml

from evaluation.serving.simulation.execution_artifact import performance_timing_status
from evaluation.serving.simulation.simulation_artifacts import launch_data_provenance
from src.kernel.analytical.configuration import (
    DENSE_EXECUTION_V1, analytical_contracts,
)
from src.kernel.analytical.mapping import DENSE_BF16_V1
from src.kernel.hardware_spec import HWSpec
from src.kernel.kernel_spec import KernelSpec, KernelKind
from src.serving.parallelism.parallel_config import ParallelConfig
from src.serving.workload.analytical_execution import execution_profile_for
from src.serving.workload.rope_dispatch import vllm_rope_program

ROOT = Path(__file__).resolve().parents[3]


class AnalyticalExecutionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = yaml.safe_load((ROOT / "configs/hardware/chiplet_reference.yaml").read_text())

    def explicit_config(self):
        cfg = copy.deepcopy(self.raw)
        cfg["hardware_id"] = "research_design_a"
        cfg["features"]["analytical_model"] = cfg["features"].pop("chiplet_model")
        cfg["features"]["execution_profile"] = DENSE_EXECUTION_V1
        return cfg

    def test_rename_and_explicit_fields_preserve_work_prediction_and_resources(self):
        old, new = HWSpec(self.raw), HWSpec(self.explicit_config())
        from src.serving.workload.workload_graph import WorkloadNode, WorkloadKind
        node = WorkloadNode("test", WorkloadKind.LINEAR, "main",
            {"b": 2, "m": 3, "n": 5, "k": 7}, dtype="bf16", variant="gemm", rank=0,
            attributes={"launch_policy": "analytical_launch", "symbolic_tensor_inputs": ("input",),
                        "has_bias": False, "weight_dtype": "bf16", "weight_group_size": 0})
        from src.serving.kernel_lowering.analytical_lowering import lower_analytical_node
        from src.kernel.analytical.models import resolve_model
        model = resolve_model(DENSE_BF16_V1)
        before, after = lower_analytical_node(node, old), lower_analytical_node(node, new)
        self.assertEqual(old.analytical_contract, new.analytical_contract)
        self.assertEqual(model.work_manifest(before), model.work_manifest(after))
        self.assertEqual(model.predict(before, old), model.predict(after, new))
        self.assertEqual(model.resource_usage(before, old), model.resource_usage(after, new))

    def test_custom_names_require_explicit_models_and_vendor_names_remain_protected(self):
        for name in ("chiplet_reference", "research_design_a"):
            cfg = copy.deepcopy(self.raw)
            cfg["hardware_id"] = name
            cfg["features"].pop("chiplet_model")
            with self.subTest(name=name), self.assertRaises(ValueError):
                HWSpec(cfg)
            with self.subTest(name=name), self.assertRaises(ValueError):
                KernelSpec(KernelKind.GEMM, name, {"b": 1, "m": 2, "n": 3, "k": 4},
                    dtype="bf16", variant="gemm", execution_support="unsupported",
                    unsupported_reason="launch_selector_unavailable")
        cfg = self.explicit_config()
        for name in ("nvidia_a800", "a800"):
            cfg["hardware_id"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                HWSpec(cfg)

    def test_incomplete_unknown_and_mixed_declarations_fail_closed(self):
        cfg = self.explicit_config()
        for changes in ({"analytical_model": "unknown_model"},
                        {"execution_profile": "unknown_profile"},
                        {"chiplet_model": DENSE_BF16_V1},
                        {"execution_profile": None}):
            bad = copy.deepcopy(cfg)
            bad["features"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                HWSpec(bad)
        for field in ("analytical_model", "execution_profile"):
            bad = copy.deepcopy(cfg)
            bad["features"].pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                HWSpec(bad)

    def test_evidence_uses_contracts_and_never_the_name(self):
        hardware = HWSpec(self.explicit_config())
        declarations = analytical_contracts({hardware.hardware_id: hardware})
        self.assertEqual(performance_timing_status("analytical_launch", (hardware.hardware_id,),
            analytical_contracts=declarations), "projected_analytical_chiplet_scenario")
        receipt = launch_data_provenance((hardware.hardware_id,), analytical_contracts=declarations)
        self.assertEqual(receipt[hardware.hardware_id]["model"], DENSE_BF16_V1)
        for name in ("chiplet_reference", hardware.hardware_id):
            with self.subTest(name=name), self.assertRaises(ValueError):
                performance_timing_status("analytical_launch", (name,))
        with self.assertRaises(ValueError):
            performance_timing_status("injected_launch", (hardware.hardware_id,),
                analytical_contracts=declarations)
        with self.assertRaises(ValueError):
            performance_timing_status("analytical_launch", ("nvidia_a800",),
                analytical_contracts={"nvidia_a800": hardware.analytical_contract.manifest()})

    def test_software_profile_controls_rope_and_preserves_restricted_scope(self):
        from evaluation.serving.simulation.simulation_runner import load_model_config
        model = load_model_config(ROOT / "configs/model/qwen3-4b.json")
        profile = execution_profile_for(HWSpec(self.explicit_config()))
        parallel = ParallelConfig(tensor_parallel_size=2)
        valid = dict(version="vllm_0_11_0", source="cuda_eager_inplace")
        profile.validate_source(model, parallel, **valid)
        for changed in (dict(version="vllm_0_30_0"), dict(source="cpu"), dict(graph_enabled=True)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                profile.validate_source(model, parallel, **{**valid, **changed})
        for changed in (dict(tensor_parallel_size=4), dict(pipeline_parallel_size=2),
                        dict(enable_expert_parallel=True), dict(context_parallel_size=2)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                profile.validate_source(model, replace(parallel, **changed), **valid)
        for changed in (dict(compute_dtype="fp16"), dict(model_type="qwen3_moe", num_experts=8)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                profile.validate_source(replace(model, **changed), parallel, **valid)
        self.assertEqual(vllm_rope_program("research_design_a", "default", analytical_profile=profile),
            vllm_rope_program("chiplet_reference", "default", analytical_profile=profile))
        with self.assertRaises(ValueError):
            vllm_rope_program("chiplet_reference", "default")
        with self.assertRaises(NotImplementedError):
            vllm_rope_program("research_design_a", "yarn", analytical_profile=profile)
        with self.assertRaises(FrozenInstanceError):
            profile.contract.execution_profile = "other"

    def test_shared_matmul_math_retains_native_and_analytical_counts(self):
        from src.kernel.mathematical_work import dense_matmul_work
        from src.kernel.predictors.gemm import _unquantized_matmul_math
        work = dense_matmul_work(2, 3, 5, 7)
        self.assertEqual((work.flops, work.activation_elements, work.weight_elements,
                          work.output_elements), (420, 42, 70, 30))
        native = _unquantized_matmul_math(dict(b=2, m=3, n=5, k=7), "bf16", 2, "test")
        self.assertEqual(native["mathematical_tensor_flops"], 420)
        self.assertEqual([operand["bytes"] for operand in native["operands"]], [84, 140, 60])

    def test_full_source_dispatch_is_independent_of_design_name(self):
        from evaluation.serving.simulation.simulation_runner import load_model_config
        from evaluation.serving.simulation.simulation_configuration import tensor_collective_configs
        from src.serving.deployment.deployment_config import DeploymentConfig, WorkerPoolConfig
        from src.serving.deployment.deployment_plan import build_deployment_plan
        from src.serving.deployment.integration_config import load_integration_config
        from src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest
        from src.serving.workload.runtime_inputs import RuntimeInputs, ExpertRoutingInput
        from src.serving.workload.traced_models import build_symbolic_workload
        model = load_model_config(ROOT / "configs/model/qwen3-4b.json")
        integration = load_integration_config(ROOT / "configs/integration/two_die_baseline.json")
        collectives = tensor_collective_configs("main", 2, "unused", "analytical_d2d_v1",
            None, None, integration=integration)
        runtime = RuntimeInputs(ExpertRoutingInput.not_applicable(), "paged_varlen", "uniform",
            model_execution_version="vllm_0_11_0", symbolic_forward_source="cuda_eager_inplace",
            target_sampling_source="vllm_0_11_plain_greedy_bf16")
        steps = (
            ScheduleStep("prefill", "main", (ScheduledRequest("r0", "prefill", 2, 0),)),
            ScheduleStep("decode", "main", (ScheduledRequest("r0", "decode", 0, 1, computed_tokens=2),)),
        )
        from src.kernel.kernel_base import create_predictor
        from src.serving.kernel_lowering.lower_workload import lower_workload
        from src.serving.kernel_lowering.execution_timeline import build_execution_timeline

        graphs = []
        executions = []
        for hardware in (HWSpec(self.raw), HWSpec(self.explicit_config())):
            deployment = build_deployment_plan(DeploymentConfig("colocated", (
                WorkerPoolConfig("main", "colocated", hardware.hardware_id,
                    ParallelConfig(tensor_parallel_size=2), ranks=(0, 1), collectives=collectives),
            )), num_layers=model.num_hidden_layers)
            graphs.append(tuple(build_symbolic_workload(step, model, deployment,
                launch_policy="analytical_launch", runtime_inputs=runtime,
                hardware_by_id={hardware.hardware_id: hardware}) for step in steps))
            local_executions = []
            for graph in graphs[-1]:
                plan = lower_workload(graph, deployment, {hardware.hardware_id: hardware})
                predictions = {
                    call.call_id: create_predictor(call.kernel_spec.kind).predict(
                        call.kernel_spec, hardware, method="roofline")
                    for call in plan.calls
                }
                timeline = build_execution_timeline(plan, predictions)
                local_executions.append((plan, predictions, timeline))
            executions.append(local_executions)
        for old, new in zip(*graphs, strict=True):
            self.assertGreater(len(old.nodes), 100)
            self.assertEqual(old.nodes, new.nodes)
            self.assertEqual(old.edges, new.edges)
        for before, after in zip(*executions, strict=True):
            old_plan, old_predictions, old_timeline = before
            new_plan, new_predictions, new_timeline = after
            self.assertEqual(len(old_plan.calls), len(new_plan.calls))
            for old_call, new_call in zip(old_plan.calls, new_plan.calls, strict=True):
                self.assertEqual(
                    replace(old_call.kernel_spec, hardware_id="research_design_a"),
                    new_call.kernel_spec)
                self.assertEqual(old_call.dependencies, new_call.dependencies)
            self.assertEqual(old_predictions, new_predictions)
            self.assertEqual(old_timeline.duration_s, new_timeline.duration_s)
            self.assertEqual(old_timeline.intervals, new_timeline.intervals)

    def execution_config(self):
        from src.serving.workload.analytical_execution import AnalyticalExecutionConfig

        return AnalyticalExecutionConfig(
            parallelism=ParallelConfig(tensor_parallel_size=2),
            model_execution_version="vllm_0_11_0",
            source="cuda_eager_inplace",
            graph_enabled=False,
            framework="vllm",
            deployment_mode="colocated",
            collective_backend="analytical_d2d_v1",
            integration_declared=True,
            memory_budget_declared=True,
            debug_kv_blocks=None,
            launch_policy="analytical_launch",
            prediction_method="roofline",
            sampling_source="vllm_0_11_plain_greedy_bf16",
            timing_mode="device_only",
            execution_mode="reference",
            scheduler_pipeline_depth=1,
            async_scheduling=False,
            prefix_caching=False,
            kv_lifecycle_replay=False,
            additional_hardware=False)

    def test_name_normalization_does_not_expand_the_legacy_identity_api(self):
        from src.kernel.hardware_ids import canonical_hardware_id, normalize_hardware_id

        self.assertEqual(normalize_hardware_id(" Research Design A "), "research_design_a")
        self.assertEqual(canonical_hardware_id(" A800 "), "nvidia_a800")
        self.assertEqual(canonical_hardware_id("chiplet_a__b"), "chiplet_a__b")
        for name in ("research_design_a", "made_up_gpu"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                canonical_hardware_id(name)
            self.assertEqual(normalize_hardware_id(name), name)
        for name in ("../escape", "chiplet_/escape", "design/name"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                normalize_hardware_id(name)
        # Syntactically valid identity still cannot supply a hardware capability.
        cfg = self.explicit_config()
        cfg["features"].pop("analytical_model")
        cfg["features"].pop("execution_profile")
        with self.assertRaisesRegex(ValueError, "explicit analytical model"):
            HWSpec(cfg)

    def test_python_execution_config_preserves_scope_and_reports_specific_errors(self):
        from src.serving.workload.model_config import load_model_config

        model = load_model_config(ROOT / "configs/model/qwen3-4b.json")
        profile = execution_profile_for(HWSpec(self.explicit_config()))
        config = self.execution_config()
        profile.validate(config, model)
        rejected = (
            ({"parallelism": ParallelConfig(tensor_parallel_size=4)}, "TP2"),
            ({"graph_enabled": True}, "without graphs"),
            ({"framework": "sglang"}, "colocated vLLM"),
            ({"deployment_mode": "pd_disagg"}, "colocated vLLM"),
            ({"collective_backend": "protobridge"}, "D2D integration"),
            ({"integration_declared": False}, "D2D integration"),
            ({"additional_hardware": True}, "homogeneous"),
            ({"memory_budget_declared": False}, "byte memory budgets"),
            ({"debug_kv_blocks": 8}, "debug KV blocks"),
            ({"prefix_caching": True}, "prefix caching"),
            ({"kv_lifecycle_replay": True}, "KV replay"),
            ({"launch_policy": "injected_launch"}, "analytical launch"),
            ({"prediction_method": "midlayer"}, "Roofline"),
            ({"sampling_source": None}, "greedy sampler"),
            ({"timing_mode": "host_device"}, "device-only"),
            ({"execution_mode": "parallel"}, "reference execution"),
            ({"scheduler_pipeline_depth": 2}, "pipeline depth 1"),
            ({"async_scheduling": True}, "synchronous"),
        )
        for changes, error in rejected:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                profile.validate(replace(config, **changes), model)
        with self.assertRaises(FrozenInstanceError):
            config.framework = "sglang"
        with self.assertRaisesRegex(TypeError, "normalized execution config"):
            profile.validate({}, model)

    def test_cli_adapter_matches_the_python_execution_config(self):
        from evaluation.serving.experiments.experiment_manifest import load_experiment_manifest
        from evaluation.serving.experiments.experiment_plan import materialize_cpu_simulation_plan
        from evaluation.serving.simulation.simulation_configuration import analytical_execution_config
        from evaluation.serving.simulation.simulation_runner import _parse_args

        manifest = load_experiment_manifest(
            ROOT / "configs/evaluation/experiments/eda_chiplet_tp2_sweep.json",
            project_root=ROOT)
        plan = materialize_cpu_simulation_plan(
            manifest.cells[0], ROOT / "build/test_analytical_cli_adapter")
        args = _parse_args(plan["command"][3:])
        self.assertEqual(analytical_execution_config(args), self.execution_config())
