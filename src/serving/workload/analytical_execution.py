"""Reviewed software profiles for analytical designs; no CLI dependencies."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from src.kernel.analytical.configuration import AnalyticalContract, DENSE_EXECUTION_V1
from src.serving.parallelism.parallel_config import ParallelConfig

if TYPE_CHECKING:
    from src.kernel.hardware_spec import HWSpec
    from .model_config import ModelConfig


@dataclass(frozen=True)
class AnalyticalExecutionConfig:
    """Normalized execution choices shared by CLI and Python callers."""

    parallelism: ParallelConfig
    model_execution_version: str
    source: str | None
    graph_enabled: bool
    framework: str
    deployment_mode: str
    collective_backend: str
    integration_declared: bool
    memory_budget_declared: bool
    debug_kv_blocks: int | None
    launch_policy: str
    prediction_method: str
    sampling_source: str | None
    timing_mode: str
    execution_mode: str
    scheduler_pipeline_depth: int
    async_scheduling: bool
    prefix_caching: bool
    kv_lifecycle_replay: bool
    additional_hardware: bool


@dataclass(frozen=True)
class DenseAnalyticalExecution:
    contract: AnalyticalContract

    def __post_init__(self) -> None:
        # Model/profile legality belongs to AnalyticalContract, not this class.
        if not isinstance(self.contract, AnalyticalContract):
            raise TypeError("dense execution requires a validated analytical contract")

    def validate_source(
        self,
        model: ModelConfig,
        parallel: ParallelConfig,
        *,
        version: str,
        source: str | None,
        graph_enabled: bool = False,
    ) -> None:
        self._validate_model(model)
        self._validate_parallelism(parallel)
        if version != "vllm_0_11_0":
            raise ValueError("analytical dense v1 requires vLLM0.11 model execution")
        if source != "cuda_eager_inplace":
            raise ValueError("analytical dense v1 requires the CUDA eager symbolic source")
        if graph_enabled:
            raise ValueError("analytical dense v1 requires eager execution without graphs")

    @staticmethod
    def _validate_model(model: ModelConfig) -> None:
        if model.model_type not in ("qwen3", "llama") or model.num_experts:
            raise ValueError("analytical dense v1 supports dense Qwen3/Llama only")
        if model.compute_dtype != "bf16" or model.weight_dtype != "bf16":
            raise ValueError("analytical dense v1 requires BF16 compute and weights")

    @staticmethod
    def _validate_parallelism(parallel: ParallelConfig) -> None:
        if parallel.tensor_parallel_size != 2:
            raise ValueError("analytical dense v1 requires TP2")
        if parallel.enable_expert_parallel:
            raise ValueError("analytical dense v1 does not support expert parallelism")
        axes = {
            "PP": parallel.pipeline_parallel_size,
            "SP": parallel.sequence_parallel_size,
            "CP": parallel.context_parallel_size,
            "DP": parallel.data_parallel_size,
        }
        for axis, size in axes.items():
            if size != 1:
                raise ValueError(f"analytical dense v1 requires {axis}1")

    def rope_program(self, scaling_type: str) -> str:
        if scaling_type != "default":
            raise NotImplementedError("analytical dense v1 requires default full-width RoPE")
        from .rope_dispatch import ROPE_PROGRAM_FUSED

        return ROPE_PROGRAM_FUSED

    def validate(
        self,
        config: AnalyticalExecutionConfig,
        model: ModelConfig,
    ) -> None:
        if not isinstance(config, AnalyticalExecutionConfig):
            raise TypeError("analytical execution requires a normalized execution config")
        self.validate_source(
            model, config.parallelism,
            version=config.model_execution_version,
            source=config.source,
            graph_enabled=config.graph_enabled)
        self._validate_deployment(config)
        self._validate_memory(config)
        self._validate_execution(config)
        self._validate_scheduler(config)

    @staticmethod
    def _validate_deployment(config: AnalyticalExecutionConfig) -> None:
        if config.framework != "vllm" or config.deployment_mode != "colocated":
            raise ValueError("analytical dense v1 requires colocated vLLM deployment")
        if config.collective_backend != "analytical_d2d_v1" or not config.integration_declared:
            raise ValueError("analytical dense v1 requires explicit D2D integration")
        if config.additional_hardware:
            raise ValueError("analytical dense v1 requires one homogeneous hardware pool")

    @staticmethod
    def _validate_memory(config: AnalyticalExecutionConfig) -> None:
        if not config.memory_budget_declared or config.debug_kv_blocks is not None:
            raise ValueError("analytical dense v1 requires byte memory budgets without debug KV blocks")
        if config.prefix_caching or config.kv_lifecycle_replay:
            raise ValueError("analytical dense v1 does not support prefix caching or KV replay")

    @staticmethod
    def _validate_execution(config: AnalyticalExecutionConfig) -> None:
        if config.launch_policy != "analytical_launch" or config.prediction_method != "roofline":
            raise ValueError("analytical dense v1 requires analytical launch and Roofline prediction")
        if config.sampling_source != "vllm_0_11_plain_greedy_bf16":
            raise ValueError("analytical dense v1 requires the vLLM0.11 BF16 greedy sampler")
        if config.timing_mode != "device_only" or config.execution_mode != "reference":
            raise ValueError("analytical dense v1 requires device-only reference execution")

    @staticmethod
    def _validate_scheduler(config: AnalyticalExecutionConfig) -> None:
        if config.scheduler_pipeline_depth != 1 or config.async_scheduling:
            raise ValueError("analytical dense v1 requires synchronous scheduling at pipeline depth 1")


# Dispatch owns implementations; legal model/profile pairs are declared in kernel.
_PROFILE_IMPLEMENTATIONS: Mapping[str, type[DenseAnalyticalExecution]] = MappingProxyType({
    DENSE_EXECUTION_V1: DenseAnalyticalExecution,
})


def resolve_execution_profile(contract: AnalyticalContract) -> DenseAnalyticalExecution:
    if not isinstance(contract, AnalyticalContract):
        raise TypeError("execution profile requires a validated analytical contract")
    implementation = _PROFILE_IMPLEMENTATIONS.get(contract.execution_profile)
    if implementation is None:
        raise ValueError(f"no serving implementation for profile: {contract.execution_profile!r}")
    return implementation(contract)


def execution_profile_for(hardware: HWSpec) -> DenseAnalyticalExecution | None:
    contract = getattr(hardware, "analytical_contract", None)
    return None if contract is None else resolve_execution_profile(contract)
