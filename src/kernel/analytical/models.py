"""Closed analytical model declarations shared by validation, prediction and export.

A model is selected explicitly by KernelSpec.analytical_model. Native execution
selection is unchanged. New implementations are reviewed code, not YAML imports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable

from .contracts import LogicalWork, ResourceDemand
from .dense_bf16_v1 import build_logical_work
from .mapping import DENSE_BF16_V1, LIMITATIONS, map_dense_bf16_v1

if TYPE_CHECKING:
    from src.kernel.hardware_spec import HWSpec
    from src.kernel.kernel_spec import KernelPrediction, KernelSpec


@dataclass(frozen=True)
class AnalyticalModel:
    model_id: str
    work_builder: Callable[[KernelSpec], LogicalWork]
    resource_mapper: Callable[[LogicalWork], ResourceDemand]

    def logical_work(self, spec: KernelSpec) -> LogicalWork:
        from src.kernel.hardware_ids import CANONICAL_HARDWARE_IDS

        if spec.analytical_model != self.model_id:
            raise ValueError("analytical model and kernel declaration disagree")
        if spec.hardware_id in CANONICAL_HARDWARE_IDS:
            raise ValueError("analytical compute requires a custom design identity")
        if spec.launch is not None or spec.transfer is not None:
            raise ValueError("analytical compute requires an unbound compute operator")
        if (spec.execution_support != "unsupported"
                or spec.unsupported_reason != "launch_selector_unavailable"):
            raise ValueError("analytical compute cannot claim native execution support")
        if spec.anonymous_l2_dirty_bytes:
            raise ValueError("analytical dense v1 does not model dirty L2 state")
        return self.work_builder(spec)

    def validate_spec(self, spec: KernelSpec) -> None:
        self.logical_work(spec)

    def demand(self, spec: KernelSpec) -> ResourceDemand:
        return self.resource_mapper(self.logical_work(spec))

    def _validate_hardware(self, spec: KernelSpec, hardware: HWSpec) -> None:
        if spec.hardware_id != hardware.hardware_id:
            raise ValueError("analytical kernel and hardware identities disagree")
        if not getattr(hardware, "roofline_only", False):
            raise ValueError("analytical dense v1 requires aggregate Roofline hardware")
        if getattr(hardware, "analytical_model", None) != self.model_id:
            raise ValueError("analytical model and hardware configuration disagree")

    def predict(self, spec: KernelSpec, hardware: HWSpec) -> KernelPrediction:
        from .roofline import predict_demand

        self._validate_hardware(spec, hardware)
        return predict_demand(self.demand(spec), hardware)

    def resource_usage(self, spec: KernelSpec, hardware: HWSpec) -> dict[str, object]:
        from .roofline import resource_usage

        self._validate_hardware(spec, hardware)
        return resource_usage(
            self.demand(spec), hardware, model_id=self.model_id, dtype=spec.dtype)

    def work_manifest(self, spec: KernelSpec) -> dict[str, object]:
        work = self.logical_work(spec)
        demand = self.resource_mapper(work)
        return {
            "schema_version": 1,
            "logical_work": asdict(work),
            "resource_demand": asdict(demand),
            "limitations": list(LIMITATIONS),
        }


_MODELS = MappingProxyType({
    DENSE_BF16_V1: AnalyticalModel(
        DENSE_BF16_V1, build_logical_work, map_dense_bf16_v1),
})


def resolve_model(model_id: str) -> AnalyticalModel:
    if not isinstance(model_id, str) or model_id not in _MODELS:
        raise ValueError(f"unknown analytical model: {model_id!r}")
    return _MODELS[model_id]
