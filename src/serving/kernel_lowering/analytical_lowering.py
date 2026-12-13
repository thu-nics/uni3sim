"""Serving adapter: retain source operator semantics, never compute service here."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.kernel.kernel_spec import KernelKind, KernelSpec
from src.kernel.analytical.models import resolve_model
from src.serving.workload.workload_graph import WorkloadKind, WorkloadNode

if TYPE_CHECKING:
    from src.kernel.hardware_spec import HWSpec

_KIND = {
    WorkloadKind.LINEAR: KernelKind.GEMM,
    WorkloadKind.LM_HEAD: KernelKind.GEMM,
    WorkloadKind.FLASH_ATTN: KernelKind.FLASH_ATTN,
    WorkloadKind.KV_UPDATE: KernelKind.KV_CACHE,
    WorkloadKind.NORM: KernelKind.VECTOR,
    WorkloadKind.ACTIVATION: KernelKind.VECTOR,
    WorkloadKind.ROTARY: KernelKind.VECTOR,
    WorkloadKind.GATHER: KernelKind.VECTOR,
    WorkloadKind.ELEMENTWISE: KernelKind.VECTOR,
    WorkloadKind.VECTOR: KernelKind.VECTOR,
}


def lower_analytical_node(node: WorkloadNode, hardware: HWSpec) -> KernelSpec:
    """Convert one typed logical operator; preserve geometry and semantic variant."""
    model_id = hardware.analytical_model
    resolve_model(model_id)
    if (node.attributes.get("launch_policy") != "analytical_launch"
            or "symbolic_tensor_inputs" not in node.attributes):
        raise NotImplementedError("analytical lowering requires typed virtual source operators")
    if node.kind not in _KIND:
        raise NotImplementedError(f"no analytical lowering for {node.kind.value}")
    # Symbolic tensor IDs belong to the DAG. Keep semantic source attributes
    # (including layout/branch facts) in the modeling primitive, without IDs
    # that would defeat reuse of the same operator across layers.
    attributes = {name: value for name, value in node.attributes.items()
                  if not name.startswith("symbolic_") and name != "launch_policy"}
    if "source_kind" in attributes and attributes["source_kind"] != node.kind.value:
        raise ValueError("source operator kind conflicts with analytical lowering")
    return KernelSpec(kind=_KIND[node.kind], hardware_id=hardware.hardware_id,
        shape=dict(node.shape), dtype=node.dtype, variant=node.variant,
        attributes={**attributes, "source_kind": node.kind.value}, analytical_model=model_id,
        execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
