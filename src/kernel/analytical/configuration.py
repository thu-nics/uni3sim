"""Explicit analytical hardware declarations, independent of design names."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from src.kernel.hardware_ids import CANONICAL_HARDWARE_IDS, normalize_hardware_id
from .mapping import DENSE_BF16_V1

if TYPE_CHECKING:
    from src.kernel.hardware_spec import HWSpec

DENSE_EXECUTION_V1 = "vllm_0_11_dense_bf16_tp2_v1"

# The sole declaration of legal model/software-profile combinations.
_MODEL_BY_EXECUTION_PROFILE: Mapping[str, str] = MappingProxyType({
    DENSE_EXECUTION_V1: DENSE_BF16_V1,
})


@dataclass(frozen=True)
class AnalyticalContract:
    model_id: str
    execution_profile: str

    def __post_init__(self) -> None:
        from .models import resolve_model

        resolve_model(self.model_id)
        if not isinstance(self.execution_profile, str):
            raise ValueError("execution_profile must be a registered profile name")
        expected_model = _MODEL_BY_EXECUTION_PROFILE.get(self.execution_profile)
        if expected_model != self.model_id:
            raise ValueError("unsupported analytical model/execution profile combination")

    def manifest(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "execution_profile": self.execution_profile,
        }


def _feature_name(features: Mapping[str, object], name: str) -> str:
    value = features[name]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def contract_from_features(
    features: Mapping[str, object],
) -> AnalyticalContract | None:
    """Read legacy or explicit fields, never a hardware ID prefix."""
    legacy = "chiplet_model" in features
    explicit = "analytical_model" in features or "execution_profile" in features
    if legacy and explicit:
        raise ValueError("legacy and explicit analytical declarations cannot be mixed")
    if legacy:
        return AnalyticalContract(
            _feature_name(features, "chiplet_model"), DENSE_EXECUTION_V1)
    if explicit:
        if "analytical_model" not in features or "execution_profile" not in features:
            raise ValueError("analytical_model and execution_profile must be declared together")
        return AnalyticalContract(
            _feature_name(features, "analytical_model"),
            _feature_name(features, "execution_profile"))
    return None


def analytical_contracts(
    hardware_by_id: Mapping[str, HWSpec],
) -> dict[str, dict[str, str]]:
    result = {}
    for name, hardware in hardware_by_id.items():
        contract = getattr(hardware, "analytical_contract", None)
        if contract is not None:
            result[name] = contract.manifest()
    return result


def validate_contract_manifests(
    hardware_ids: Iterable[str],
    contracts: Mapping[str, object] | None,
) -> dict[str, AnalyticalContract]:
    """Validate declarations consumed by result and recovery readers."""
    if contracts is None:
        return {}
    if not isinstance(contracts, Mapping) or set(contracts) - set(hardware_ids):
        raise ValueError("analytical contracts must belong to loaded hardware")
    result = {}
    for name, value in contracts.items():
        if normalize_hardware_id(name) in CANONICAL_HARDWARE_IDS:
            raise ValueError("analytical designs cannot claim a calibrated vendor identity")
        if not isinstance(value, Mapping):
            raise ValueError("analytical contract manifest must be a mapping")
        if set(value) != {"model_id", "execution_profile"}:
            raise ValueError("invalid analytical contract manifest")
        result[name] = AnalyticalContract(
            _feature_name(value, "model_id"),
            _feature_name(value, "execution_profile"))
    return result
