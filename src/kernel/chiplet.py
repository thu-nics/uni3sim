"""Compatibility names for existing v1 chiplet configuration consumers.

Operator lowering lives in serving/kernel_lowering/analytical_lowering.py.
Logical work, resource mapping and prediction live in kernel/analytical/.
Identity helpers are legacy compatibility exports only. Runtime model and
software selection use explicit analytical contracts, independent of names.
"""
from src.kernel.analytical.mapping import DENSE_BF16_V1 as MODEL, LIMITATIONS, ROLES
from src.kernel.hardware_ids import is_chiplet_id
