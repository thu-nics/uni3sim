"""Compare the structural migration against frozen pre-refactor executions.

Only evidence representation may differ. This gate requires exact v1 numerical
outputs, call dependencies, execution intervals, communication and KV budgets.
"""
import argparse
import hashlib
import json
from pathlib import Path


def _require_equal(old, new, label):
    if old != new:
        raise ValueError(f"structural refactor changed {label}")


def compare_result(baseline_path, current_path):
    baseline_path, current_path = Path(baseline_path), Path(current_path)
    baseline_bytes, current_bytes = baseline_path.read_bytes(), current_path.read_bytes()
    old, new = json.loads(baseline_bytes), json.loads(current_bytes)
    for key in ("workload_hash", "metrics", "performance_timing_status", "kv_capacity", "integration"):
        _require_equal(old.get(key), new.get(key), key)
    old_steps = old["execution_artifact"]["steps"]
    new_steps = new["execution_artifact"]["steps"]
    _require_equal(len(old_steps), len(new_steps), "step count")
    compute_count = communication_count = dependencies = 0
    for before, after in zip(old_steps, new_steps, strict=True):
        for key in ("step_id", "backend_step", "schedule_interval", "predictions", "execution_timeline"):
            _require_equal(before[key], after[key], f"{before['step_id']} {key}")
        # The source DAG should itself be identical, not merely equal in size.
        _require_equal(before["workload_graph"], after["workload_graph"], "source workload graph")
        old_calls, new_calls = before["kernel_plan"]["calls"], after["kernel_plan"]["calls"]
        _require_equal(len(old_calls), len(new_calls), "kernel call count")
        nodes = {node["node_id"]: node for node in after["workload_graph"]["nodes"]}
        for old_call, new_call in zip(old_calls, new_calls, strict=True):
            # Binding evidence changes intentionally; execution topology cannot.
            for key in ("call_id", "pool_name", "rank", "resource", "source_node_ids", "dependencies"):
                _require_equal(old_call[key], new_call[key], f"kernel call {key}")
            dependencies += len(new_call["dependencies"])
            old_spec, new_spec = old_call["kernel_spec"], new_call["kernel_spec"]
            for key in ("kind", "hardware_id", "dtype", "launch", "transfer"):
                _require_equal(old_spec[key], new_spec[key], f"kernel spec {key}")
            if old_spec["kind"] == "COMMUNICATION":
                _require_equal(old_spec, new_spec, "communication contract")
                communication_count += 1
                continue
            source, = (nodes[name] for name in new_call["source_node_ids"])
            _require_equal(source["shape"], new_spec["shape"], "retained original shape")
            _require_equal(source["variant"], new_spec["variant"], "retained semantic variant")
            ledger = new_spec["analytical_work"]
            demand = ledger["resource_demand"]
            mapped = {row["role"]: row["operations"] for row in demand["compute"]}
            memory, = demand["memory"]
            mapped.update(read_bytes=memory["read_bytes"], write_bytes=memory["write_bytes"])
            if old_spec.get("analytical_model") is not None:
                for key in ("shape", "variant", "attributes", "analytical_model", "analytical_work",
                            "execution_support", "unsupported_reason"):
                    _require_equal(old_spec[key], new_spec[key], f"analytical contract {key}")
            else:
                _require_equal(old_spec["shape"], mapped, "pre-refactor operation/byte counts")
            for direction in ("read_bytes", "write_bytes"):
                _require_equal(mapped[direction], sum(item[direction] for item in ledger["logical_work"]["operands"]),
                    f"logical operand {direction}")
            compute_count += 1
    return {"status": "passed", "baseline": str(baseline_path), "current": str(current_path),
        "baseline_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        "current_sha256": hashlib.sha256(current_bytes).hexdigest(), "steps": len(new_steps),
        "compute_calls_checked": compute_count, "communication_calls_checked": communication_count,
        "dependencies_checked": dependencies,
        "checks": ["exact per-call predictions", "exact execution intervals and reservations",
            "unchanged source DAG and dependencies", "exact requests and serving metrics",
            "exact native KV allocation and capacity budgets", "unchanged D2D contracts",
            "retained semantic shape and variant", "exact logical operation/byte counts"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("configs/evaluation/experiments/eda_chiplet_tp2_sweep.json"))
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    cases = []
    for cell in manifest["cells"]:
        current = args.run_dir / cell["id"]
        attempts = sorted(current.glob("attempt-[0-9][0-9][0-9][0-9]"))
        if attempts:
            current = attempts[-1]
        row = compare_result(args.baseline_dir / cell["id"] / "result.json", current / "result.json")
        row["case_id"] = cell["id"]
        cases.append(row)
    result = {"status": "passed", "scope": "structural v1 migration; exact numerical equivalence", "cases": cases}
    output = args.run_dir / "refactor_regression.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "cases": len(cases), "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
