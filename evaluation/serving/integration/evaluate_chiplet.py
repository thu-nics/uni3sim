"""Evaluate explicit compute/memory/fabric scenarios with native CPU TP2 scheduling."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluation.serving.integration.evaluate_d2d import close, fingerprint, inspect_result, require
from src.kernel.analytical.mapping import DENSE_BF16_V1 as MODEL, ROLES, LIMITATIONS
from src.kernel.hardware_spec import HWSpec
from src.serving.deployment.integration_config import load_integration_config

ROOT = Path(__file__).resolve().parents[3]


def inspect_chiplet(path, hardware_path, integration):
    row, traffic, services, durations = inspect_result(path, integration)
    data = json.loads(path.read_text())
    hardware = HWSpec(hardware_path)
    require(hardware.analytical_model == MODEL, "expected explicit chiplet hardware")
    require(row['hardware_config_sha256'] == hashlib.sha256(Path(hardware_path).read_bytes()).hexdigest(),
        "hardware source changed since evaluation")
    require(data['performance_timing_status'] == 'projected_analytical_chiplet_scenario', "scenario must not claim calibrated timing")
    math_work, compute_services, read_bytes, write_bytes = [], [], 0, 0
    for step in data['execution_artifact']['steps']:
        predictions = {item['call_id']: item for item in step['predictions']}
        intervals = {item['call_id']:item for item in step['execution_timeline']['intervals']}
        for call in step['kernel_plan']['calls']:
            spec = call['kernel_spec']
            require(spec['hardware_id'] == hardware.hardware_id, "hardware ID lost in lowering")
            if spec['kind'] == 'COMMUNICATION':continue
            require(spec['launch'] is None and spec['execution_support'] == 'unsupported',
                    "analytical compute must not inherit GPU launch evidence")
            if spec.get('analytical_model') is not None:
                require(spec['analytical_model'] == MODEL, "unknown analytical compute model")
                evidence = spec['analytical_work']
                require(evidence['schema_version'] == 1 and evidence['logical_work']['model_id'] == MODEL,
                        "analytical work evidence version mismatch")
                mapped = evidence['resource_demand']
                require(mapped['memory_policy_id'] == 'compulsory_dram_v1' and len(mapped['memory']) == 1,
                        "unexpected analytical memory policy")
                memory, = mapped['memory']
                require(memory['role'] == 'dram', "unexpected memory level")
                w = {item['role']:item['operations'] for item in mapped['compute']}
                require(set(w) == set(ROLES), "missing resource-role demand")
                w.update(read_bytes=memory['read_bytes'],write_bytes=memory['write_bytes'])
                for direction in ('read_bytes','write_bytes'):
                    require(sum(operand[direction] for operand in evidence['logical_work']['operands']) == w[direction],
                            "operand payload and mapped memory demand disagree")
                # Validate the serialized ledger against the public source geometry,
                # then independently price the exported demand below.
                from src.kernel.kernel_spec import KernelSpec
                from src.kernel.analytical.models import resolve_model
                reconstructed = KernelSpec(kind=spec['kind'], hardware_id=spec['hardware_id'],
                    shape=spec['shape'],dtype=spec['dtype'],variant=spec['variant'],attributes=spec['attributes'],
                    analytical_model=spec['analytical_model'],execution_support=spec['execution_support'],
                    unsupported_reason=spec['unsupported_reason'])
                expected = resolve_model(MODEL).work_manifest(reconstructed)
                require(json.loads(json.dumps(expected)) == evidence, "analytical source geometry/work evidence mismatch")
            else:
                # Read-only compatibility for results frozen before the structural
                # migration; the production lowering no longer emits this format.
                require(spec['variant'] == 'chiplet_dense_v1', "missing explicit analytical model")
                w = spec['shape']
            seconds = max([w[role]/hardware.resource_by_role(role).capacity for role in ROLES]
                + [(w['read_bytes']+w['write_bytes'])/hardware.resource_by_role('dram').capacity])
            require(close(predictions[call['call_id']]['t_total_s'],seconds), "compute service disagrees with declared resource model")
            interval=intervals[call['call_id']]
            require(close(interval['end_time_s']-interval['start_time_s'],seconds), "compute service lost from execution timeline")
            math_work.append((call['call_id'],spec['kind'],spec['dtype'],spec['shape'],spec['attributes'],
                spec.get('analytical_model'),spec.get('analytical_work'),call['dependencies']))
            compute_services.append(seconds)
            read_bytes+=w['read_bytes'];write_bytes+=w['write_bytes']
    kv = data['kv_capacity']
    require(kv['source']['mode'] == 'analytical' and len(kv['scheduler_pools']) == 1, "capacity must use byte budgets")
    pool, = kv['scheduler_pools']
    require(pool['runtime_memory_policy']['evidence_status']=='unverified_analytical_assumption', "reserves must remain explicit assumptions")
    allocation = pool['native_vllm_allocation']
    require(allocation is not None and allocation['num_kv_blocks']==pool['num_kv_blocks'], "missing native allocator receipt")
    require(allocation['worker_num_kv_blocks']==[pool['num_kv_blocks']]*2, "rank capacities disagree")
    budgets = pool['rank_budgets']
    require(len(budgets)==2, "expected two rank-local capacity budgets")
    for budget, allocated in zip(budgets,allocation['worker_allocated_tensor_bytes'],strict=True):
        require(budget['physical_hbm_bytes']==hardware.resource_by_role('dram').size_bytes, "capacity disconnected from hardware")
        require(budget['available_kv_bytes']==budget['utilized_hbm_bytes']-budget['model_weight_resident_bytes']-budget['non_kv_reserve_bytes'],
            "incomplete weight/reserve subtraction")
        require(0 < allocated <= budget['available_kv_bytes'], "native allocation exceeds modeled budget")
        require(allocated==pool['num_kv_blocks']*pool['kv_block_bytes'], "unexpected full-GQA block packing")
    row.update(hardware_id=hardware.hardware_id, tensor_operations_per_s=hardware.resource_by_role('compute_tensor').capacity,
        dram_bytes_per_s=hardware.resource_by_role('dram').capacity, dram_capacity_bytes=hardware.resource_by_role('dram').size_bytes,
        num_kv_blocks=pool['num_kv_blocks'],kv_block_bytes=pool['kv_block_bytes'],
        weight_bytes_per_rank=budgets[0]['model_weight_resident_bytes'],non_kv_reserve_bytes_per_rank=budgets[0]['non_kv_reserve_bytes'],
        capacity_evidence=pool['runtime_memory_policy']['evidence_status'],
        mathematical_work_sha256=fingerprint(math_work),logical_dram_read_bytes_sum=read_bytes,
        logical_dram_write_bytes_sum=write_bytes,compute_service_sum_s=sum(compute_services))
    return row


def summarize(manifest_path,run_dir):
    manifest_bytes=manifest_path.read_bytes()
    manifest=json.loads(manifest_bytes)
    rows=[]
    for cell in manifest['cells']:
        cell_dir=run_dir/cell['id']
        attempts=sorted(cell_dir.glob('attempt-[0-9][0-9][0-9][0-9]'))
        if attempts:cell_dir=attempts[-1]
        record=json.loads((cell_dir/'command_manifest.json').read_text())
        require(record['manifest_sha256']==hashlib.sha256(manifest_bytes).hexdigest(), 'experiment manifest changed')
        require(record['plan']['requested']==cell['simulation'], 'case settings changed')
        require(record['status']=='success' and record['returncode']==0
            and record['wrapper_and_simulation_entry_identities_match'] is True
            and record['request_preview_binding']=='matched', 'experiment wrapper checks failed')
        integration=load_integration_config(cell['simulation']['integration-config'])
        row=inspect_chiplet(cell_dir/'result.json',cell['simulation']['hardware-config'],integration)
        row.update(case_id=cell['id'],result_path=str(cell_dir/'result.json'))
        if rows:
            for key in ('mathematical_work_sha256','traffic_sha256','model_config_sha256','workload_hash'):
                require(row[key]==rows[0][key], f'fixed work changed across scenarios: {key}')
        rows.append(row)
    require(rows,'empty sweep')
    # Mechanism assertions concern this supplied six-case manifest only.
    by_id={row['case_id']:row for row in rows}
    if set(by_id)=={'reference','lower_compute','lower_memory_bandwidth','smaller_memory','lower_d2d_bandwidth','higher_d2d_latency'}:
        base=by_id['reference']
        require(by_id['lower_compute']['mean_ttft_s']>base['mean_ttft_s'], 'prefill did not expose compute sensitivity')
        require(by_id['lower_memory_bandwidth']['mean_tpot_s']>base['mean_tpot_s'], 'decode did not expose memory sensitivity')
        require(by_id['smaller_memory']['num_kv_blocks']<base['num_kv_blocks'], 'capacity sweep did not reach native allocator')
        require(close(by_id['smaller_memory']['schedule_end_s'],base['schedule_end_s']),
            'this capacity-nonbinding workload should retain its schedule')
        for case in ('lower_d2d_bandwidth','higher_d2d_latency'):
            require(by_id[case]['schedule_end_s']>base['schedule_end_s'], 'D2D service did not reach scheduler completion')
    summary={'status':'passed','model':MODEL,'scope':'fixed BF16 dense TP2 analytical sensitivity with native CPU vLLM0.11 scheduling; not physical accuracy validation',
        'limitations':list(LIMITATIONS),'cases':rows}
    (run_dir/'chiplet_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (run_dir/'chiplet_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    text=['# Chiplet compute / memory / D2D evaluation','',summary['scope'],'',
        '| Case | Dense TFLOP/s per die | DRAM TB/s per die | GB per die | KV blocks | TTFT ms | TPOT ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    text.extend(f"| {r['case_id']} | {r['tensor_operations_per_s']/1e12:g} | {r['dram_bytes_per_s']/1e12:g} | {r['dram_capacity_bytes']/1e9:g} | {r['num_kv_blocks']} | {r['mean_ttft_s']*1e3:.6f} | {r['mean_tpot_s']*1e3:.6f} |" for r in rows)
    text+=['','Capacity remains nonbinding for this workload: smaller capacity changes the KV pool, not token latency.',
        'DRAM bytes are logical per-operator operands under the model assumption; no physical cache/transaction trace.',
        'Every time is an uncalibrated analytical scenario estimate.']
    (run_dir/'chiplet_summary.md').write_text('\n'.join(text)+'\n')
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('configs/evaluation/experiments/eda_chiplet_tp2_sweep.json'))
    parser.add_argument('--run-dir',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu-run',action='store_true');mode.add_argument('--dry-run',action='store_true');mode.add_argument('--summarize-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv)
    if not args.summarize_only:
        command=[sys.executable,str(ROOT/'scripts/experiments/run_serving_experiments.py'),'--manifest',str(args.manifest),
            '--run-dir',str(args.run_dir),'--cpu-run' if args.cpu_run else '--dry-run']
        if args.resume:command.append('--resume')
        subprocess.run(command,check=True)
    if not args.dry_run:
        result=summarize(args.manifest,args.run_dir)
        print(json.dumps({'status':result['status'],'cases':len(result['cases']),'summary':str(args.run_dir/'chiplet_summary.md')}))
    return 0
