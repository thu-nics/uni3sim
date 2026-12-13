"""Boundaries and hand-derived work examples for hypothetical chiplets."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from src.serving.kernel_lowering.analytical_lowering import lower_analytical_node as lower_node
from src.kernel.analytical.mapping import DENSE_BF16_V1 as MODEL
from src.kernel.analytical.models import resolve_model


def demand(spec):
    return resolve_model(spec.analytical_model).demand(spec)


def predict(spec, hardware):
    return resolve_model(spec.analytical_model).predict(spec, hardware)

from src.kernel.hardware_ids import canonical_hardware_id, normalize_hardware_id
from src.kernel.hardware_spec import HWSpec
from src.kernel.kernel_base import create_predictor
from src.kernel.resource_usage import kernel_resource_usage
from src.serving.workload.workload_graph import WorkloadNode, WorkloadKind
from src.serving.kv_cache.kv_capacity import load_runtime_memory_policy
from evaluation.serving.simulation.execution_artifact import performance_timing_status

ROOT = Path(__file__).resolve().parents[3]


class ChipletChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hardware = HWSpec(ROOT / 'configs/hardware/chiplet_reference.yaml')
        cls.raw = yaml.safe_load((ROOT / 'configs/hardware/chiplet_reference.yaml').read_text())

    def load(self, cfg):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'chiplet.yaml'; p.write_text(yaml.safe_dump(cfg))
            return HWSpec(p)

    def node(self, kind, variant, shape, dtype='bf16', **attrs):
        return WorkloadNode('test', kind, 'main', shape, dtype=dtype, variant=variant, rank=0,
            attributes={'launch_policy':'analytical_launch','symbolic_tensor_inputs':('input',), **attrs})

    def gemm(self):
        return lower_node(self.node(WorkloadKind.LINEAR, 'gemm', {'b':1,'m':2,'n':3,'k':4},
            has_bias=False, weight_dtype='bf16', weight_group_size=0), self.hardware)

    def test_identity_is_explicit_and_vendor_profiles_stay_strict(self):
        self.assertEqual(canonical_hardware_id('chiplet_mydesign'), 'chiplet_mydesign')
        self.assertEqual(normalize_hardware_id('my_design'), 'my_design')
        for bad in ('chiplet_', 'chiplet_/escape'):
            with self.assertRaises(ValueError): canonical_hardware_id(bad)
        cfg=copy.deepcopy(self.raw);cfg['features'].pop('chiplet_model')
        with self.assertRaises(ValueError):self.load(cfg)
        cfg=copy.deepcopy(self.raw);cfg['hardware_id']='nvidia_a800'
        with self.assertRaises(ValueError):self.load(cfg)

    def test_missing_non_tensor_rate_rejected(self):
        cfg=copy.deepcopy(self.raw);cfg['components']=[c for c in cfg['components'] if c['role']!='compute_sfu']
        with self.assertRaises(ValueError):self.load(cfg)

    def test_hand_derived_matrix_work_and_operand_bytes(self):
        spec=self.gemm()
        self.assertEqual(demand(spec).compute_by_role['compute_tensor'],48)
        self.assertEqual(demand(spec).memory[0].read_bytes,40)
        self.assertEqual(demand(spec).memory[0].write_bytes,12)
        self.assertIsNone(spec.launch)
        usage=kernel_resource_usage(spec,self.hardware)
        self.assertEqual(usage['logical_bytes'],52)
        self.assertEqual(usage['memory_traffic']['l2']['availability'],'unavailable')
        self.assertEqual(usage['tensor_work']['operations_by_role'],{'compute_tensor':48})

    def test_bottleneck_can_be_compute_or_memory_and_unused_rate_does_not_change_time(self):
        spec=self.gemm();cfg=copy.deepcopy(self.raw)
        for c in cfg['components']:c['capacity_per_second']=10**15
        cfg['components'][0]['capacity_per_second']=48
        self.assertAlmostEqual(predict(spec,self.load(cfg)).t_total_s,1)
        cfg['components'][0]['capacity_per_second']=96
        self.assertAlmostEqual(predict(spec,self.load(cfg)).t_total_s,.5)
        cfg['components'][-1]['capacity_per_second']=26
        self.assertAlmostEqual(predict(spec,self.load(cfg)).t_total_s,2)
        cfg['components'][0]['capacity_per_second']=192
        self.assertAlmostEqual(predict(spec,self.load(cfg)).t_total_s,2)

    def test_causal_attention_uses_request_boundaries_and_replicated_gqa_reuse(self):
        node=self.node(WorkloadKind.FLASH_ATTN,'prefill',
            {'batch':2,'q_len':2,'kv_len':5,'head_dim':4,'num_query_heads':4,'num_kv_heads':1},
            causal=True,kv_layout='paged_varlen',graph_runtime_mode='NONE',q_lens=(2,1),kv_lens=(5,3))
        # Request1 sees4+5 keys; request2 sees3: twelve pairs.
        spec=lower_node(node,self.hardware)
        self.assertEqual(demand(spec).compute_by_role['compute_tensor'],4*12*4*4)
        self.assertEqual(demand(spec).memory[0].read_bytes,2*4*(3*4+2*8))
        self.assertEqual(demand(spec).memory[0].write_bytes,2*4*3*4)
        invalid=node.with_attributes({**node.attributes,'q_lens':(6,1)})
        with self.assertRaises(ValueError):lower_node(invalid,self.hardware)

    def test_quantized_and_unknown_source_work_rejected(self):
        node=self.node(WorkloadKind.LINEAR,'gemm',{'b':1,'m':2,'n':3,'k':4},
            has_bias=False,weight_dtype='fp8',weight_group_size=128)
        with self.assertRaises(NotImplementedError):lower_node(node,self.hardware)
        node=self.node(WorkloadKind.VECTOR,'new_unmodeled_op',{'elements':8})
        with self.assertRaises(NotImplementedError):lower_node(node,self.hardware)

    def test_custom_compute_cannot_claim_native_launch_or_vendor_identity(self):
        spec=self.gemm()
        with self.assertRaises(ValueError):replace(spec,hardware_id='nvidia_a800')
        with self.assertRaises(ValueError):replace(spec,execution_support='supported',unsupported_reason=None)
        with self.assertRaises(TypeError):replace(spec,shape={**spec.shape,'m':True})
        with self.assertRaises(NotImplementedError):create_predictor(spec.kind).predict(spec,self.hardware,method='midlayer')

    def test_native_d2d_service_also_accepts_custom_chiplet(self):
        from evaluation.serving.integration.test_d2d import kernel
        from src.kernel.d2d import D2DParameters
        spec=replace(kernel(D2DParameters(1e9,10,5)),hardware_id=self.hardware.hardware_id)
        p=create_predictor(spec.kind).predict(spec,self.hardware,method='roofline')
        self.assertAlmostEqual(p.t_total_s,1025e-9)

    def test_memory_policy_is_assumed_not_verified(self):
        policy=load_runtime_memory_policy(ROOT / 'configs/runtime_memory/chiplet/chiplet_reference.json').policy_for_pool('main')
        self.assertEqual(policy.evidence_status,'unverified_analytical_assumption')
        self.assertGreater(policy.non_kv_reserve_bytes,0)
        self.assertEqual(policy.binding.hardware_id,self.hardware.hardware_id)

    def test_distinct_scenario_status_retains_a800_status(self):
        self.assertEqual(performance_timing_status('analytical_launch',('chiplet_reference',),
            analytical_contracts={'chiplet_reference': self.hardware.analytical_contract.manifest()}),
            'projected_analytical_chiplet_scenario')
        self.assertEqual(performance_timing_status('analytical_launch',('nvidia_a800',)),
            'unsupported_a800_analytical_launch')

    def test_allocator_receipt_accepts_only_audited_wheels(self):
        from src.serving.kv_cache.vllm_allocation import VLLMKVAllocation, _pinned_allocator_identity
        from src.serving.backend.vllm_scheduler_process import _ACCEPTED_PACKAGE_PYTHON_MANIFEST_SHA256S
        values={**_pinned_allocator_identity(), 'kv_spec_type':'FullAttentionSpec',
            'kv_block_size_tokens':16,'max_model_len':128,'kv_page_size_bytes_per_layer':32768,
            'num_kv_blocks':8,'worker_num_kv_blocks':(8,8),
            'worker_allocated_tensor_bytes':(262144,262144),'scheduler_tensor_owners':(('layer0',),)}
        for manifest in _ACCEPTED_PACKAGE_PYTHON_MANIFEST_SHA256S:
            VLLMKVAllocation(**{**values,'package_python_manifest_sha256':manifest})
        with self.assertRaises(ValueError):
            VLLMKVAllocation(**{**values,'package_python_manifest_sha256':'f'*64})
        with self.assertRaises(ValueError):
            VLLMKVAllocation(**{**values,'source_commit':'f'*40})

    def test_sampler_int64_output_preserves_typed_bytes(self):
        node=self.node(WorkloadKind.VECTOR,'vllm_plain_greedy_sample',
            {'elements':2,'rows':2,'vocab':100},dtype='int64',stage='output_int32')
        spec=lower_node(node,self.hardware)
        self.assertEqual((demand(spec).memory[0].read_bytes,demand(spec).memory[0].write_bytes),(16,8))

    def test_cli_excludes_debug_capacity_and_wider_parallelism(self):
        import contextlib,io
        from evaluation.serving.experiments.experiment_plan import materialize_cpu_simulation_plan
        from evaluation.serving.experiments.experiment_manifest import load_experiment_manifest, ManifestValidationError
        manifest=load_experiment_manifest(ROOT/'configs/evaluation/experiments/eda_chiplet_tp2_sweep.json',project_root=ROOT)
        cell=manifest.cells[0]
        for options in ({**cell.options,'runtime-memory-policy':None,'debug-num-kv-blocks':8},
                        {**cell.options,'prefill-tp-size':4}):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(ManifestValidationError):
                materialize_cpu_simulation_plan(replace(cell,options=options),ROOT/'build/test_chiplet_rejection')

    def test_frozen_pre_refactor_operator_ledger(self):
        # Independent data captured from the successful original execution,
        # before replacing its implementation. This is not a rederived oracle.
        fixture=json.loads((ROOT/'evaluation/serving/integration/fixtures/dense_bf16_v1.json').read_text())
        self.assertEqual(len(fixture['cases']),48)
        for item in fixture['cases']:
            source=item['source']
            with self.subTest(kind=source['kind'],variant=source['variant'],shape=source['shape']):
                node=WorkloadNode(**{**source,'kind':WorkloadKind(source['kind'])})
                spec=lower_node(node,self.hardware)
                d=demand(spec)
                actual={**d.compute_by_role,'read_bytes':d.memory[0].read_bytes,'write_bytes':d.memory[0].write_bytes}
                self.assertEqual(actual,item['expected'])
                self.assertEqual(dict(spec.shape),source['shape'])
                self.assertEqual(spec.variant,source['variant'])
                self.assertEqual(spec.dtype,source['dtype'])

    def test_common_compute_invariants_and_unknown_models_fail_closed(self):
        spec=self.gemm()
        from src.kernel.kernel_spec import KernelKind
        from evaluation.serving.integration.test_d2d import kernel
        from src.kernel.d2d import D2DParameters
        invalid=(
            {'transfer':kernel(D2DParameters(1e9,10,5)).transfer},
            {'dtype':None}, {'variant':''}, {'shape':{'b':1,'m':0,'n':3,'k':4}},
            {'shape':{**spec.shape,'read_bytes':4}}, {'kind':KernelKind.VECTOR},
            {'analytical_model':'missing_model_v9'}, {'analytical_model':None},
        )
        for values in invalid:
            with self.subTest(values=values),self.assertRaises((ValueError,TypeError,NotImplementedError)):
                replace(spec,**values)
        transfer=kernel(D2DParameters(1e9,10,5))
        with self.assertRaises(ValueError):replace(transfer,analytical_model=MODEL)

    def test_work_contract_is_immutable_and_mapping_is_independent_of_hardware(self):
        from dataclasses import FrozenInstanceError
        from src.kernel.analytical.contracts import LogicalWork, OperationCount
        from src.kernel.analytical.mapping import map_dense_bf16_v1
        model=resolve_model(MODEL)
        spec=self.gemm()
        work=model.work_builder(spec)
        with self.assertRaises(FrozenInstanceError):work.operands[0].read_bytes=0
        with self.assertRaises(TypeError):spec.shape['m']=8
        changed=replace(work,operations=work.operations+(OperationCount('unmapped_operation',1),))
        with self.assertRaises(ValueError):map_dense_bf16_v1(changed)
        self.assertEqual(work.read_bytes,40)
        self.assertEqual(work.write_bytes,12)
        self.assertEqual(map_dense_bf16_v1(work).memory_policy_id,'compulsory_dram_v1')

    def test_memo_respects_geometry_and_hardware_and_resource_exports_agree(self):
        from src.serving.kernel_lowering.kernel_predict import KernelPredictionMemo, _contract_cache_key
        spec=self.gemm()
        cfg=copy.deepcopy(self.raw)
        cfg['components'][-1]['capacity_per_second']//=2
        slower=self.load(cfg)
        memo=KernelPredictionMemo()
        first=memo.predict(spec,self.hardware,'roofline')
        again=memo.predict(spec,self.hardware,'roofline')
        second=memo.predict(spec,slower,'roofline')
        self.assertEqual(first.t_total_s,again.t_total_s)
        self.assertGreater(second.t_total_s,first.t_total_s)
        changed=replace(spec,shape={**spec.shape,'m':4})
        self.assertNotEqual(_contract_cache_key(spec),_contract_cache_key(changed))
        self.assertNotEqual(_contract_cache_key(spec),_contract_cache_key(replace(spec,attributes={**spec.attributes,'source_note':'different'})))
        self.assertEqual(kernel_resource_usage(spec,self.hardware)['logical_bytes'],
            demand(spec).memory[0].read_bytes+demand(spec).memory[0].write_bytes)

    def test_export_retains_operator_and_explicit_analytical_evidence(self):
        from evaluation.serving.simulation.execution_artifact import _kernel_spec_manifest
        spec=self.gemm()
        export=_kernel_spec_manifest(spec)
        self.assertEqual(export['shape'],dict(spec.shape))
        self.assertEqual(export['variant'],'gemm')
        self.assertEqual(export['analytical_model'],MODEL)
        self.assertEqual(export['execution_support'],'unsupported')
        work=export['analytical_work']
        self.assertEqual(work['schema_version'],1)
        self.assertEqual(work['logical_work']['model_id'],MODEL)
        self.assertEqual(work['resource_demand']['memory'][0]['read_bytes'],40)
        self.assertEqual(sum(operand['read_bytes'] for operand in work['logical_work']['operands']),40)

    def test_core_analytical_modules_do_not_import_serving(self):
        import ast
        paths=list((ROOT/'src/kernel/analytical').glob('*.py'))+[ROOT/'src/kernel/chiplet.py']
        for path in paths:
            for node in ast.walk(ast.parse(path.read_text())):
                modules=([node.module or ''] if isinstance(node,ast.ImportFrom)
                    else [name.name for name in node.names] if isinstance(node,ast.Import) else [])
                self.assertFalse(any(module.startswith('src.serving') for module in modules),str(path))

    def test_native_memory_binding_does_not_infer_execution_from_variant(self):
        from src.serving.kernel_lowering.memory_bindings import SourceCallMemory, TraceMemoryContext
        from src.serving.kernel_lowering.kernel_plan import KernelCall
        from unittest.mock import patch
        source=SourceCallMemory('test',0,'main',(),(),(),(),(),WorkloadKind.LINEAR,'gemm',{})
        context=TraceMemoryContext((source,))
        call=KernelCall('call',self.gemm(),'main',0,'compute',('test',))
        with patch('src.serving.kernel_lowering.memory_bindings._bind_gemm',side_effect=AssertionError('native ABI used')):
            bound=context.bind_call(call)
        self.assertIsNone(bound.memory_bindings)
        self.assertIs(bound.memory_source,source)
        self.assertEqual(bound.memory_unbound_reason,'analytical_logical_payload_native_memory_binding_unavailable')


if __name__ == '__main__':unittest.main()
