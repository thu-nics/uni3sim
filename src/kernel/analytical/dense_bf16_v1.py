"""Frozen v1 logical expression/operand model, independent of HWSpec and serving.

This structural migration preserves v1 counts, including its approximate vector
and softmax categories. It does not unify or recalibrate native GPU programs.
"""
from .contracts import LogicalWork, OperandPayload, OperationCount
from .mapping import DENSE_BF16_V1
from src.kernel.mathematical_work import dense_matmul_work


def _positive(shape, *names):
    for name in names:
        if name not in shape or type(shape[name]) is not int or shape[name] <= 0:
            raise ValueError(f"analytical operator requires positive shape.{name}")
    return tuple(shape[name] for name in names)


def build_logical_work(spec):
    shape, attributes, variant = spec.shape, spec.attributes, spec.variant
    source_kind = attributes.get("source_kind")
    if source_kind not in ("vector", "elementwise") and spec.dtype != "bf16":
        raise NotImplementedError("dense v1 compute/cache operators require BF16")
    widths = {"bf16": 2, "int32": 4, "int64": 8, "fp32": 4}
    if spec.dtype not in widths:
        raise NotImplementedError("dense v1 supports BF16 and INT32/INT64/FP32 helpers")
    if "dtype_bytes" in shape and shape["dtype_bytes"] != widths[spec.dtype]:
        raise ValueError("analytical operator shape dtype_bytes disagrees with dtype")
    if any(key.startswith("compute_") or key in ("read_bytes", "write_bytes") for key in shape):
        raise ValueError("analytical operator shape must retain geometry, not work counts")
    operations, operands = {}, []

    def operand(name, dtype, read=0, write=0):
        operands.append(OperandPayload(name, dtype, read, write))

    expected_kind = "VECTOR"
    if source_kind in ("linear", "lm_head") and variant in ("gemm", "gemv"):
        expected_kind = "GEMM"
        if (attributes.get("has_bias") is not False or attributes.get("weight_dtype") != "bf16"
                or attributes.get("weight_group_size") != 0 or attributes.get("output_dtype") not in (None, "bf16")
                or "weight_quantization" in attributes):
            raise NotImplementedError("dense v1 requires unquantized unbiased BF16 matmul")
        b, m, n, inner = _positive(shape, "b", "m", "n", "k")
        work = dense_matmul_work(b, m, n, inner)
        operations["tensor_flop"] = work.flops
        operand("activation", "bf16", 2*work.activation_elements)
        operand("weight", "bf16", 2*work.weight_elements)
        operand("output", "bf16", write=2*work.output_elements)
    elif source_kind == "norm" and variant in ("rmsnorm", "add_rmsnorm"):
        rows, hidden = _positive(shape, "rows", "hidden")
        elements = rows*hidden
        operations.update(vector_operation=3*elements+rows, reduction_step=elements-rows, special_function=rows)
        operand("input", "bf16", 2*elements)
        operand("gamma", "bf16", 2*hidden)
        operand("output", "bf16", write=2*elements)
        if variant == "add_rmsnorm":
            operand("residual", "bf16", 2*elements, 2*elements)
            operations["vector_operation"] += elements
    elif source_kind == "activation" and variant == "silu":
        elements, = _positive(shape, "elements")
        if attributes.get("swiglu_limit") is not None:
            raise NotImplementedError("dense v1 excludes clamped activation")
        operations.update(vector_operation=4*elements, special_function=2*elements)
        operand("gate_up", "bf16", 4*elements)
        operand("output", "bf16", write=2*elements)
    elif source_kind == "rotary" and variant in ("rope", "rotary"):
        elements, tokens, dim = _positive(shape, "elements", "seq_len", "head_dim")
        operations["vector_operation"] = 3*elements
        operand("query_key", "bf16", 2*elements, 2*elements)
        operand("cos_sin", "bf16", 2*tokens*dim)
        operand("positions", "int64", 8*tokens)
    elif source_kind == "kv_update" and variant == "paged_kv_cache":
        expected_kind = "KV_CACHE"
        elements, tokens = _positive(shape, "elements", "seq_len")
        if attributes.get("cache_storage_matches_input") is not True or attributes.get("slot_mapping_all_valid") is not True:
            raise NotImplementedError("dense v1 requires valid same-dtype KV stores")
        operand("key_value", "bf16", 4*elements)
        operand("slot_mapping", "int64", 8*tokens)
        operand("cache", "bf16", write=4*elements)
    elif source_kind == "flash_attn" and variant in ("prefill", "decode"):
        expected_kind = "FLASH_ATTN"
        batch, heads, kv_heads, dim = _positive(shape, "batch", "num_query_heads", "num_kv_heads", "head_dim")
        _positive(shape, "q_len", "kv_len")
        if attributes.get("causal") is not True or attributes.get("kv_layout") != "paged_varlen" or attributes.get("graph_runtime_mode") != "NONE":
            raise NotImplementedError("dense v1 requires eager causal paged GQA")
        q_lens, kv_lens = attributes.get("q_lens"), attributes.get("kv_lens")
        if (not isinstance(q_lens, (tuple, list)) or not isinstance(kv_lens, (tuple, list))
                or len(q_lens) != batch or len(kv_lens) != batch
                or any(type(q) is not int or type(kv) is not int or not 0 < q <= kv
                       for q, kv in zip(q_lens, kv_lens))):
            raise ValueError("invalid per-request causal attention lengths")
        pairs = sum(q*(kv-q)+q*(q+1)//2 for q, kv in zip(q_lens, kv_lens))
        query_tokens, kv_tokens = sum(q_lens), sum(kv_lens)
        operations.update(tensor_flop=4*pairs*heads*dim,
            vector_operation=3*pairs*heads+query_tokens*heads*dim,
            reduction_step=2*pairs*heads, special_function=pairs*heads)
        operand("query", "bf16", 2*dim*query_tokens*heads)
        operand("key", "bf16", 2*dim*kv_tokens*kv_heads)
        operand("value", "bf16", 2*dim*kv_tokens*kv_heads)
        operand("output", "bf16", write=2*dim*query_tokens*heads)
    elif source_kind == "gather" and variant == "embedding":
        elements, = _positive(shape, "elements")
        index_bytes, index_count = attributes.get("index_bytes"), attributes.get("index_count")
        if index_bytes not in (4, 8) or type(index_count) is not int or index_count < 0:
            raise ValueError("gather requires typed indices and a nonnegative count")
        operand("selected_embedding", spec.dtype, widths[spec.dtype]*elements)
        operand("indices", "int64" if index_bytes == 8 else "int32", index_bytes*index_count)
        operand("output", spec.dtype, write=widths[spec.dtype]*elements)
    elif source_kind == "elementwise" and variant in ("elementwise", "add", "masked-fill-zero"):
        elements, = _positive(shape, "elements")
        operation = attributes.get("operation")
        if operation not in ("copy", "add", "cast_int32_int64", "fill", "masked_fill_zero"):
            raise NotImplementedError(f"dense v1 has no work model for elementwise {operation!r}")
        reads, writes = attributes.get("reads"), attributes.get("writes")
        if any(type(value) is not int or value < 0 for value in (reads, writes)):
            raise ValueError("elementwise reads/writes must be nonnegative integers")
        if operation == "cast_int32_int64" and spec.dtype != "int32":
            raise ValueError("INT32 to INT64 cast must retain INT32 input dtype")
        operand("input", spec.dtype, elements*widths[spec.dtype]*reads)
        operand("output", "int64" if operation == "cast_int32_int64" else spec.dtype,
                write=elements*(8 if operation == "cast_int32_int64" else widths[spec.dtype])*writes)
        if operation not in ("copy", "cast_int32_int64", "fill"):
            operations["vector_operation"] = elements
    elif source_kind == "vector" and variant == "vllm_masked_embedding":
        rows, hidden = _positive(shape, "rows", "hidden")
        if attributes.get("stage") == "mask_ids" and attributes.get("mask_program") == "vllm_0_11" and spec.dtype == "int32":
            operations["integer_operation"] = 13*rows
            operand("input_ids", "int32", 4*rows)
            operand("masked_ids", "int64", write=8*rows)
            operand("input_mask", "bool", write=rows)
        elif attributes.get("stage") == "mask_output" and spec.dtype == "bf16":
            operations["integer_operation"] = rows*hidden
            operand("partial_embedding", "bf16", 2*rows*hidden, 2*rows*hidden)
            operand("input_mask", "bool", rows)
        else:
            raise NotImplementedError("dense v1 embedding mask stage/dtype unsupported")
    elif source_kind == "vector" and variant == "vllm_logits_row_select":
        elements, rows = _positive(shape, "elements", "rows")
        operand("selected_hidden", "bf16", 2*elements)
        operand("indices", "int64", 8*rows)
        operand("output", "bf16", write=2*elements)
    elif source_kind == "vector" and variant == "vllm_logits_gather_reorder":
        elements, = _positive(shape, "elements")
        operand("gathered_logits", "bf16", 2*elements)
        operand("output", "bf16", write=2*elements)
    elif source_kind == "vector" and variant == "vllm_logits_fp32_cast":
        elements, = _positive(shape, "elements")
        operand("input", "bf16", 2*elements)
        operand("output", "fp32", write=4*elements)
    elif source_kind == "vector" and variant == "vllm_plain_greedy_sample":
        rows, elements, vocab = _positive(shape, "rows", "elements", "vocab")
        if attributes.get("stage") == "argmax" and spec.dtype == "fp32":
            operations["reduction_step"] = rows*(vocab-1)
            operand("logits", "fp32", 4*elements)
            operand("greedy_ids", "int64", write=8*rows)
        elif attributes.get("stage") == "output_int32" and spec.dtype == "int64":
            operand("greedy_ids", "int64", 8*rows)
            operand("output", "int32", write=4*rows)
        else:
            raise NotImplementedError("dense v1 supports plain greedy argmax/output with exact dtypes")
    else:
        raise NotImplementedError(f"dense v1 has no work model for {source_kind}/{variant}")
    if spec.kind.value != expected_kind:
        raise ValueError("analytical operator kind disagrees with its source semantics")
    return LogicalWork(DENSE_BF16_V1, tuple(OperationCount(name, count) for name, count in operations.items()), tuple(operands))
