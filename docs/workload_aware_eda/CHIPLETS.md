# 步骤 1 补充：自定义计算芯粒 + D2D + 容量预算

本次增加 `dense_bf16_roofline_v1` 分析模型，允许用自己的 `chiplet_*` 身份描述计算芯粒。一个 YAML 描述**单颗 die / 单个 TP rank**；integration JSON 描述两颗 die 之间的互连。两颗同构 die 使用相同 YAML，并不是把整颗 A800 的资源自动切成两份。

该模型独立于 A800 的算子服务率、pipeline、curve、launch LUT 和缓存模型。保留现有 GPU 路径、vLLM Scheduler 和原生 KV allocator；新增数学工作量模型及接口边界。示例参数全部是机制验证假设，尚无硬件精度验证。

本轮数据契约与分层重构见 [REFACTOR.md](REFACTOR.md)。`chiplet.py` 不再承载算子转换和预测；v1 数值、硬件配置和支持范围保持原约定。

## 1. 输入分成三部分

| 输入 | 描述 | 示例 |
| --- | --- | --- |
| Hardware YAML | 每 die 的算力、DRAM 带宽、DRAM 容量、模型身份与参数来源 | [chiplet_reference.yaml](../../configs/hardware/chiplet_reference.yaml) |
| Integration JSON | die/rank 对应、每方向有效 payload 带宽、单向链路延迟、collective 启动延迟 | [two_die_baseline.json](../../configs/integration/two_die_baseline.json) |
| Runtime memory policy JSON | 利用比例与非 KV 内存预留，绑定模型、硬件和部署 | [chiplet_reference.json](../../configs/runtime_memory/chiplet/chiplet_reference.json) |

修改硬件资源时不需要编辑算子预测器。`hardware_id` 表示设计实例，支持小写字母开头、数字及下划线分段；行为由显式模型与软件执行契约选择，名称前缀不授予能力。原有 `chiplet_model` 字段继续兼容，新配置可使用 `analytical_model` 与 `execution_profile`，见 [契约说明](REFACTOR.md)。自定义设计不能借用已校准 GPU 的 native execution 声明。

## 2. Hardware YAML 需要什么

所有 `capacity_per_second` 都是**每颗 die 的聚合能力**，SI 单位；`count: 1` 表示一个聚合服务，并不是一颗计算核。各角色不能因相加而理解为独立的总峰值，当前逐角色计算服务下界，并取最大值。

| 角色 / 字段 | 单位与本版本口径 | 设计参数如何得到 |
| --- | --- | --- |
| `compute_tensor` | 稠密 BF16 FLOP/s；一次 FMA = 2 FLOP | MAC 数 × 每周期 MAC 数 × 频率 × 2；可显式折算有效利用率 |
| `compute_vector` | 数学标量运算/s | 向量宽度 × 处理单元数 × 每周期运算 × 频率；须匹配本模型操作计数 |
| `compute_reduction` | 数学归约操作/s | 归约通路设计或明确的分析假设；不是未经校准的 GPU 指令吞吐 |
| `compute_sfu` | exp / reciprocal / rsqrt 等数学特殊操作/s | 功能单元数量、吞吐与频率；本版合并角色是简化假设 |
| `compute_alu` | 整数、比较、选择等数学操作/s | 整数/控制数据通路估算；需与模型计数约定对应 |
| `compute_fma` | 数学浮点运算/s | 保留通用资源接口；当前 BF16 dense 程序主要使用 tensor/vector，未使用角色的峰值不会影响结果 |
| `dram.capacity_per_second` | 共享读写总带宽 B/s | 通道数 × 每通道数据率 / 8，另行声明有效率假设；不可按双向再乘 2 |
| `dram.size_bytes` | 每 die 的可见容量 B | 所附本地内存容量；此值进入权重/预留/KV 预算 |
| `features.parameter_source` | 参数来源说明 | 写清 architecture estimate、公开数据、EDA 输出或实测，以及理想/有效口径 |
| `features.async_output_release: self` | 当前步完成时释放输出 | 本版仅支持同步执行，排除异步流水 |

`clock_domains`、`memory_subsystem`、`scheduling` 均为空，`resource_groups` 为空列表，`interconnect` 为空。频率对能力的作用由用户折算到聚合速率；没有声称建模了时钟级流水线、SM 数、L2 命中率或计算尾波。缓存层、访存队列、频率/电压因果模型后续单独扩展。

## 3. 从 workload 得到工作量

原有虚拟模型继续生成 rank-local 算子、实际请求的 query/KV 长度、TP collective 与依赖。[serving lowering](../../src/serving/kernel_lowering/analytical_lowering.py) 保留这些逻辑形状，独立的 [v1 数学模型](../../src/kernel/analytical/dense_bf16_v1.py) 将它们映射为可导出的工作量：

- GEMM：`2 × B × M × N × K` 稠密运算，输入/权重读取及输出写回。
- GQA：按每请求 `q × (kv-q) + q(q+1)/2` 计数因果 attention pairs，分别记录 QK/PV 与 softmax 工作；不同请求不会拼接成一个 attention 序列。
- RMSNorm、残差加法、SiLU、RoPE、KV store：独立的数学操作和逻辑读写字节。
- Embedding mask/gather、logits 重排与 cast、greedy argmax、INT64→INT32 输出：继续消费虚拟模型实际的辅助操作，避免只计算主矩阵乘法。

每个算子的时间是：

```text
operator_time = max(各角色操作量 / 该角色速率,
                    (logical_read_bytes + logical_write_bytes) / dram_bandwidth)
```

这些是数学表达式计数，**不是编译指令计数**。本版本假设每个算子的逻辑操作数各从 DRAM 读取/写入一次，算子内部不同资源理想重叠；不模拟缓存命中、tile 重载、实际 DRAM transaction、occupancy、队列、kernel launch 或 compute wave。因此流量账本可以作为后续模型接入接口，但不能直接称为真实的 EDA 动态翻转活动。

各算子仍按原依赖和 rank 计算资源进入时间线；D2D collective 使用独立端点/fabric 资源，完成时间反馈给真实 CPU vLLM Scheduler。D2D 仍仅含网络传输服务，未加入端点 reduction 和内存搬运电路开销。

## 4. 容量不再用固定的 8 blocks

自定义 chiplet CLI 必须使用 `--runtime-memory-policy`，排除 `--debug-num-kv-blocks`。

```text
每 rank 可用 KV 字节 = floor(本地 DRAM 容量 × 利用比例)
                        - 按 TP 实际放置的驻留权重
                        - 显式 non-KV reserves

可用字节 → 原生 vLLM 0.11 KV allocator → KV blocks → 原生 Scheduler
```

权重统计复用现有 `model_rank_residencies`，包含模型实际的 TP 切分、复制与 tied weights。不能简单把模型总参数除以 TP。预留包含 activation、cuda_graph、communication、allocator、fragmentation、framework 六类；未知开销应保留明确假设和敏感性，不能只因为字段齐全就称其为实测。

样例的利用比例为 90%，每 rank 非 KV 预留 352 MiB，证据状态保持 `unverified_analytical_assumption`。Qwen3-4B 的每 rank 权重为 4,022,664,192 B，16-token KV block 为 1,179,648 B。8 GB/5 GB 容量变化会改变原生 allocator 的 blocks；容量是否进一步影响 batch、等待与 TPOT，取决于 workload 是否让 KV 预算成为约束。

不够容纳模型或声明最大上下文时，预算/原生 allocator 会拒绝配置，不自动 offload，也不偷偷增加 blocks。此处的 native allocator 成功不等于所假定的 activation/运行库预留已在真实设备上验证。

## 5. 六组对照与运行

清单：[eda_chiplet_tp2_sweep.json](../../configs/evaluation/experiments/eda_chiplet_tp2_sweep.json)。模型为 Qwen3-4B，两条同时到达的请求，各 512 输入 / 4 输出 token；TP2，最大长度 1024，eager、device-only、Roofline。

| Case | 相对 reference 的变化 | 验收 |
| --- | --- | --- |
| `reference` | 每 die 120 TFLOP/s，1.2 TB/s，8 GB；D2D 200 GB/s、20 ns | 完整调度、算子、通信与容量 receipt |
| `lower_compute` | 各计算角色速率减半 | 该 workload 的 prefill TTFT 增大；不强求 memory-bound decode 同比例变慢 |
| `lower_memory_bandwidth` | DRAM 带宽减半 | decode TPOT 增大 |
| `smaller_memory` | 每 die 容量变为 5 GB | KV blocks 减少；此请求集容量不构成约束，时间应保持一致 |
| `lower_d2d_bandwidth` | 每方向 20 GB/s | collective 服务和调度完成时间增大 |
| `higher_d2d_latency` | 单向 200 ns | collective 服务和调度完成时间增大 |

```bash
.venv/bin/python scripts/evaluation/serving/run_chiplet_evaluation.py \
  --cpu-run --run-dir experiment_logs/serving/eda_chiplet_tp2_sweep
```

支持 `--dry-run`、`--resume`、`--summarize-only`。输出 `chiplet_summary.json/csv/md`，每个 case 保存原命令、配置来源/哈希、环境、log、完整 execution artifact、native KV allocation 与交互报告。

汇总器检查原生 CPU TP2 调度、完成请求、逐调用公式、依赖和资源保留、时间线与 Scheduler 一致性、跨 case 数学工作量/通信量守恒，以及原生 KV 字节预算。性能标签为 `projected_analytical_chiplet_scenario`，不同于既有 A800 路径的 `unsupported_a800_analytical_launch`。

机制回归：

```bash
.venv/bin/python -m unittest discover -s evaluation/serving/integration -v
```

## 6. 做完后能探索什么

可以联合扫描两颗同构 die 的算力/存储带宽配比、每 die 容量和 D2D 带宽/延迟，换 workload 输入/输出长度观察计算、内存、通信敏感性。也可以把公开或自己的 EDA 模型输出先折算成这些有效能力，作为显式场景输入；每个结论都要保留其假设与校准状态。

本次没有加入：自动面积/良率/成本/功耗计算、同一封装内不同计算 die、共享 HBM、4/8 die 拓扑与拥塞、动态 ProtoBridge 协议、3D 缓存/温度/热降频。下一步应先把四芯粒的物理端口、链路、路由和 collective 阶段资源打通，再接入几何/岸线约束，使设计变量逐渐从能力参数转向物理结构。
