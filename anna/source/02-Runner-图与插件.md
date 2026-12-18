# Runner、attention 元数据、图与插件

## 1. 一步里 runner 要的张量

V1 持久化批在 `GPUModelRunner._prepare_inputs`（`vllm/v1/worker/gpu_model_runner.py` 1951 行起）。`InputBatch` 跨步保留 token、块表和请求下标，本步只按 `SchedulerOutput` 的增量改变化的行。`_prepare_inputs` 里先 `commit_block_table`，让块表拷贝和后面的 CPU 下标计算重叠（约 1969–1971 行）。

用第 1 篇的第 1 步当数字：D1、D2 各 1 个 query，P 本步 2 个 query，调度器给出的已算前缀分别是 D1/D2 的历史长度（记成 `Cd1`、`Cd2`）和 P 的 0。无投机、无图 padding 时：

| 量 | 值 | 含义 |
|---|---|---|
| `num_scheduled_tokens` | `[1,1,2]` | 每个请求本步 query 数 |
| `query_start_loc` | `[0,1,2,4]` | 前缀和，长度 `num_reqs+1`。代码在 2060–2064 行把更后面的槽填成最后一个前缀和，避免变长 kernel 读到下降序列 |
| `positions` | D1:`[Cd1]`，D2:`[Cd2]`，P:`[0,1]` | `num_computed + query 内偏移`（1984–1987、2175–2178 行） |
| `seq_lens` | `[Cd1+1, Cd2+1, 2]` | 本步写完后每个请求可见的 KV 长度（2179–2181 行） |
| `input_ids` | 4 个有效 token | 从持久化 `token_ids_cpu` 按 `(req, position)` 查出（1998–2010 行） |

`block_table` 是每个请求的物理块 id 行。`BlockTable.compute_slot_mapping`（`vllm/v1/worker/block_table.py` 201–229 行）用 `query_start_loc`、`positions` 和块表计算写入位置。以无上下文并行、块大小 16 为例，`slot = block_table[req, pos // 16] * 16 + pos % 16`。P 的 position 0、1 都落在逻辑块 0；若它映射到物理块 7，则写入 slot 112、113，而非 0、1。D1 的 position `Cd1` 要查 D1 自己的那一行。

同一混合批里，两个 query 看到的历史长度不同，靠的是 **per-request** 的 `seq_lens` 和块表，不是两套 prefill/decode kernel 参数。P 的 query 只看自己 2 个 token 的 KV；D1 的 1 个 query 看 `Cd1+1`。`query_start_loc` 把它们拼成一次 varlen。

Attention 侧把「每步建一次元数据」和「每层算」拆开。`AttentionMetadataBuilder.build`（`vllm/v1/attention/backend.py` 694 行）吃 `CommonAttentionMetadata`。V1 runner 在约 2426 行组装一份 `cm_base`：`query_start_loc`、`seq_lens`、`block_table_tensor`、`slot_mapping`、`num_reqs`、`num_actual_tokens`、`max_query_len`。同一组 layer 共享这份元数据；不同 KV 分组可以换自己的块表和 slot。滑窗层若有独立 group，块表不同，但 query 切分仍来自同一次调度。

**已证实**：元数据在 forward 前建好，层内不再为每个请求重跑 Python 调度。**静态推断**：FULL 图回放时，层内 builder 的 Python 不会每层重入，图里吃的是捕获时写入的元数据缓冲；可更新图会在回放前把 attn 参数写进已捕获的图（见第 4 节）。

## 2. 图捕获、回放、有效 token 与 padding

`CUDAGraphMode`（`vllm/config/compilation.py` 53–63 行）：

| 模式 | 值 | 运行时怎么拆 |
|---|---|---|
| `NONE` | 0 | eager |
| `PIECEWISE` | 1 | 分段图 |
| `FULL` | 2 | 整段图 |
| `FULL_DECODE_ONLY` | `(FULL, NONE)` | decode 用 FULL，混合批用 NONE |
| `FULL_AND_PIECEWISE` | `(FULL, PIECEWISE)` | decode 用 FULL，混合批用 PIECEWISE |

`decode_mode()` / `mixed_mode()`（65–69 行）按这个二元组拆。编译配置注释把 `FULL_AND_PIECEWISE` 写成 V1 常见默认（约 614 行附近）。昇腾教程里的 Qwen 启动示例写的是 `FULL_DECODE_ONLY`，那是文档命令，不是 `CompilationConfig` 在本树里的唯一默认。

`_determine_batch_execution_and_padding`（`gpu_model_runner.py` 3917 行起）先按 uniform decode 判定，再 `cudagraph_dispatcher.dispatch` 把 token 数抬到捕获档。返回的 `batch_descriptor.num_tokens` 是 **padding 后** 的档。`CUDAGraphStat` 同时留下 `num_unpadded_tokens` 和 `num_padded_tokens`（4014–4020 行）。DP>1 时 `coordinate_batch_across_dp` 的结果写回本 rank 的 `num_tokens_padded`（4002–4004 行），各 rank 必须落在同一档，否则后面的 assert 失败。

piecewise 把 attention 留在图外：注意力的形状随 `seq_lens` 变，捕获整图要求 backend 能在固定地址上接受每步更新的元数据。FULL 因此要求 backend 提供可更新图或等价的静态缓冲。`ACLGraphWrapper` 在 FULL 且 `use_updatable_graph` 时走 `_updatable_graph_replay`，否则 `entry.aclgraph.replay()`（`vllm_ascend/compilation/acl_graph.py` 297–301 行）。

捕获与回放（同文件 `__call__`，156–301 行）：

- runtime mode 与 wrapper 不符，或 `NONE`：直接跑 `self.runnable`，不捕获。
- `entry.aclgraph is None`：`torch.npu.graph` 里执行一次 `runnable`，记下输出。
- 已有图：校验输入 tensor 地址（debug 模式），然后 `replay()`。回放不调用 `runnable`。

因此 **ACL Graph replay 不会重跑捕获进图的 Python**。图外的 host 路径则要按 runner 与回放方式分别核对，尤其不能假定 V2 每次回放都调用一次选择器。用 Python hook 统计「每层 dispatch 调用次数」会在回放步少计；捕获、profile dummy、warmup 又可能多计。检查 `in_profile_run` / `override_mrv2_in_profile_run`，另行标记捕获和预热（`ascend_forward_context.py` 81–98 行；V2 `profile_run` 在 `worker/v2/model_runner.py` 765–793 行还可能按 MC2 容量再 dummy 一次）。

### 把第 1 步补上图 padding

假设使用允许混合批的 FULL 图、捕获档含 8、本步有效 token `T=4`，且 dispatcher 选中 8。这里只演示字段差异；`FULL_DECODE_ONLY` 不会为这个混合批选 FULL。则：

- 调度器仍是 D1:1、D2:1、P:2。`num_tokens_unpadded=4`，`num_tokens_padded=8`。
- 有效 `query_start_loc=[0,1,2,4]`。
- 昇腾 V1 在 FULL（或 SP）时调用 `_pad_query_start_loc_for_fia`（`worker/v1/model_runner.py` 1085–1132、2580–2595 行）。均匀 decode 且 token 数等于 `num_reqs_padded * uniform_decode_query_len` 时，按固定 query 长度把空请求的前缀和补齐。混合批走另一支：若最后一个前缀和小于 `num_tokens_padded`，再插入一个 dummy 请求，把 `query_start_loc` 拉到 8。
- attention 构建仍把 `num_tokens=4` 和 `num_tokens_padded=8` 分开传入（2597–2599 行）。
- `set_ascend_forward_context` 的调用（2656–2663 行）是 `num_tokens=8`（padded），`num_actual_tokens=4`（`scheduler_output.total_num_scheduled_tokens`）。

V1 context（`ascend_forward_context.py` 161–172、237–247 行）用 padded 的 `num_tokens`（DP 时改为 `num_tokens_across_dp` 的 max）去 `select_moe_comm_method`，mask 只把前 `num_actual_tokens` 置 True，其余 False。选择器看到的是 **8**，mask 里有效的是 **4**。若容量 C 满足 `4≤C<8`，这一步会按超容量选路，即便调度器只有 4 个真实 token。

V2 不走这个 context manager。`NPUPlatform.set_additional_forward_context`（`platform.py` 569–703 行）在 `vllm/forward_context.py` 的 `set_forward_context` 里被调用（约 336 行）。选择器输入是 `max_tokens_across_dp`：DP>1 且已有 `dp_metadata` 时取 CPU 侧最大值，否则就是传入的 `num_tokens`（659–671 行）。紧接着 `num_actual_tokens = num_tokens`（676–684 行），mask 的 True 区间等于这个 `num_tokens`，没有 V1 那个独立的 scheduler 总数参数。

### 追到 V2 实参：捕获和回放不是一次调用

以普通文本主模型、DP1、PCP1、无投机、无双批重叠为例。`vllm_ascend/worker/v2/model_runner.py` 634–683 行调用父类 `execute_model`，824–832、1031–1032 行保留 `num_tokens` 和 `num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)`。后续分三种情况：

1. **eager / PIECEWISE**：`vllm/v1/worker/gpu/model_runner.py` 1969–1990 行将 `input_batch.num_tokens_after_padding` 传给 `set_forward_context`，并单传 `is_padding`。若此处有效数为 4、补齐后为 8，且已预留足够长度的 mask，则 `platform.py` 676–684 行会把前 8 项置真。这并不代表有 8 个有效请求 token；也不能只据此断言最终算子算错，仍要查下游如何处理 padding。
2. **FULL 捕获**：`vllm_ascend/worker/v2/aclgraph_utils.py` 259–286 行走上游捕获；`vllm/v1/worker/gpu/cudagraph_utils.py` 649、699–731 行用 `desc.num_tokens` 建立上下文。捕获时的通信算子随该档记录下来。
3. **FULL 回放**：上游 `gpu/model_runner.py` 1960–1968 行直接 `run_fullgraph(batch_desc)`。昇腾 `worker/v2/aclgraph_utils.py` 177–257 行中，普通 `_graph_relay` 先调父类回放，再用档位大小建上下文更新参数；`_updatable_graph_replay` 直接解析和更新任务，该分支自身没有 `set_forward_context`。如有 `prepare_engram` 还会额外建一次上下文。因此，**一次选择器日志不等于一次设备执行**，也不能靠回放时改 Python 枚举来换掉已捕获的算子。

诊断时把调度器有效数、runner 补齐数、图档、捕获/回放标志分别记在同一 `step_id` 下。选择器未调用就标为缺失，用捕获记录和短设备 trace 核对实际路径；mask 只在独立诊断窗口抽查，不在每一步做设备到主机的同步读取。

DP=1 时 `gpu_model_runner._determine_batch_execution_and_padding` 让 `num_tokens_across_dp` 保持 None（3988 行）。V1 选择器于是退回 `num_tokens` 参数，也就是上面的 padded 档。

## 3. 插件怎样接管

发现顺序（`vllm/platforms/__init__.py` 240–293 行）：

1. `VLLM_TARGET_DEVICE=cpu` 时直接 CPU，不再探插件。
2. 否则 `load_plugins_by_group("vllm.platform_plugins")`（组名在 `vllm/plugins/__init__.py` 23 行）。
3. 内置 cuda/rocm/tpu/xpu/cpu 与外部插件都试一遍。外部插件恰好一个时用它，压过内置 CUDA。

vllm-ascend 的声明在 `setup.py` 约 507 行：`ascend = vllm_ascend:register`。`register()`（`vllm_ascend/__init__.py` 74–77 行）只返回 `"vllm_ascend.platform.NPUPlatform"`。进程级补丁不在 `register()` 里，而在：

- `NPUPlatform.pre_register_and_update` 调用 `adapt_patch(is_global_patch=True)`（`platform.py` 316–320 行），加载 `patch/platform/`。
- worker 构造时 `adapt_patch()` 加载 `patch/worker/`（`patch/__init__.py` 17–24 行的说明）。
- 其中 `patch/platform/patch_use_v2_model_runner.py` 把 `VllmConfig.use_v2_model_runner` 换成昇腾版本；`patch_fused_moe.py` 在模型 import 前把 MoE factory 换成昇腾 `AscendMoERunner`。

`NPUPlatform` 相对 `Platform` 决定的硬件接口（各写它卡住的决定）：

| 接口 | 实现指向 | 决定什么 |
|---|---|---|
| `device_type` / `device_name` | `"npu"`（`platform.py` 95–96 行） | 设备枚举与分配器 |
| `get_attn_backend_cls` | 251 行起，按 MLA / sparse / FA3 等选类名 | 每层 attention 实现 |
| `get_static_graph_wrapper_cls` | `ACLGraphWrapper`（222–226 行） | piecewise/full 的图对象 |
| `get_compile_backend` | `AscendCompiler`（200–206 行） | `torch.compile` 后端 |
| `get_pass_manager_cls` | `GraphFusionPassManager`（193–198 行） | FX 融合 pass |
| `get_device_communicator_cls` | `NPUCommunicator`（218–219 行） | all-reduce 等集合通信 |
| `get_device_total_memory` / `get_current_memory_usage` | `torch.npu`（213–248 行） | profile 用的显存 |
| worker 类 | `check_and_update_config` 里写成 `hardware_profile.default_worker_cls`，通常是 `vllm_ascend.worker.worker.NPUWorker`（hardware profile 283 行，platform 约 1422–1430 行） | 谁分配 KV、谁调 runner |
| `set_additional_forward_context` | 569 行 | V2 每步写入 MoE 方法、mc2 mask、padded token |
| `get_punica_wrapper` | `PunicaWrapperNPU` | LoRA 核 |

SoC 不在业务 if 里分支。`device_config.get_device_config` 读安装包 `_build_info` 的设备类型（`device/device_config.py` 29–48 行）。`hardware.py` 把 SOC 字符串/运行时整数映射到 A2/A3/310P/A5：运行时 250–256 为 A3，260 为 A5（65–75 行）。`check_ascend_device_type` 在 worker 起来后核对包与 `torch_npu.npu.get_soc_version()`。对不上会抛错。本机没有跑这个检查，当前进程的 SoC 未知。

`HardwareProfile` 把策略和能力分开（`device/hardware_profile.py`）。和 MoE 直接相关的是 `moe_comm_policy`：A2 `CAPACITY_AND_EXPERT_DENSITY`，A3 `FUSED_OR_CAPACITY`，A5 `CAPACITY_AND_WORLD_SIZE`，310P `ALLGATHER`（286–347 行）。A3/A5 都带 `CANN_MEGAMOE`；A5 另有 `CANN_MEGAMOE_MXFP`、`MOE_DISPATCH_EXTRA_ARGS`、`MOE_DISPATCH_SHARED_EXPERT_ARGS`。A3 也有 `MOE_DISPATCH_EXTRA_ARGS` 和 `MC2_FULLMESH_V2_COMM`。

## 4. CUDA 路径与昇腾路径

两边共享：`Scheduler`、`KVCacheManager`、`SchedulerOutput`、`CUDAGraphMode` 这套枚举、`FusedMoE`/`MoERunner` 的上游工厂接口、ZMQ 的 EngineCore。

CUDA 路径在 worker 里用 `GPUModelRunner` / `GPUWorker`，图是 CUDA graph，attention 由 `current_platform.get_attn_backend_cls` 选 FlashAttention 或 FlashInfer。集合通信是 NCCL。MoE 走上游 modular kernel 的 prepare/finalize，没有 `MoECommType.MC2`。

昇腾路径换成 NPU worker 与上面的平台钩子。V1 具体前向包在 `vllm_ascend/worker/v1/model_runner.py` 的 `set_ascend_forward_context`。V2 把同一类状态塞进 `additional_kwargs`（`_ExtraForwardContextProxy`，`ascend_forward_context.py` 443–499 行）：`_USE_V2_EXTRA_KWARGS` 为真时读写 `ctx.additional_kwargs`，否则读写 context 属性。这个布尔在进 forward 时由 `sync_v2_extra_kwargs` 根据 `use_v2_model_runner` 设一次，避免编译图里再调用会告警的判定。

Attention 元数据仍是 vLLM 的 builder 协议，算子换成 `torch_npu` 后端（平台 `get_attn_backend_cls`）。KV 写入走昇腾 cache store 能力位（`SCATTER_ND_CACHE_STORE` 等），不是 CUDA 上的 reshape-and-cache。本笔记没有打开某个具体 FIA kernel 的 launch 参数。

`torch.compile` 产出的是 Inductor/昇腾 compiler 的图；ACL/CUDA graph 是在此之外按 batch 档捕获的固定启动序列。compile 负责融合与静态形状，graph 负责去掉每步的 host launch。两者可以同时开。`enforce_eager` 把 dispatcher 的 valid mode 收成 `NONE`（`dispatch_cudagraph` 的 `force_eager`，gpu_model_runner 约 3968 行）。

采样仍在模型前向之后、`sample_tokens` 路径上。logits 的温度、top-k、top-p、惩罚项顺序属于 sampler，本篇不展开；混合批里被 `discard_request_mask` 标记的请求，采样结果在返回前清掉，调度器不会把它们 append 成输出。
