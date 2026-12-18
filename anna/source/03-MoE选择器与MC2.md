# MoE：从层到选择器、MC2 与计数

范围：普通 MoE、无 LoRA、无 EPLB 冗余专家。Qwen3 的专家个数和 top-k **不在本树写死**。`qwen3_moe.py` 148–169 行从 `hf_text_config.num_experts` / `num_experts_per_tok` 读取，本地专家数是 `n_physical_experts // ep_size`。下面的 TP4 例子把 top-k 设成 8，是题目给定的配置，不是从权重 `config.json` 读到的。教程 `docs/source/tutorials/models/Qwen3-30B-A3B.md` 的单机命令是 `--tensor-parallel-size 4 --enable-expert-parallel`（约 237–244 行），并写明该部署要开 EP。教程没有在源码意义上证明 128 专家。

## 1. 调用链

```text
模型层 Qwen3Moe
  qwen3_moe.py：gate + experts，ep_size = get_ep_group().size()
    │
    ▼
patch/platform/patch_fused_moe.py
  把 vLLM MoE factory 换成昇腾 AscendMoERunner
    │
    ▼
vllm_ascend/ops/fused_moe/fused_moe.py  AscendMoERunner.forward（153 行）
  路由输入变换 → _forward_entry → 共享专家与 routed 输出相加
    │
    ▼
进层之前，本步已经选好通信实现：
  V1: set_ascend_forward_context → select_moe_comm_method
  V2: NPUPlatform.set_additional_forward_context → select_moe_comm_method
  得到 MoECommType，再 get_moe_comm_method 拿到
  AllGatherCommImpl / MC2CommImpl / AlltoAllCommImpl / FusedMC2CommImpl
    │
    ▼
MoECommMethod.fused_experts（moe_comm_method.py 136–181 行）
  token_dispatcher.token_dispatch
  → apply_moe_mlp（GMM1 + 激活 + GMM2）
  → token_dispatcher.token_combine
```

`FusedMC2CommImpl.fused_experts` **覆盖**这条三段式（563–615 行）。`enable_fused_mc2==1` 且 `use_mega_moe` 时调用 `self.mega_moe(...)`；否则调用 `torch.ops._C_ascend.dispatch_ffn_combine(...)`，dispatch、FFN、combine 在一个算子里。此时 Python 里看不到单独的 `npu_moe_distribute_dispatch_v2` 与 `npu_grouped_matmul`。把融合算子的耗时拆成三段相加，会得到不存在的数。

非融合 MC2 才是：

| 阶段 | 调用 | 位置 |
|---|---|---|
| prepare | `PrepareAndFinalizeWithMC2.prepare`：按 `padded_num_tokens` 补齐，并切开 `mc2_mask` | `prepare_finalize.py` 231 行起，273–311 行 |
| dispatch | `torch_npu.npu_moe_distribute_dispatch_v2(**kwargs)` | `token_dispatcher.py` 227–232 行 |
| GMM1 | `torch_npu.npu_grouped_matmul(..., group_list_type, group_list=expert_token_nums)` | `routed_experts.py` 231–239 行 |
| 激活 | 默认 `torch_npu.npu_swiglu` | `moe_mlp.py` 117 行 |
| GMM2 | 第二次 `npu_grouped_matmul` | `routed_experts.py` `apply_gmm2` |
| combine | `torch_npu.npu_moe_distribute_combine_v2`，`ep_send_counts=ep_recv_counts` | `token_dispatcher.py` 303–331 行 |

AllGather 实现的类注释（211–227 行）写明预处理是 `npu_moe_init_routing_v2`（代码里经 `DeviceOperator.npu_moe_init_routing`，`token_dispatcher.py` 402 行），后处理用 `npu_moe_token_unpermute`，因为 `npu_moe_finalize_routing` 有精度问题。AllToAll 使用 permute / unpermute 路径（类 `TokenDispatcherWithAll2AllV`，442 行起）。

EP 进程组在 vLLM `initialize_model_parallel`（`parallel_state.py` 2208–2220 行）：MoE 模型的 EP 组大小是 `dp * pcp * tp`，按 PP 切开。昇腾另建同形的 MC2 组（`vllm_ascend/distributed/parallel_state.py` 153–165 行），`TokenDispatcherWithMC2` 用的是 `get_mc2_group()`，不是 `get_ep_group()` 的名字，但 rank 网格与 EP 相同。`world_size`（`parallel.py` 899–903 行）是 `pp * tp * pcp`；`world_size_across_dp`（597–599 行）再乘 DP。TP4、DP1、PP1、PCP1 时两者都是 4，EP/MC2 world size 也是 4。

## 2. 选择器

`select_moe_comm_method`（`ascend_forward_context.py` 388–440 行）的顺序是固定的：

1. 非 MoE → `None`。
2. 未 `enable_expert_parallel`，或 `get_ep_group().world_size==1` → `ALLGATHER`。单 rank 在这一步返回，不会发跨卡 MC2。返回值是通信**实现类**的名字；AllGather 实现在 DP=1 且没有 sequence parallel 时，prepare 走 `_prepare_with_dp_group`，跨 DP 的 all-gather 只在 `dp_size>1` 时发生（`prepare_finalize.py` 436–452 行）。**未开 EP 时日志里的 ALLGATHER 不能当成已经发生了专家 all-gather。**
3. LoRA 且开了 EP → `ALLTOALL`。注释写明 MC2/FusedMC2 是融合 C++ 算子，补不上 LoRA。
4. profile 的 `moe_comm_policy is ALLGATHER`（310P）→ `ALLGATHER`。
5. 否则进硬件策略函数。

**先区分用户配置和运行时值。** 本地版本 `vllm_ascend/ascend_config.py` 42–52、660–677 行会在配置校验时改写 MegaMoe 状态。用户输入 `enable_fused_mc2=0` 或 `1` 都会令 `_MEGA_MOE_SUPPORTED=False`；输入 `2` 才检查 `cann_ops_transformer` 包是否存在，然后把配置值归一为 `1`。因此下面所有 `==1` 都指**校验后的值**。在 A5 上，用户只传 `1` 不会单凭该值进入 MegaMoe；单测 mock 出来的支持状态也不代表上机配置。实验同时保存原始参数、校验后的配置、`is_mega_moe_supported()` 和实际算子名。

策略函数：

**A3 `FUSED_OR_CAPACITY`**（333–348 行）

- `use_cann_megamoe(...)` 为真 → `FUSED_MC2`。`use_cann_megamoe`（101–111 行）要求：包支持 MegaMoe、profile 有 `CANN_MEGAMOE`、`enable_fused_mc2==1`、MoE、开 EP、`1 < ep_world_size <= 64`、无 LoRA。
- 否则 `enable_fused_mc2==1` 且 EP world ≤ 32 → `FUSED_MC2`。这里 **不再看 token 数**。
- 否则 `num_tokens is None or num_tokens <= mc2_tokens_capacity` → `MC2`。
- 否则 → `ALLTOALL`。

默认 `enable_fused_mc2=0`、`enable_prefill_mc2=false`（`ascend_config.py` 426、441、575、611 行）。默认 A3 因此是：容量内 MC2，超容量 AllToAll。这和 A5 不同。

**A5 `CAPACITY_AND_WORLD_SIZE`**（351–378 行）

- `enable_fused_mc2==1` 且 `is_mega_moe_supported()`：目标模型直接 `FUSED_MC2`。draft 且量化类型不在 `A5_SUPPORT_MEGA_MOE_QUANT_TYPES` 时不返回，落到下面的容量逻辑。单测 `test_select_moe_comm_method_a5_preserves_draft_quant_guard` 对 `QuantType.NONE` 的期望是容量内 MC2、超容量 AllToAll。
- `(num_tokens is None or num_tokens <= C) and world_size > 1` → `MC2`。
- `world_size <= num_experts_per_tok` → `ALLGATHER`。`num_experts_per_tok` 来自 `hf_text_config.num_experts_per_tok`，缺省再试 `top_k_experts`，再缺省 1（368–372 行）。
- 否则 → `ALLTOALL`。

`world_size` 用的是 `parallel_config.world_size_across_dp`，不是 `get_ep_group().world_size`。普通启动、PP=1、无 elastic EP 时二者通常相等。PP>1 时 EP 按 stage 分组，而 `world_size_across_dp` 包含 PP；external launcher 还要核对 `parallel.py` 905–907 行的处理。查日志时分别打印这两个数。

**A2 `CAPACITY_AND_EXPERT_DENSITY`**（312–330 行）：每卡专家数 ≤ 24、EP≥16、且 token≤容量 → MC2，否则 ALLGATHER。Qwen TP4 不满足 EP≥16，即便在 A2 上也不会因「容量内」走进这条 MC2。

单测把边界写死了（`tests/ut/test_ascend_forward_context.py`），容量被 mock 成 128：

- A3、fused 关：128 → MC2，129 → ALLTOALL（328–347 行）。
- A3、`enable_fused_mc2=1`、EP=8：128 和 4097 都是 FUSED_MC2；EP=128 时 128 → MC2，4097 → ALLTOALL（300–325 行）。
- A5：`(128, world=4, topk=2)→MC2`，`(129, world=2, topk=4)→ALLGATHER`，`(129, world=8, topk=4)→ALLTOALL`（450–467 行）。
- A5、fused=1 且 MegaMoe 可用：128 和 4096 都是 FUSED_MC2（469–480 行）。

这些是 CPU 单测里的断言，本环境没有重跑 pytest，也没有 NPU 日志。

### 容量 C 怎么来

`set_mc2_tokens_capacity`（258–289 行）只在第一次写入。之后再调用直接 return。

令 `max_num_tokens` 为：

- `enable_prefill_mc2`，或（MegaMoe 且不是 decode-only 节点）→ `scheduler.max_num_batched_tokens`。
- 否则有 `cudagraph_capture_sizes` → `max_cudagraph_capture_size`。
- 否则 → `max_num_reqs * uniform_decode_query_len`。

然后 `per_rank = ceil(max_num_tokens / tp)`，再被算子上限截断：fused 且 MegaMoe 时上限 16384，fused 且非 MegaMoe 时 512，普通 MC2 时 512（51–53、279–288 行）。`C = per_rank * tp`。

**静态推断，不是实测 C**：TP=4、fused 关、最大捕获档 2048 时，`per_rank=min(512,512)=512`，`C=2048`。最大捕获档 256 时，`per_rank=64`，`C=256`。没有捕获档、`max_num_reqs=16`、无投机时，`per_rank=4`，`C=16`。decode-only 图只捕获到很小的档时，C 会远小于 `max_num_batched_tokens`。prefill 步的 padded token 一超过这个 C，选择器就离开 MC2。容量外不能靠改选择器强行 MC2：dispatcher 里的 `global_bs` / mask 是按这个 C 准备的（`token_dispatcher.py` 127–144 行）。

`TokenDispatcherWithMC2` 在各 rank token 数一致（不跳过 DP all-reduce）时设 `global_bs=0` 并传入 `x_active_mask`；跳过 all-reduce、各 rank token 数可以不同时，设 `global_bs = per_rank * ep_world_size` 且不传 mask（140–144、185–186 行）。MC2 的「各 rank 对齐」在前一种模式靠 padding + mask，在后一种模式靠显式 `global_bs`。

## 3. TP4、EP、top-k=8 的一步

**假设**：A5 包、`enable_fused_mc2=0`、无 LoRA、`enable_expert_parallel=True`、TP=4、DP=1、PP=1、PCP=1、top-k=8、EP world=4、`world_size_across_dp=4`、本步选择器看到的 token 数为 `N`（记住：图模式下 N 常常是桶大小）。

| 条件 | 方法 | 依据 |
|---|---|---|
| `N<=C` | MC2 | `world_size>1` 且容量内 |
| `N=C` | MC2 | 条件是 `<=` |
| `N=C+1` | ALLGATHER | `4<=8` |
| 若改成 world=16、top-k=8、`N=C+1` | ALLTOALL | `16>8` |

每个真实 token 选 8 个专家。AllGather dispatch 用 `expert_map[topk_ids] != -1` 把非本地专家权重置零，并设 `active_expert_range`（`token_dispatcher.py` 393–410 行）。MC2 则由 dispatch 算子按路由把扩展 token 送往持有专家的 rank。8 个目标如何分布须读实际路由，不能由 top-k 推出。

**为什么此处不能直接计算 AllGather 通信字节数？** `prepare_finalize.py` 373–482 行先看 `moe_config.is_sequence_parallel`。若为真，走 EP 的 `maybe_all_gather_and_maybe_unpad`；若为假，走 DP/PCP 分支，本例 DP=PCP=1，prepare 内两个显式 `all_gather` 都不执行。还要看输入是否已复制、finalize 是否归约、量化与拓扑。`4≤8` 只解释选中了哪套实现，不能用 `N × hidden × world` 直接估算网络流量，更不能说明性能分界。

A3 上同一假设、fused 关：`N<=C` 为 MC2，`N=C+1` 为 **ALLTOALL**，不会因为 `4<=8` 改走 AllGather。把 A5 的口诀套到 A3 上会讲错。

`enable_fused_mc2=1` 且 MegaMoe 可用时，A5 在 `N=C+1` 仍是 FUSED_MC2，容量比较被跳过。这时不存在「超容量 AllGather」这条运行路径。

## 4. 计数布局

`expert_token_nums_type`（`token_dispatcher.py` 55–64 行）：

- `0`：前缀和。普通 MC2 GMM 走这条。
- `1`：逐专家计数。`use_w4a8_per_channel_gmm_swiglu` 为真时 MC2 改走这条。AllGather 的 `npu_moe_init_routing` 固定 `expert_tokens_num_type=1`，`group_list_type=1`（408–415 行）。

GMM 把这个整数原样传给 `group_list_type`。用前缀和的读法去解读计数模式，或反过来，专家负载会整段错位。

dispatch 返回 7 元组（232–242 行）：`expand_x, dynamic_scale, assist_info_for_combine, expert_token_nums, ep_recv_counts, tp_recv_counts, expand_scales`。`ep_recv_counts` 在 combine 时改名为 `ep_send_counts` 送回，Python 不改内容。

算子侧能证实的只有边界，不是一张通用表：

- tiling 要求 `epRecvCounts` 为 INT32（`ops-transformer/.../moe_distribute_dispatch_v2_tiling.cpp` 约 402–407 行）。
- `expertTokenNumsType` 只允许 0 或 1（约 678–680 行）。type 非 0 时不为前缀和分配 cumsum 临时区（3012–3014 行）。
- A2 layered kernel 把同一块 `epRecvCounts` GM 拆成 int16 内部计数和 int32 偏移（`moe_distribute_dispatch_a2_layered.h` 里多处 `SetGlobalBuffer`）。A5 full mesh 是另一份 kernel。

**需硬件验证 / 需对上 kernel**：`ep_recv_counts` 的元素个数、哪一段是有效 token、哪一段是 padding，随 arch、`global_bs`、mask 变化。在 Python 里对整个 buffer 做 `sum()` 或 `max()`，会把偏移和计数加在一起。MegaMoe 返回的 `expert_tokens` 又是另一块缓冲（`FusedMC2CommImpl` 556–560 行的注释：实例上的 `expert_token_nums` 只是预分配的 in/out，真正结果是算子返回值）。

## 5. 观测误区

1. 选择器日志里的 `num_tokens` 在 V1、DP=1、开图时是 **桶大小**。拿它和调度器的 prefill/decode token 比，会把「padding 越过 C」说成「请求本身越过 C」。
2. DP>1 且提供 `dp_metadata` 时，V2 用跨 rank 最大值选择实现（`platform.py` 659–671 行）。跳过 DP 协调时要另查传参；不能按局部耗时让各 rank 自行换方法。
3. `ALLGATHER` 这个枚举在 EP 关闭或 EP=1 时是提前返回。它不证明 HCCL all-gather 已执行。
4. 图回放步的 Python hook 看不到图内的 dispatch/GMM/combine。捕获、profile、V2 为 MC2 缓冲做的 dummy run 会多看到几次。
5. `FUSED_MC2` 没有三段独立设备时间。Host 侧 `record_event` 在 `maybe_record_event` 里还会因 shared-expert 多流而省略（`moe_mlp.py` 28–46 行），Python 区间不能相加。
6. `expert_token_nums` 要先看 type 0/1。AllGather 的 `group_list` 与 MC2 的 `expert_token_nums` 不是同一布局。
7. 要区分 CPU 标量和设备张量。V1 `worker/v1/model_runner.py` 857–909 行构造的是 CPU 张量，普通 DP 协调的等待点要查 `cpu_group` 的 `all_reduce`，不能仅凭 `ascend_forward_context.py` 161 行的 `.item()` 就归因为 NPU 同步。给设备端专家计数逐层加 `.item()` 则可能引入新的同步。

## 6. 最小可验证实验

不需要新写功能就能做的，按「先离线、后上机」：

1. **已有单测（需在装好依赖的环境跑，本次未跑）**：`tests/ut/test_ascend_forward_context.py` 覆盖非 MoE、EP 关闭、A3 的 C 与 C+1、A3 fused 绕过容量、A5 的 world 与 top-k、A5 draft 量化守卫。预期断言就是上一节的表。
2. **日志对照，仍可不看耗时**：一次 eager、固定短输入。每个真实 forward 打四元组：`select` 的 `num_tokens`、`get_mc2_tokens_capacity()`、`mc2_mask` 的 True 个数、`SchedulerOutput.total_num_scheduled_tokens`。四元组在 eager、无 DP padding 时应满足 mask 的 True 个数等于调度 token 数；选择器整数可以更大，一旦更大就要回到图档或 DP max。
3. **同一输入的 eager 与 `FULL_DECODE_ONLY`**：只比较短 decode。记录桶大小与 mask。Host 空隙是否变小属于 profiler，本次没有 trace。
4. **上机才有意义的**：四 rank 短 trace，对上 `npu_moe_distribute_dispatch_v2` 或 `dispatch_ffn_combine` / MegaMoe 的实际名字；打印一个 step、一层的 `expert_token_nums` shape/dtype 与前几个值，并注明 type。缺失的 rank 保持未知，不要补 0。不要用均匀假路由证明 EPLB 收益。

性能交叉点（MC2 容量是不是也是比 AllGather 更快的分界）源码没有回答。选择器在 `N=C` 与 `N=C+1` 换实现，是策略分支。要比较速度，必须两边输入形状、路由、权重、prepare/finalize 语义都合法，再看设备时间。默认 A5、TP4、top-k=8 在容量外的实现是 AllGather，容量内是 MC2；这只说明两条路径的切换位置，不说明哪条更快。

## 7. 面试时可以追问的点

- 为什么 running 先于 waiting？长 prompt 被切碎之后谁保证 decode 每步还能前进？用第 1 篇的预算 4 把第 6 步以后一个新的 10-token 请求插进来，说明它只能吃剩余预算。
- 抢占为什么清 `num_computed_tokens` 而不是把块换出？前缀缓存怎样让恢复不必从 token 0 重算？引用计数和空闲队列队尾各做什么？
- FULL 回放时哪条 V2 路径可能没有重新调用选择器？改 `forward_context.moe_comm_method` 之后，图内算子还会跟着变吗？参见 [Runner 的三条执行路径](02-Runner-图与插件.md)。
- A3 默认超容量是 AllToAll，A5 在 `world_size<=top-k` 时是 AllGather。`enable_fused_mc2=1` 之后这两句哪句还成立？
- `ep_recv_counts` 为什么不能在 Python 里直接 `sum`？type 0 和 type 1 差在哪？
- 单卡日志出现 `ALLGATHER` 时，你要再看哪两个条件，才敢说没有跨卡通信？
