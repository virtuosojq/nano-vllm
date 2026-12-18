# 03 项目 B：基于 vllm-ascend 的 MoE 通信诊断与策略验证

**问题：在 A5 四卡上，MC2 能处理的最大 token 数，是否也是它比 AllGather 更快的分界点？** 先证明两条路径在同一输入上都可用，再谈优化。若只有一条路径可用，改为解释默认路径的真实瓶颈。

资源：A3 单卡用于日常编译、开发和单机验证；A5 整机排队使用四卡，计划申请两次窗口。两台机器独立部署，不混合组网。具体环境与留档见 [00](00-环境与工作流.md)。

## 1. 第 3 周：先定模型和对照组

- A3 先确认可用的**逻辑设备数**。只有一个时做 TP1，优先跑得下的 Qwen3-30B-A3B W8A8；不兼容就先用 Qwen3-8B 验证通用 step 统计和图模式。只有两个逻辑设备均获分配且可通信时才尝试 TP2 + EP。
- A5 主实验只选一个 MoE 模型。优先验证 Qwen3-30B-A3B（128 专家、top-k=8），本地 `docs/source/tutorials/models/Qwen3-30B-A3B.md` 未覆盖 A5，先核对实际版本、权重和 EP 支持。备选 `google/gemma-4-26B-A4B-it` BF16，见同目录 `Gemma4.md`，换模型后重读 top-k 和支持矩阵。
- Qwen3-30B-A3B 的 30.5B 总参数约占 61 GB BF16 权重，3.3B 是每 token 激活量。KV 约 96 KiB/token（BF16、全模型、未计分片）。以实际可用显存、图和工作区占用、引擎报告的 KV 块数为准。
- 先用匹配版本的官方配置跑通固定短输入，再固定模型 revision、精度、tokenizer、输入、输出上限、种子、并行组和图模式。保留一次正确性输出与无 profiler 基线。

| 实验 | 固定条件 | 唯一要回答的问题 |
|---|---|---|
| A3-D0/D1 | 同一可运行模型、同一 TP、eager，诊断关/开 | 观测改动本身多贵？ |
| A3-G | 诊断关闭，同一负载，eager vs `FULL_DECODE_ONLY` | 小批 decode 的 Host 空隙、padding 和 TPOT 如何变？ |
| A5-P0/P1 | 同权重，TP4、DP1、PP1，EP 关/开 | 开 EP 的**整体**收益如何？不是 MC2 单算子收益 |
| A5-M | 固定 TP4 + EP、同一批输入和路由，比较合法路径 | 有无稳定的性能交叉点？ |
| A5-V | 同一服务配置，默认实现 vs 候选补丁 | 用户可见的 TTFT、TPOT、goodput 是否改善？ |

时间充裕再做 TP2 或 TP1+DP4+EP。它们改变了计算分片、通信组和批组成，单列结果。不同平台、精度、卡数的结果不用于单因素归因。

## 2. 第 4～5 周：写可测试的诊断工具

在个人开发分支实现，**计划产物，不是已有功能**。先做默认关闭的 step 记录器、离线聚合器和测试，再考虑改通信策略。

1. **调度侧**：为每次 forward 关联 `run_id / step_id / rank`，记录实际 prefill、decode token 数、请求数、KV 使用率。混合步单列，不能把长输入场景全当成纯 prefill。
2. **选择侧**：在 `vllm_ascend/ascend_forward_context.py` 对照 `set_mc2_tokens_capacity()` 和 `select_moe_comm_method()`。先用已有 debug 日志核对，记录选择器实际输入、容量、实际路径、图模式、padding 前后 token 数。区分跨 DP 最大值与本 rank 有效 token，不把 warmup、捕图或重复调用计作新 step。
3. **专家侧**：在 `ops/fused_moe/token_dispatcher.py` 选少量层抽样。MC2 的 `expert_token_nums` 和 `ep_recv_counts` 先核对格式、累计计数、有效区域和 padding，再统计。AllGather 单独解析其 `group_list`。不保存 prompt 和权重。
4. **耗时侧**：用 Ascend PyTorch Profiler + MindStudio Insight 对照 `prepare_finalize.py`、`moe_comm_method.py`、`moe_mlp.py`。按 rank 看 prepare、dispatch、GMM、combine、finalize 和等待。Python 调用时长不是设备耗时；重叠区间不能简单相加，融合算子不能拆出不存在的独立时长。
5. **实现约束**：有界缓存、按窗口采样、异步或批量导出。热路径不逐层 `.item()`、不插全局同步、不加逐步跨 rank 汇总。ACL Graph replay 不一定重复执行 Python 钩子，按设备 trace 校验覆盖率。

离线报告至少给出：按实际 token 数分桶的路径占比、每层 `max(rank 接收的有效专家 token 数) / mean(...)`（均值为零跳过）、最慢 rank 与 step 延迟的关系。先检查各 rank、各层计数是否齐全，缺失标记为未知，不补零。

**不用等 A5 的验收项**

- [ ] 模拟四 rank 数据，覆盖均衡、单 rank 过热、空步、累计计数、缺 rank、重复记录；汇总器有单元测试。
- [ ] 对照 `tests/ut/test_ascend_forward_context.py`，测 `C-1 / C / C+1`、`world_size` 与 top-k 的边界、EP 关闭和单 rank 回退。`C` 表示本次启动实际 MC2 容量。
- [ ] A3 跑 D0/D1 与 G，报告开销和输出一致性。没有 EP 时只验通用字段；模拟数据不充当多卡实测。
- [ ] 沿 `FusedMoE → MoECommMethod → TokenDispatcherWithMC2 → torch_npu.npu_moe_distribute_{dispatch,combine}_v2 → op-plugin → ops-transformer/mc2` 追一层。核对真实调用版本，解释输入布局、路由重排、收发计数和同步点。

## 3. 第 6 周：A5 窗口一，先确认实际通信路径

以下是本地版本的源码预测，按上机 commit 复核 `device/hardware_profile.py` 与 `ascend_forward_context.py`。只讨论普通 MoE、有效 EP、无 LoRA、无融合覆盖的主模型路径：

- A3：容量内 MC2，超容量 AllToAll。一个 rank 不满足有效 EP，不会产生跨卡通信。
- A5：多 rank 且 `num_tokens ≤ C` 时走 MC2；超过容量且 `world_size_across_dp ≤ top_k` 时走 AllGather，否则走 AllToAll。
- 所以 Qwen3-30B-A3B 在 TP4、DP1、PP1 下 `4 ≤ 8`，超限预期是 **AllGather**。不要求跑出三条路径，也不通过修改模型 top-k 制造对比。
- `C` 受图捕获尺寸、并发、TP、`enable_prefill_mc2` 与算子限制影响，不是固定常数。记录运行时值；容量外不能强行走 MC2。未开启 EP 时选择器名称也不能证明实际发生了 AllGather。

按优先级执行，窗口缩短时从末尾删：

1. **保底**：版本、拓扑、权重、实际 rank 分组、显存、启动日志；固定输入跑 P0/P1，核对输出、采样参数和实际通信方法。先保存结果再做长压测。
2. **定位**：短 decode、长 prefill 和混合流量各取一段。以 `16 / 64 / 128 / 256 / 512 / 1024 / 2048` 为候选，加测 `C` 附近。服务端并发不等于每步 token 数，按实测分桶。抓同一窗口所有 rank 的 trace，另跑一组关闭诊断和 profiler 的性能基线。
3. **可选同输入对照 M**：仅在框架和算子允许两条路径的交集内，用离线层级回放，固定 hidden states、路由、权重、数据布局与输出语义，包含 prepare/finalize。先校验数值，再比较耗时。若没有合法同形状对照，仅报告默认策略的行为，不从阈值两侧不同负载推断谁更快。

## 4. 第 7 周：离线分析，只选一个改动

先问最慢 rank 的关键路径在哪里，再决定是否改代码：

- **路径选择**：若相同输入下 AllGather 在容量内某区间稳定更快，才考虑新增默认关闭的性能阈值 `T ≤ C`。保留所有原有能力检查、融合分支和容量硬限制。所有 rank 用相同决策输入，确保 Runner 的 padding、图捕获/重放与真实 forward 选择一致。禁止按各 rank 的局部耗时独立切换。
- **专家倾斜**：若慢 rank 与专家热度相关，固定真实路由验证 EPLB 或专家布局，计入迁移和额外显存成本。强制均匀路由只能做诊断，不能作正确性或生产收益证据。
- **Host 或 padding**：若瓶颈在图分桶，按实际分布优化 capture sizes，验证图显存和未命中回退。通信量化、融合算子和多流重叠只作为后续课题。
- **没有充分证据**：保留默认策略，提交可复现的诊断补丁、开销数据、测试和未观察到收益的适用范围。不能把诊断本身写成加速。

## 5. 第 8 周：A5 窗口二，验证与交付

- [ ] 先跑小样本贪心校验和边界测试；核对输出长度、异常、数值容差与任务精度。分布式冒烟覆盖多次变化的 batch，验证无挂起、OOM 和图重放错误。保留一键关闭改动的配置。
- [ ] 同机同权重、同请求序列和速率，预热后交替跑默认/候选各至少 3 次；报告中位数和极差。至少一组负载不参与调参，记录过载、失败率与显存峰值。若只有单次结果，标为探索性。
- [ ] `vllm bench serve` 两侧显式 `--temperature 0`。固定长度性能对照用 `--ignore-eos`；质量评测正常结束。饱和吞吐与在线延迟分开，在线记录 TTFT/TPOT/ITL p99、达标比例、goodput 和阈值。例：TTFT ≤ 500ms 且 TPOT ≤ 50ms，仅作实验 SLO。
- [ ] 分三层写结论：算子/通信耗时 → 整层关键路径 → 服务指标。提升落在波动范围、正确性失败或其他负载明显退化时，不宣称优化成功。
- [ ] 交付个人补丁与测试、复现命令和环境清单、脱敏结果、一次请求到 MC2 的调用图、[一页说明及追问](05-手写代码与系统设计.md)。尚未取得 A5 窗口时，只交付 A3 实测和选择器测试，明确多卡未验证。

本地参考根目录：`/home/wjq/tmp/vllm-ascend/`。优先查 `docs/source/user_guide/configuration/additional_config.md`、`docs/source/developer_guide/performance_and_debug/service_profiling_guide.md`。旧 A3 启动范例见 [A3 附录](03-项目B-vllm-ascend-A3.md)，不作为 A5 启动参数。
