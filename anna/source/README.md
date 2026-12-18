# vLLM 0.31.0 与 vllm-ascend 源码导读

对照本地树直接阅读后的工程笔记。行号对应当时工作区，后续提交会漂移。

## 版本与工作区

| 树 | 位置 | 版本 | 说明 |
|---|---|---|---|
| vLLM | `/home/wjq/infra/vllm` | `v0.31.0`，`db9527a46873454610df6dbedf79a36d6bf1a7f6` | detached HEAD，`git status` 干净。提交说明：Add Transformers version upper bound |
| vllm-ascend | `/home/wjq/tmp/vllm-ascend` | `d04ca23915093c662b4061c77d0c08a07791d7dc` | `main` 跟踪 `origin/main`，工作区干净。提交说明：Gather RoPE cos/sin rows |
| nano-vllm | `/home/wjq/infra/nano-vllm` | `a274636ff0d5326a5d648a3accb9e517dddb57ce`，分支 `bench-v2` | 工作区干净。hybrid 调度在同一次检出的 `nanovllm/engine/scheduler.py` |

未安装依赖，未启动进程，未上机。下面凡是设备耗时、带宽、命中率，都没有实测数字。

## 证据分级

- **已证实**：本树函数、分支、单测断言或算子 tiling 校验能直接读到。
- **静态推断**：由上述代码推出的数值或调用顺序，依赖文中写出的假设；换配置会变。
- **需硬件验证**：选择器名字、图回放、HCCL/MC2 缓冲、rank 间计数，必须在对应 SoC 上对日志或 trace 才能定论。

## 怎么读

1. [端到端、调度、KV 与 token 预算](01-端到端调度与KV.md)
2. [Runner、attention 元数据、图与插件](02-Runner-图与插件.md)
3. [MoE 选择器、MC2、计数与 TP4 举例](03-MoE选择器与MC2.md)

上游默认模型运行器在 `VllmConfig.use_v2_model_runner`（`vllm/config/vllm.py` 约 701–761 行）：环境变量未设置、有 Triton、且没有 V2 不支持特性时返回 True。昇腾在 `vllm_ascend/mrv2_utils.py` 的 `use_v2_model_runner` 里换掉这个属性，未设置环境变量时也默认 V2，黑名单（pooling、部分投机、DSA-CP 等）才回 V1。普通 Qwen MoE、无投机，静态上走 **V2**。V1 runner 仍在树里，并且是 `set_ascend_forward_context` 把有效 token 与 padding 拆开的那条路径。两套都要能指到函数。

## 三句话结论

调度器没有 prefill 步 / decode 步。每步先给 running 分 token，再把同一份 `max_num_scheduled_tokens` 的剩余给 waiting；chunked prefill 是剩余预算不够整段 prompt 时的切分。KV 抢占是释放块并重算，前缀缓存只认满块，命中块用引用计数从空闲队列摘出。

昇腾用 entry point `vllm.platform_plugins` 换成 `NPUPlatform`，再按安装包里的 SoC 选 `HardwareProfile`。图回放不重跑捕获进图的 Python。V2 的 eager / PIECEWISE 路径传入补齐后的 token 数，有 DP 元数据时选择器取跨 rank 最大值。FULL 要区分捕获与回放，不能靠选择器日志条数统计设备调用。

普通 MoE 主模型、多 rank 有效 EP、无 LoRA、融合关闭时，A3 容量内 MC2、超容量 AllToAll；A5 容量内 MC2，超容量时 `world_size_across_dp <= top-k` 走 AllGather，否则 AllToAll。TP4、DP1、PP1、PCP1、top-k=8 超容量因此落在 AllGather。A5 是否绕过容量比较还取决于 MegaMoe 支持状态，不能只看 `enable_fused_mc2=1`。这些是源码分支，不是已经测过的性能交叉点。
