# 03 附录：A3 上的 Qwen3-30B-A3B 部署与源码索引

> 项目目标、进度和验收以 [A3 开发与 A5 四卡验证计划](03-项目B-vllm-ascend-A3-A5.md) 为准。本页只保留 A3 参考配置，不能直接套用到 A5。

**先确认分配范围**：单卡不代表两个可用 rank。只有一个逻辑设备时只看 C1；若模型或量化不支持，退回小模型做观测和图模式实验。C2～C4 仅在明确分配两个可通信逻辑设备时选做。

## 一、模型和配置

### 为什么选 Qwen3-30B-A3B

- MoE 结构：总参数 30.5B，每个 token 激活 3.3B；48 层，128 个专家，每个 token 选 8 个。正好落在 EP、MoE 通信、MC2 上。
- vllm-ascend 有官方教程（本地 `docs/source/tutorials/models/Qwen3-30B-A3B.md`），有现成的 W8A8 权重和 EAGLE3 draft 模型，环境问题最少。
- 官方给了参照精度：A3 上 W8A8 的 GSM8K（4-shot CoT，AISBench）为 92.87%，可以用来检验你的部署是否正常。

### 显存估算（面试时也会被问）

- BF16 权重：30.5B × 2 字节 ≈ 61GB
- W8A8 权重：约 31GB
- KV cache 每个 token：`2 × 48 层 × 4 个 KV 头 × 128 head_dim × 2 字节 = 98,304 字节 ≈ 96KB`
- A3 一台 8 卡、双 die 设计，系统里是 16 个 `/dev/davinci*`。每个 die 的显存以 `npu-smi info` 为准（官方教程按 64GB 写）。
- 单设备优先验证 W8A8，实际 KV 容量需扣除权重、激活、图、通信和运行时工作区后读取引擎日志。权重能放入不等于能完成服务启动。

### 配置矩阵

| 编号 | 权重 | die 数 | 并行 | 图模式 | MoE 通信（预期） | 用途 |
|---|---|---|---|---|---|---|
| C1 | W8A8 | 1 | TP1 | ACL Graph | 无跨卡通信 | 单 die 基线，没有通信干扰 |
| C2 | BF16 | 2 | TP2 | ACL Graph | ALLGATHER | TP 基线 |
| C3 | BF16 | 2 | TP2 + EP | ACL Graph | 按 token 数在 ALLTOALL / MC2 间选择 | EP 和 MC2 的效果 |
| C4 | 同 C3 | 2 | TP2 + EP | eager（`--enforce-eager`） | 同 C3 | 图模式的效果 |

「MoE 通信（预期）」一列来自代码：`vllm_ascend/ascend_forward_context.py` 的 `select_moe_comm_method()`，不开 EP 或 EP 组大小为 1 时用 ALLGATHER；开了 EP 后按硬件策略、当前 token 数和 MC2 容量选择。实际用了哪种，要从日志或 profiler 里确认。

**C1 和 C2 同时改变精度与设备数**，即便归一化到每 die 也不能归因于 TP。只有一个逻辑设备时，固定 C1 的权重和负载，比较 eager 与图模式。

---

## 二、A3 启动示例

### 2.1 起容器（只映射要用的 die）

下例假设明确分配了 0、1 两个设备；**只有一个设备时删掉第二个映射，替换为实际分配的 ID**。已有托管容器则跳过。

```bash
: "${IMAGE:?先设置与驱动和 vLLM 版本匹配的 A3 镜像}"
docker run --name vllm-ascend-env --ipc host --net host \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /path/to/models:/models -v /path/to/work:/work \
  -it -d $IMAGE bash
```

只使用分配给当前作业的设备，空闲不代表已获分配。

### 2.2 起服务

参照官方教程的单机部署命令，按配置矩阵改并行度：

```bash
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"          # A3 需要，A2 不需要
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# C1：单设备启动示例，沿用作业分配的可见设备，先验证 eager
vllm serve /models/Qwen3-30B-A3B-W8A8 --served-model-name Qwen3-30B-A3B \
  --tensor-parallel-size 1 --quantization ascend --enforce-eager \
  --max-model-len 4096 --max-num-seqs 16 --port 8000
```

停掉 C1 后才能复用端口。只有两个逻辑设备时才考虑以下独立示例：

```bash
# C3：BF16、TP2 + EP、只在 decode 用整图
vllm serve /models/Qwen3-30B-A3B --served-model-name Qwen3-30B-A3B \
  --tensor-parallel-size 2 --enable-expert-parallel \
  --max-model-len 4096 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --distributed-executor-backend mp \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --gpu-memory-utilization 0.9 --port 8000

# C2：去掉 --enable-expert-parallel
# C4：移除 --compilation-config，换为 --enforce-eager
```

官方教程还用了 `--additional-config '{"weight_nz_mode": 2}'`（权重转 NZ 格式）和 `--no-enable-prefix-caching`。建议：**基线先完全照官方配置跑一次**，确认能复现正常性能；然后再按你的矩阵逐项改，每次只改一个变量。

### 2.3 基线压测

复用项目 A 的场景定义和客户端参数（vllm-ascend 的性能文档也明确用 vLLM 自带的 benchmark 保持对齐），模型名和 tokenizer 换成 Qwen3-30B-A3B：

- S1：random 1024→128，rate=inf
- S2：random 128→1024，rate=inf
- S3：ShareGPT，按当前可用基线的 `R_max` 选择稳定和接近饱和的两个速率，所有性能对照显式指定 `--temperature 0`

ShareGPT 数据集要提前传到 A3 上（`00-环境与工作流.md` 的同步方式）。

### 2.4 精度基线

两种工具选一种，在实际可用配置上对照改动前后。仅在模型、提示模板、shot 数和评测参数相同时对照参考分数：

- **AISBench**（官方教程用的，能直接和 92.87% 对比）：`ais_bench --models vllm_api_general_chat --datasets gsm8k_gen_4_shot_cot_str --mode all`
- **lm-eval**（和项目 A 用的一致）：参照本地 `docs/source/developer_guide/evaluation/using_lm_eval.md`

### 2.5 本周读的代码

按第 2 周的「平台插件接口清单」逐项对照：

| 文件 | 看什么 |
|---|---|
| `vllm_ascend/platform.py` | `NPUPlatform` 实现了清单里的哪些接口；attention backend、静态图 wrapper、worker 类分别指向哪 |
| `vllm_ascend/patch/` 和 `docs/.../Design_Documents/patch.md` | 对 vLLM 打了哪些补丁；挑 3 个，说出「vLLM 原来的抽象哪里不够用」 |
| `vllm_ascend/worker/worker.py`、`worker/v1/model_runner.py` | 和 vLLM 的 GPU model runner 比，输入准备、图捕获、KV 分配有哪些不同 |
| `vllm_ascend/attention/attention_v1.py` | 用的是哪个 `torch_npu` 注意力算子；prefill 和 decode 是否走不同算子 |
| `docs/.../Design_Documents/ModelRunner_prepare_inputs.md` | 官方对输入准备的说明 |

---

## 三、Profiler 与算子链路参考

参照本地 `docs/source/developer_guide/performance_and_debug/service_profiling_guide.md`：

- **Ascend PyTorch Profiler**：用 MindStudio Insight 打开。S1、S2 只是偏重不同阶段，按真实 step 区分 prefill、decode 和混合批。
- **MS Service Profiler**：看服务级（调度、排队、批组成），用来解释 TTFT。

核对设备空隙是 Host 下发、流依赖还是等待其他 rank。单 rank 不报告跨卡通信耗时。

### MoE 全链路追踪

这是项目 B 最核心的部分，也是你最有优势的部分。沿着下面的路径读代码，每一层写一句「这一层做了什么决定」：

```
vLLM: model_executor/layers/fused_moe/  FusedMoE 层（通用抽象）
  │
  ▼
vllm-ascend: ops/fused_moe/fused_moe.py      昇腾版 FusedMoE
  │
  ├── ascend_forward_context.py: select_moe_comm_method()
  │     不开 EP → ALLGATHER；开 EP → 按策略、token 数、MC2 容量选 ALLTOALL / MC2 / FUSED_MC2
  │
  ├── ops/fused_moe/moe_comm_method.py
  │     AllGatherCommImpl / AlltoAllCommImpl / MC2CommImpl / FusedMC2CommImpl
  │
  ├── ops/fused_moe/token_dispatcher.py
  │     MC2 路径：torch_npu.npu_moe_distribute_dispatch_v2 / npu_moe_distribute_combine_v2
  │     AllGather 路径：torch_npu.npu_moe_init_routing_v2
  │     AlltoAll 路径：torch_npu.npu_moe_token_permute / npu_moe_token_unpermute
  │
  ├── ops/fused_moe/moe_mlp.py
  │     专家 FFN：grouped matmul + torch_npu.npu_swiglu
  │
  ▼
torch_npu 算子注册（对照本地 /home/wjq/opsCode/op-plugin）
  │
  ▼
CANN 算子（本地 /home/wjq/opsCode/ops-transformer）
      mc2/moe_distribute_dispatch_v2、mc2/moe_distribute_combine_v2
      moe/ 下的路由与重排算子、gmm/ 下的 grouped matmul
```

追踪时要回答的问题：

1. A3 普通 EP 路径如何按 token 数和容量选择通信方法？为什么不能只看 prefill/decode 标签？
2. FUSED_MC2 比 MC2 多融合了什么？（`moe_comm_method.py` 的注释提到 dispatch、FFN、combine 融合成一个算子）
3. `moe_distribute_dispatch_v2` 在 kernel 内部是怎么做通信的？和 HCCL 集合通信库调用有什么区别？（这一层用你在 `ops-transformer` 和 HCCL 上的经验来讲）
4. 为什么 MC2 要求各 rank 的 token 数一致？（`vllm_ascend/utils.py` 里有相关注释）
5. ALLGATHER 路径在 TP 下多做了哪些冗余计算或通信？

## 四、vllm-ascend 本地文档阅读清单

路径都在 `/home/wjq/tmp/vllm-ascend/docs/source/` 下。

| 文档 | 什么时候读 | 为什么 |
|---|---|---|
| `tutorials/models/Qwen3-30B-A3B.md` | 第 3 周第 1 天 | 部署命令、硬件需求、参照精度 |
| `developer_guide/performance_and_debug/performance_benchmark.md` | 第 4 周 | 压测方法，和 vLLM 对齐 |
| `developer_guide/evaluation/using_lm_eval.md`、`using_ais_bench.md` | 第 4 周 | 精度评测 |
| `developer_guide/Design_Documents/patch.md` | 第 4 周 | 补丁机制 |
| `developer_guide/Design_Documents/ModelRunner_prepare_inputs.md` | 第 4 周 | 输入准备 |
| `user_guide/configuration/additional_config.md`、`env_vars.md` | 第 4 周 | 昇腾专有配置项 |
| `developer_guide/Design_Documents/ACL_Graph.md` | 第 5 周 | 图模式在昇腾上的实现和限制 |
| `developer_guide/performance_and_debug/service_profiling_guide.md` | 第 5 周 | profiler 用法 |
| `developer_guide/performance_and_debug/optimization_and_tuning.md` | 第 6 周 | host 侧调优 |
| `developer_guide/Design_Documents/npugraph_ex.md` | 第 6 周（做融合时） | FX 图融合 pass |
| `developer_guide/Design_Documents/model_runner_v1_eplb.md` | 有余力时 | 专家负载均衡 |
| `developer_guide/Design_Documents/disaggregated_prefill.md` | 有余力时 | PD 分离在昇腾上的实现 |
| `developer_guide/Design_Documents/quantization.md` | 做量化对比时 | W8A8 的实现方式 |

---

## 本阶段要掌握的知识点

详细内容见 `04-面试知识点.md` 第 7、8 章，这里列出本阶段必须能讲清楚的：

- 910C / A3 的硬件组成：双 die、AI Core 里 Cube 和 Vector 的分工、片上存储层次、HCCS 互联
- ND 和 NZ 数据格式，为什么权重要转 NZ（`weight_nz_mode`）
- ACL Graph 和 CUDA Graph 的异同；FULL_DECODE_ONLY 为什么是常用选择
- MoE 推理的三种通信方式：AllGather、AlltoAll、MC2，各自的适用场景
- MC2 的含义：把计算和通信融合进同一个算子，减少同步和 host 介入
- EP 的负载不均问题和 EPLB（冗余专家）
- W8A8 静态量化和动态量化的区别（Qwen3-30B-A3B-W8A8 里 attention 用静态、专家用动态）
- `HCCL_BUFFSIZE`、`HCCL_OP_EXPANSION_MODE` 这两个环境变量是干什么的
