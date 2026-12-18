# 从昇腾通信到推理引擎：源码与社招调研

2026-12-18 · [源码导读与版本](source/README.md) · [职位、面经与证据范围](market/README.md) · [原有 10 周计划](../interview-plan/README.md)

## 先按目标选一条路线

**想做推理框架开发：** [腾讯云推理框架岗原文](https://careers.tencent.com/tencentcareer/api/post/ByPostId?postId=2108854783036272640&language=zh-cn) 要求研发引擎和 PD 分离调度，`ImportantItem` 还提到 Ascend C。先用 [调度与 KV](source/01-端到端调度与KV.md) 解释两条 decode 和一个长 prompt 如何分享预算，再到 [Runner 与图](source/02-Runner-图与插件.md) 推导 `query_start_loc`、物理槽和图填充。最后回答：如果 prefill 和 decode 在不同实例进行，KV 由谁传、传多少、何时可开始 decode？这是从岗位延伸出的设计题，项目 A 没有实现 PD 分离。

**想做 MoE 通信优化：** [腾讯通信库岗原文](https://careers.tencent.com/tencentcareer/api/post/ByPostId?postId=1930438817001635840&language=zh-cn) 直接列出 HCCL、CANN、dispatch/combine 和负载均衡。读 [MoE 选择器与 MC2](source/03-MoE选择器与MC2.md)，先解释 A5 上 TP4、DP1、PP1、PCP1、top-k=8 在普通多 rank EP、无 LoRA、融合关闭时为何超容量选 AllGather。再讨论该实现的 prepare 是否真的发起了集合通信，以及怎样在 [项目 B](../interview-plan/03-项目B-vllm-ascend-A3-A5.md) 中核实。

**想做算子与性能优化：** [京东推理优化岗原文](https://zhaopin.jd.com/web/job-info-detail?requementId=228252) 同时看国产 NPU 集合通信、编译和量化。拿 [项目 A](../results/项目A-一页说明.md) 的 INT8 KV 块数异常练排障：先区分可用显存预算和每块字节，再查图、工作区和量化元数据。不要把 KV 量化说成生产级 W4A8 经验，或把块数下降直接归因于 scale。

## 一次 45 分钟自测

1. **10 分钟，纸笔。** 两条 decode 各占 1 token，长 prompt 长 10，统一预算 4。写出 5 步分配和第一次有效采样的时点。换为 nano hybrid 独立 prefill 预算 4 后，为什么更早采样不证明速度更快？
2. **15 分钟，查代码。** 有效 token 数 4、图档 8，区分调度数、runner 输入数、选择器输入和 mask。先判断混合批是否会走 FULL，再解释为什么 V2 回放可能没有新的选择器日志。
3. **10 分钟，口述。** 同一模型在 `C` 和 `C+1` 换了通信路径，能否推出性能交叉点？列出相同输入对照、路由校验和不带 profiler 的基线各能排除什么干扰。
4. **10 分钟，按原帖复盘。** 从 [面经第 1、2 节](market/04-面经.md) 选一道手写题，先说明输入、精度与 CPU 对拍方式，再用 [岗位差距与练习](market/05-要求差距与练习.md) 区分已有经历和待补证据。

## 证据边界

- 源码基于 vLLM `v0.31.0`（`db9527a`）和 vllm-ascend `d04ca23`。手算与分支分析不是硬件测量。本次没有跑 GPU/NPU 实验。
- [8 份职位正文](market/02-在招职位.md) 来自 4 家公司；[3 份已结束职位](market/03-历史职位.md) 单列。接口可读不保证名额，投前核对官网。面经中 4 篇候选人复盘只有 2 篇明确提及社招，不据此推算市场考题频率。
- 首轮方法见 [检索记录](market/01-检索记录.md)。同日另行核对了腾讯通信库与推理框架、华为架构师、京东推理优化的官网正文，以及月之暗面和部署优化社招两篇原帖；另补充 2 份公开题源。面经仅证明作者公开写过这些内容。
