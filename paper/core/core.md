# avsg

> AVSG: ACCELERATED VECTORIZED SPARSE GATHER
FOR EFFICIENT KV CACHE OFFLOAD IN SPARSEATTENTION LLM SERVING

> each request contributes Nq = Nmtp + 1 tokens.：每一轮生成请求，需要校验的 token 总数 = MTP 预猜 token 数 + 主模型原生预测的 1 个 token

AVSG 是一种专为卸载 DSA 推理设计的==后处理 Gather 算子==，旨在保留原始 Token 选择的前提下
核心优化，可以通过下面一张图说明，

主要通过以下三种机制最小化 KV 传输延迟：
1. **向量化哈希匹配（Vectorized Hash Matching via Open Addressing）**：
替代传统的标量双指针匹配，AVSG 使用基于开放寻址法（Open Addressing）的向量化哈希探针。通过将选定的 Token 索引 $x$ 映射至 HBM 缓冲区槽位 $o$，并在每个 AICore 上使用 SIMD 指令并行处理匹配请求。该算法的时间复杂度为 $O(1)$，且延迟随缓冲区大小 $S$ 和选择数量 $K$ 的增加呈亚线性增长，在 $S=K=2048$ 时，比标量匹配快 2.80 倍。
2. **均衡的多核 H2D 传输（Evenly Partitioned Multi-Core H2D Transfer）**：
为了平衡负载，AVSG 动态地将所有 Cache Miss 任务进行汇总，并将其均匀分配给所有可用的 AI-Cores。给定一批任务的总 Miss 次数 $N_{miss}$ 和核心数 $C$，每个核心负责的传输量为 $\lfloor N_{miss}/C \rfloor$ 或 $\lceil N_{miss}/C \rceil$。通过这种方式，即使在极低批次下，也能实现比请求级分配高出 34.44 倍的有效带宽。
3. **基于生命周期的缓存管理与 MTP 共享（Lifetime-based Buffer Management）**：
每个槽位配备了一个 8 位的生命周期（Lifetime）计数器，通过 HIT 事件进行刷新（重置为 $L$），并通过步进衰减实现类似 LRU 的置换策略。此外，AVSG 支持多 Token 预测（MTP）迭代中的共享缓冲区重用，确保后续 Token 可以复用先前步骤预留的槽位，从而减少冗余传输。

>resident ids
> **直译：驻留 ID / 常驻 token 编号**（和你前面 ACH、稀疏注意力、KV offload 同一套论文体系）# resident ids
> scalar dual-pointer scan 标量双指针扫描算法


