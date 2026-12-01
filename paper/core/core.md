# avsg

> AVSG: ACCELERATED VECTORIZED SPARSE GATHER
FOR EFFICIENT KV CACHE OFFLOAD IN SPARSEATTENTION LLM SERVING

> each request contributes Nq = Nmtp + 1 tokens.：每一轮生成请求，需要校验的 token 总数 = MTP 预猜 token 数 + 主模型原生预测的 1 个 token

AVSG 是一种专为卸载 DSA 推理设计的==后处理 Gather 算子==，旨在保留原始 Token 选择的前提下
核心优化，可以通过下面一张图说明，

主要通过以下三种机制最小化 KV 传输延迟：
1. **向量化哈希匹配（Vectorized Hash Matching via Open Addressing）**：
替代传统的标量双指针匹配，AVSG 使用基于开放寻址法（Open Addressing）的向量化哈希探针。通过将选定的 Token 索引 $x$ 映射至 HBM 缓冲区槽位 $o$，并在每个 AICore 上使用 SIMD 指令并行处理匹配请求。该算法的时间复杂度为 $O(1)$，且延迟随缓冲区大小 $S$ 和选择数量 $K$ 的增加呈亚线性增长，在 $S=K=2048$ 时，比标量匹配快 2.80 倍。

```python
import random
import time
from typing import Tuple, List


def scalar_dual_pointer_scan(selected_ids: List[int], resident_ids: List[int]) -> Tuple[List[int], List[int]]:
    """
    标量双指针归并匹配（基线算法）
    输入要求：两个数组预先升序排序
    return: hit_ids, miss_ids
    """
    p1 = p2 = 0
    hit = []
    miss = []
    K = len(selected_ids)
    S = len(resident_ids)
    while p1 < K and p2 < S:
        s = selected_ids[p1]
        r = resident_ids[p2]
        if s == r:
            hit.append(s)
            p1 += 1
            p2 += 1
        elif s < r:
            miss.append(s)
            p1 += 1
        else:
            p2 += 1
    # selected剩下的全部miss
    while p1 < K:
        miss.append(selected_ids[p1])
        p1 += 1
    return hit, miss


class AVSOpenAddressHashTable:
    """
    AVSG 开放寻址哈希表，对应 Vectorized Hash Matching
    复用前面ACH的规则：双质数探查、R重试上限、指纹匹配
    模拟SIMD：可以批量传入一组key，并行探查
    """
    def __init__(self, table_size: int, a1: int, a2: int, R: int):
        self.size = table_size
        self.a1 = a1
        self.a2 = a2
        self.R = R
        # 表项：(valid:bool, fingerprint:int, token_id:int)
        self.slots = [(False, 0, 0) for _ in range(table_size)]

    @staticmethod
    def _fingerprint(x: int) -> int:
        """短指纹，模拟硬件里的phi"""
        return (x * 0x9e3779b9) & 0xFFFF

    def _probe_positions(self, key: int):
        h1 = key % self.a1
        h2 = key % self.a2
        for i in range(self.R):
            pos = (h1 + i * h2) % self.size
            yield pos

    def insert(self, token_id: int):
        """插入resident id到开放寻址哈希表"""
        fp = self._fingerprint(token_id)
        for pos in self._probe_positions(token_id):
            valid, slot_fp, slot_val = self.slots[pos]
            # reusable 条件：无效 OR 指纹相等（这里简化，去掉lifetime，只做匹配对比）
            if (not valid) or (slot_fp == fp):
                self.slots[pos] = (True, fp, token_id)
                return True
        return False

    def lookup_one(self, token_id: int) -> bool:
        """单个key探查，命中返回True"""
        fp = self._fingerprint(token_id)
        for pos in self._probe_positions(token_id):
            valid, slot_fp, slot_val = self.slots[pos]
            if not valid:
                return False
            if slot_fp == fp and slot_val == token_id:
                return True
        return False

    def batch_lookup(self, query_ids: List[int]) -> Tuple[List[int], List[int]]:
        """
        【模拟向量化批量匹配】
        硬件上这里是SIMD并行同时探查多个query；Python串行循环模拟语义
        return hit, miss
        """
        hit = []
        miss = []
        for x in query_ids:
            if self.lookup_one(x):
                hit.append(x)
            else:
                miss.append(x)
        return hit, miss


if __name__ == "__main__":
    # ========== 配置：S=K=2048 和论文一致 ==========
    K = 2048
    S = 2048
    random.seed(42)

    # 生成resident集合（常驻HBM的id）
    resident_ids = random.sample(range(0, 100000), S)
    resident_ids_sorted = sorted(resident_ids)

    # 生成selected_ids：一部分命中resident，一部分miss
    overlap = int(K * 0.6)
    hit_candidate = random.sample(resident_ids, overlap)
    miss_candidate = random.sample([i for i in range(100000) if i not in resident_ids], K - overlap)
    selected_ids = hit_candidate + miss_candidate
    selected_ids_sorted = sorted(selected_ids)

    # ========== 1. 标量双指针 ==========
    t0 = time.perf_counter()
    hit_ptr, miss_ptr = scalar_dual_pointer_scan(selected_ids_sorted, resident_ids_sorted)
    t_ptr = time.perf_counter() - t0

    # ========== 2. 向量化开放寻址哈希匹配（AVSG） ==========
    hash_table = AVSOpenAddressHashTable(
        table_size=4096,   # 哈希表槽数 > S，降低冲突
        a1=7919, a2=7907,  # 两个不同大质数
        R=6                # retry budget
    )
    # 把resident全部灌入哈希表
    for rid in resident_ids:
        hash_table.insert(rid)

    t0 = time.perf_counter()
    hit_hash, miss_hash = hash_table.batch_lookup(selected_ids)
    t_hash = time.perf_counter() - t0

    # ========== 校验结果一致性 ==========
    assert set(hit_ptr) == set(hit_hash)
    assert set(miss_ptr) == set(miss_hash)

    print(f"===== S=K={K} 测试 =====")
    print(f"标量双指针耗时: {t_ptr:.6f} s")
    print(f"向量化哈希匹配耗时: {t_hash:.6f} s")
    print(f"Hit数量: {len(hit_ptr)}, Miss数量: {len(miss_ptr)}")
    print("结果校验一致 ✅")
    print("\n> 说明：Python是CPU串行模拟，看不到硬件SIMD 2.8x加速；"
          "论文2.8x是AICore上SIMD并行探查对比标量逐次比较的硬件实测值")

```

2. **均衡的多核 H2D 传输（Evenly Partitioned Multi-Core H2D Transfer）**：
为了平衡负载，AVSG 动态地将所有 Cache Miss 任务进行汇总，并将其均匀分配给所有可用的 AI-Cores。给定一批任务的总 Miss 次数 $N_{miss}$ 和核心数 $C$，每个核心负责的传输量为 $\lfloor N_{miss}/C \rfloor$ 或 $\lceil N_{miss}/C \rceil$。通过这种方式，即使在极低批次下，也能实现比请求级分配高出 34.44 倍的有效带宽。
3. **基于生命周期的缓存管理与 MTP 共享（Lifetime-based Buffer Management）**：
每个槽位配备了一个 8 位的生命周期（Lifetime）计数器，通过 HIT 事件进行刷新（重置为 $L$），并通过步进衰减实现类似 LRU 的置换策略。此外，AVSG 支持多 Token 预测（MTP）迭代中的共享缓冲区重用，确保后续 Token 可以复用先前步骤预留的槽位，从而减少冗余传输。

>resident ids
> **直译：驻留 ID / 常驻 token 编号**（和你前面 ACH、稀疏注意力、KV offload 同一套论文体系）# resident ids
> scalar dual-pointer scan 标量双指针扫描算法

## 流程图
模型调用流程
```text
GlmMoeDsaDecoderLayer × num_layers (逐层循环)

  DSA indexer ──► topk_indices [bsz, seq, 1, index_topk]  (全局 token id)
                             │
                             ▼
  modeling_glm.py:1494  if enable_offload and not is_prefill:
                             │
                             ▼
  modeling_glm.py:1541  run_avsg_offload(...)
        │  avsg_offload.py:41  _topk_id = topk_indices + 0   (拷贝，防原地污染)
        ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ avsg_offload.py:24  run_avsg_offload                                 │
  │  :43 is_dsa_shared_group_owner(layer_idx)?                           │
  │        ├── True(owner 层)                                            │
  │        │     :44 _process_avsg_match → :82 npu_avsg_match            │
  │        │     :48/:49 缓存 mapping/count 到 offload_cache             │
  │        └── False(非 owner)  复用 offload_cache 里的 mapping           │
  │  :53 _process_avsg_copy (所有层都跑) → :91 npu_avsg_copy             │
  └──────────────────────────────────────────────────────────────────────┘
                             │
  modeling_glm.py:1578  sparse_indices = topk_indices (已被 match 改写为槽位)
  modeling_glm.py:1639  npu_sparse_flash_attention(
         query, sparse_indices, key=selection_kv_cache,
         block_table=selection_kv_block_table, layout_kv='PA_BSND')
                             │
                             ▼
                        注意力输出
```


单算子调用流程
```text
┌─ Python ────────────────────────────────────────────────────────────────────┐
│ torch.ops.custom.npu_avsg_match(**)                                         │
│    schema: ops_def_registration.cpp:19 # 在pytorch custom中成功申明这个算子  │                           
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ PyTorch dispatch (PrivateUse1 = NPU)
                                ▼
┌─ C++ torch 扩展 ─────────────────────────────────────────────────────────────┐
│ npu_avsg_match.cpp:105  TORCH_LIBRARY_IMPL(custom, PrivateUse1)               │
│   └─► :42  npu_avsg_match_npu(...)                                            │
│         ├─ :49  construct_avsg_match_output_tensor()   // 创建3个空Tensor      │
│         └─ :51  EXEC_NPU_CMD_V1(aclnnAvsgMatch, ...)  ---进入宏                │
│   ops_common.h:956  宏展开：完成一次算子下发                                    │
│    :958-959 GetOpApiFuncAddr("aclnnAvsgMatchGetWorkspaceSize"/"aclnnAvsgMatch")│
│    :988      ConvertTypes(...)          // at::Tensor → aclTensor*           │
│    :989-991  call(GetWorkspaceSize)     // 第 1 段                           │
│    :992-1000 申请 workspace                                                  │
│    :1015     OpCommand::RunOpApiV2(#aclnn_api, acl_call)                     │
│    :1005-1006 acl_call 内 opApiFunc(...)  // 第 2 段：真正下发                │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ dlsym 动态调用
                                ▼
┌─ aclnn API ──────────────────────────────────────────────────────────────────┐
│ aclnn_avsg_match.cpp:49  aclnnAvsgMatchGetWorkspaceSize(...)  # 只构图，不计算│
│   ├─► :82  l0op::AvsgMatch(...)   //把算子"搭"进执行器                        │
│   └─► :90-95 l0op::ViewCopy ×3      // 把内部临时输出拷到调用方给的输出 tensor │
│ aclnn_avsg_match.cpp:103 aclnnAvsgMatch(...)                                 │
│   └─► :107 CommonOpExecutorRun(workspace, size, executor, stream)            │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ 构图 + 入队
                                ▼
┌─ l0op 构图 ──────────────────────────────────────────────────────────────────┐
│ avsg_match.cpp:57  l0op::AvsgMatch(...)   l0op 层把算子"画进图               │
│   ├─ :73-78  WrapViewTensor ×6            // 保留 view/stride                 │
│   ├─ :103    INFER_SHAPE(AvsgMatch, ...)  // ──► proto 形状推导               │
│   └─ :118    ADD_TO_LAUNCHER_LIST_AICORE(AvsgMatch, ...) // ──►              │
│          把算子加入 AICore 启动队列，并触发 tiling                            │
└───────────────────────────────┬─────────────────────────────────────────────┘
              ┌─────────────────┴──────────────────┐
              ▼                                    ▼
┌─ host: InferShape ─────────────┐   ┌─ host: Tiling ──────────────────────────┐
│ avsg_match_proto.cpp:74         │   │ avsg_match_tiling.cpp:333 得到切分数据和核数│
│   IMPL_OP_INFERSHAPE(AvsgMatch) │   │   Tiling4AvsgMatch → RunTiling           │
│   :32 InferShape4AvsgMatch      │   │   :269 DoOpTiling  (按 batch 分核)        │
│   :66 InferDtype4AvsgMatch      │   │   :300 PostTiling  (SaveToBuffer)         │
└─────────────────────────────────┘   │ :344 IMPL_OP_OPTILING(AvsgMatch)         │
                                       └──────────────────┬──────────────────────┘
                                                          │ SetBlockDim / tiling data
                                                          ▼
┌─ kernel (AscendC, AIV only) ─────────────────────────────────────────────────┐
│ op_kernel/avsg_match.cpp:18  extern "C" __global__ __aicore__ avsg_match(...)  │
│   ├─ :25 if (g_coreType == AIC) return;                                        │
│   ├─ :30 GET_TILING_DATA(tilingData, tiling)                                   │
│   └─ :32 AvsgMatchSplitBsReuseVec op; :36 op.Process()                         │
│            ▼  avsg_match_split_bs_reuse_vec.h                                 │
│        :136 Process → :942 StageOne                                           │
│            ├─ :339 CopyInBlockStatus          (MTE2)                           │
│            ├─ :656 DecrementRecordCounters    (PIPE_V)                         │
│            ├─ :603 RefreshMatchStatus         (命中刷新)                        │
│            ├─ :631 ProbeHashTable             (双哈希探测)                      │
│            ├─ :572 ProcessMissMaskAndUpdateMatchTopkId (判 hit/miss)           │
│            ├─ :774 CalEmptyIdx                (池满淘汰找空槽)                  │
│            ├─ :872 ProcessMisMatchTopkId      (更新哈希表 + 算 mapping)         │
│            └─ :1039-1083 CopyOut*             (MTE3 写回)                       │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                ▼
┌─ 硬件指令 ───────────────────────────────────────────────────────────────────┐
│ PIPE_V:  ShiftLeft/Right · And/Or/Not · Duplicate · Muls/Adds/Sub/Add ·        │
│          Maxs/Mins · Compare/CompareScalar · Select · Gather/GatherMask ·      │
│          Scatter · CreateVecIndex · ArithProgression                          │
│ DMA  :  DataCopyPad (MTE2: GM→UB, MTE3: UB→GM)                                │
│ 同步 :  SetFlag/WaitFlag (V_MTE2/MTE2_V/V_MTE3/MTE3_V/V_S/S_V) · PipeBarrier   │
└───────────────────────────────────────────────────────────────────────────────┘
```
