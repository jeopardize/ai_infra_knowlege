# 基础知识

灵衢定义为面向超节点（SuperPoD） 的统一互联协议，旨在将 I/O、内存访问、异构计算单元（CPU/NPU/GPU等）之间的通信融合到同一技术体系中，实现高性能、高协同、高弹性的计算基础设施。

![lingqu_deploy](images/lingqu_deploy.png)

## UBPU (UB Processing Unit) —— 灵衢处理单元

这是构成超节点的基本“积木”，可以是任何支持灵衢协议栈的设备。图中列举了多种类型：

- UBPU(CPU): 通用处理器，包含通用核心、缓存、NoC（片上网络）、UB Controller 和 UMMU。
- UBPU(NPU): AI专用处理器，包含AI核心、HBM（高带宽内存）、NoC、UB Controller 和 UMMU。
- UBPU(SSU): 可扩展存储单元，包含存储处理器、缓存、NoC、UB Controller 和 UMMU。
- UBPU(GPU): 图形处理器，包含图形核心、NoC、UB Controller 和 UMMU。
- UBPU(Memory): 专门的内存单元，包含协处理器、内存、UB Controller 和 UMMU。
- UBPU(DPU): 数据处理器，包含处理器、内存、X-engines（如加密、压缩等加速引擎）、NoC、UB Controller 和 UMMU。
- UBPU(Switch): 交换机单元，包含领域特定处理器、NoC、UB Controller 和 UMMU。
- UBPU(Others): 其他类型的处理单元，表示该架构的开放性和可扩展性。
所有这些不同功能的硬件单元，在灵衢架构下都被视为平等的“处理单元”，它们内部都集成了 UB Controller 和 UMMU 这两个核心组件，从而能够无缝接入灵衢网络。

## HIXL 
昇腾高性能传输后端，支持多种高速传输协议，按拓扑动态匹配最优链路

超节点内： 低时延直连 UB-CTP 
跨超节点：UBoE 和 UB-RTP

| 接口介绍 | 功能 |
| --- | --- |
| Initialize | 初始化HIXL |
| Finalize | 释放HIXL |
| RegisterMem | 注册内存用于后续传输 |
| DeRegisterMem | 解注册内存 |
| Connect | 与远端建链 |
| Disconnect | 与远端断链 |
| TransferSync | 同步数据传输 |
| TransferAsync | 异步数据传输 |
| GetTransferStatus | 查询异步请求状态 |
| SendNotify | 发送通知 |
| GetNotifies | 获取并清空已收到通知 |

