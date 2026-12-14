# 训练基础与算子
## 算子基础知识：MTE2/MTE3/Vector/Cube/Scalar耗时表示

| 单元 | 全称 | 功能 | 主要职责 |
| --- | --- | --- | --- |
| MTE2 | Memory Transfer Engine 2 | 数据搬入流水（GM->UB）| GM/DDR/L2 -> L1/L0A/L0B/UB(从片外存储搬到片上) |
| MTE3 | Memory Transfer Engine 3 | 数据搬出/写回流水（UB->GM） | UB -> GM/DDR/L2/L1、L1 -> GM/DDR/L2（从片上写回片外） |
| Vector | Vector Unit | 向量计算单元 | 在UB上进行向量运算（加减乘除，激活函数等） |
| Cube | Cube Unit | 矩阵计算单元 | 执行矩阵乘累加（MAC）,Matmul/GEMM/Conv等矩阵算子的计算主体 |
| Scalar | Scalar Unit | 标量/控制单元 | 地址计算，循环控制，分支判断，事件同步，寄存器配置，参数传递 |

![cache_hiarch](images/cache_hiarch.png)
> GM 带宽约1.6-1.8TB/s; UB片上带宽约5.2TB/s
> L2 Cache由硬件自动管理；UB是Vector计算的输入/输出区；L0A/L0B/L0C供Cube使用
## 流水先架构与数据流向
基本执行流程

## TileLang调研
Tilelang是一种面向AI算子（operator/kernel）开发的领域特定语言（DSL）及配套编译器。用 python 语法写程序，底层基于Apache TVM编译基础设施，最终生成可在NVidia，AMD，apple多个加速芯片上运行高性能kernel

# 模型结构与组件
目前模型每一层计算逻辑如{@fig:layer_proc}所示，RMSE是一个数值稳定器，ROPE是一个未知信息注入器
![layer_proc](images/layer_proc.png){#fig:layer_proc}
> RMSE 详见：
> ROPE 详见：

DSV4.1 的位置编码目前是1M, 但他是通过64K进过Yarn倍频（16倍）获得的
> Yarn倍频：Yet another RoPE extension 是ROPE的上下文窗口扩展方法，它是jiangROPE中低频维度的频率除以s，等效把波长拉长s
> **RoPE为什么需要扩展：**
> 
## DSA概述

# 分布式并行、通信与推理优化

# 强化学习训练：原理与算法

