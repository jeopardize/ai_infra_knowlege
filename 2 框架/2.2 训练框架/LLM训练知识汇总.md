# 训练基础与算子
## 算子基础知识：MTE2/MTE3/Vector/Cube/Scalar耗时表示

| 单元 | 全称 | 功能 | 主要职责 |
| --- | --- | --- | --- |
| MTE2 | Memory Transfer Engine 2 | 数据搬入流水（GM->UB）| GM/DDR/L2 -> L1/L0A/L0B/UB(从片外存储搬到片上) |
| MTE3 | Memory Transfer Engine 3 | 数据搬出/写回流水（UB->GM） | UB -> GM/DDR/L2/L1、L1 -> GM/DDR/L2（从片上写回片外） |
| Vector | Vector Unit | 向量计算单元 | 在UB上进行向量运算（加减乘除，激活函数等） |
| Cube | Cube Unit | 矩阵计算单元 | 执行矩阵乘累加（MAC）,Matmul/GEMM/Conv等矩阵算子的计算主体 |
| Scalar | Scalar Unit | 标量/控制单元 | 地址计算，循环控制，分支判断，事件同步，寄存器配置，参数传递 |


# 模型结构与组件

# 分布式并行、通信与推理优化

# 强化学习训练：原理与算法

