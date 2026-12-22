# Ascend

华为的晟腾950 采用的是 达芬奇架构，把算向量（vector）和算矩阵（cube）的拆成两种核，矩阵乘核向量运算的比例，在不同模型，不同层上差别很大，拆开后可以自行配比两个目前是cube:vector = 1:2
![Ascend_core](images/Ascend_core.png)


## 计算单元（AI Core）
- 矩阵计算单元（Cube unit）：目前cube 单元是16 * 16 * 16, 通常矩阵乘中两矩阵很大，因此数据是分块Tiling 送入cube中
- 向量计算单元（Vector unit）：负责向量运算，算力低于cube，灵活度高，vector所有计算源数据以及目标数据都会存储在unified buffer，并按32Byte对齐
- 标量计算单元（Scalar unit）：负责各类型标量数据运算和程序流程控制，算力最低，功能上类比小核CPU，完成整个程序循环控制，分支判断，Cube/Vector等指令地址和参数计算等
- 计算单元（Accumulator）：把当前矩阵乘结果与上一次计算中间结果相加

cube 和 vector 核的对齐
两种核中间的数据同步，是晟腾卡必须要思考的核心问题

![two_core](images/two_core.png)

## 存储系统
AI core片上存储单元和相应数据通路构成存储系统
晟腾的缓存hbm 需要 程序员自行管理,需要在代码中显示说明
![Ascend_HBM](images/Ascend_HBM.png)

MTE，专门的搬运部件，一次可以实现搬运和计算重叠起来

## 控制单元
计算过程提供指令控制，负责AI Core运行


# 超节点
