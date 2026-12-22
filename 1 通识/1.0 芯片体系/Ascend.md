# Ascend

华为的晟腾950 采用的是 达芬奇架构，把算向量（vector）和算矩阵（cube）的拆成两种核，矩阵乘核向量运算的比例，在不同模型，不同层上差别很大，拆开后可以自行配比两个目前是cube:vector = 1:2
![Ascend_core](images/Ascend_core.png)


## 计算单元（AI Core）
- 矩阵计算单元（Cube unit）：目前cube 单元是16 * 16 * 16, 通常矩阵乘中两矩阵很大，因此数据是分块Tiling 送入cube中
- 向量计算单元（Vector unit）：负责向量运算，算力低于cube，灵活度高，vector所有计算源数据以及目标数据都会存储在unified buffer，并按32Byte对齐
- 标量计算单元（Scalar unit）：负责各类型标量数据运算和程序流程控制，算力最低，功能上类比小核CPU，完成整个程序循环控制，分支判断，Cube/Vector等指令地址和参数计算等
- 计算单元（Accumulator）：把当前矩阵乘结果与上一次计算中间结果相加
![AIcore_arch](images/AIcore_arch.png){#fig:AIcore_arch}
> 输出缓冲区是unified buffer

cube 和 vector 核的对齐
两种核中间的数据同步，是晟腾卡必须要思考的核心问题

![two_core](images/two_core.png)

## 存储系统
AI core片上存储单元和相应数据通路构成存储系统，AI Core采用大容量片上缓冲区设计，通过增大片上缓存数据量来减少数据从片外搬运到AI Core中的频次
晟腾的缓存hbm 需要 程序员自行管理,需要在代码中显示说明，继续看{@fig:AIcore_arch}
- 输入缓冲区：用于暂存需频繁复用数据，不需要每次都通过总线接口到AI Core外部读取
- 输出缓冲区：用来存放神经网络中每层计算中间结果，从而在进入下一层计算时方便获取数据；相比BUS读取数据带宽低，延迟大
- 寄存器资源主要是标量计算单元在使用
- 数据通路：达芬奇数据通路特点是多进单出，考虑到神经网络计算，输入数据种类多且数量大，可通过并行输入来提高数据流入效率,数据通路看{@fig:transfer}
![transfer](images/transfer.png){#fig:transfer}

## 控制单元
计算过程提供指令控制，负责AI Core运行,主要组成部分为系统控制模块，指令缓存，标量指令处理队列，指令发射模块，矩阵运算队列，向量运算队列，存储转换队列，时间同步模块，如{@fig:AIcore_arch}所示
- 系统控制模块：AI Core最小任务计算粒度


# 昇腾产品
分为训练和推理
| 列1 | 列2 |
| --- | --- |
|   |   |
|   |   |