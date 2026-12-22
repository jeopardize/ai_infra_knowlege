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


| 产品 | 特性 |
| --- | --- |
| **训练产品** | |
| 昇腾 910（2019） | 昇腾首款全栈 AI 训练芯片，7nm 工艺；FP16 算力 256 TFLOPS、INT8 512 TOPS，32GB HBM；用于 Atlas 800 训练服务器、Atlas 300T 训练卡。 |
| 昇腾 910B（2023） | 910 的升级版，算力与显存容量提升、能效优化；训练主力芯片，支撑 Atlas 800T A2 训练服务器与 Atlas 900 A2 PoD 集群。 |
| 昇腾 910C（2024–2025） | 双 Die 封装，综合算力约为 910B 的 2 倍，HBM 容量与互连带宽进一步提升；用于 CloudMatrix 384 超节点及大规模训练集群。 |
| 昇腾 950DT | 950 系列面向训练与推理 Decode 的型号；采用自研 HBM HiZQ 2.0，144GB 显存、约 4TB/s 带宽；算力、互联与编程能力（含 SIMT）升级，配套 Atlas 950 SuperPoD。 |
| **推理产品** | |
| 昇腾 950PR| 950 系列面向推理 Prefill 与推荐业务的型号；采用自研 HBM HiBL 1.0，强调高性价比；支持 FP8 等低精度推理，主打推理成本与能效。 |