# AI计算体系
## AI 三大范式
强化学习，监督学习，无监督学习

## 主流的网络模型结构
- 全连接 Fully connected layer（FFN，MLP）
- 卷积层 Concolutional Layer
- 循环网络Recurrent Layer（LSTM，RNN）
- 注意力机制Attention Layer

## 量化压缩 & 网络剪枝
- 网络剪枝研究模型权重中的冗余，并尝试删除/修剪冗余和非关键的权重
- 模型量化是指通过减少权重表示或激活所需的比特数来压缩模型

低比特量化特征
- 参数压缩
- 提升速度
- 降低内存
- 功耗降低
- 提升芯片面积

研究热点：
- 感知量化训练 Quantization Training
- 减少计算比特位
- 非线性量化
- 减少权重计算

## 大模型分布式并行

Data parallelism
Distribution Data Parallel, DDP
Fully sharded Data Parallel, FSDP
Megatron-LM 语言大模型：在device数量不同的情况下，分出更多的pipelin stage，以更多的通信量，换取空泡比率降低

# 关键指标
## 算力单位
- OPS
- MACs
- FLOPs
-
## 指标
- Accuracy
- 吞吐量 Throughput
- 时延 Latency
- 能耗 Energy
- 系统价格
- 易用性 Flexibility
> AI 加速器：提升吞吐，降低时延，