
# 名词解释
**deepseek950DT-PC16—UBL128：** ds在华为的定制机型，产品线名称为950 SuperPod Flex； 
- 950DT: 芯片是950DT
- PC16：单节点架构，Partially Connect，与传统Full Mesh对应
- UBL128：超节点域，UB Link，即8台PC16通过UB互联，组成128卡超节点互联 （一个机柜 = 左64卡 + UB 互连 + 右64卡）

# PC16的设计思路

主要针对deepseekv4.1 进行定制化优化，deepseekv4.1 Flash的关键技术：
1. CED + CSA2压缩KVCache : 部分层保留 + 精度量化 + token 压缩
模型中仅有40层模型中仅有4层保留KV Cache，另外的KV Cache采用FP4精度量化，而token采用2:1压缩，大幅缩减KVCache，使得V4.1Flash单token的仅为Pro的1/4；这也使得层间Cache需要大量传输，对超节点域内Su的通信带宽有要求


2. KVCache通信优化：前缀缓存直通SSD，PD通信高带宽
- prefix cache的前缀缓存Block KVCache无需经过内存转发，直接落到3FS推理系统的SSD里，推理时再读取上来
- Prefill 和Decode之间通信需要高带宽，8卡NPU有400Gbps的通信带宽

3. SWA有界回放减少KV存储 ：SWA未命中时仅回放128个token；降低对于内存的要求
4. 训练与推理集群统一管理
5. Wide-EP提升单卡吞吐 ：Decode按EP64-128实现最优切分
6. 不同平面采用相同通信协议

