
**offload :** 本质就是“把 HBM 里放不下/暂时不用的东西挪到更大更慢的介质上，需要时再搬回来”——被挪的对象可以是 KV Cache（推理时的 attention 状态），也可以是 模型权重 / 优化器状态 / 激活值（训练或大模型加载时的参数与中间结果），甚至可以泛指 GPU 显存到 CPU 内存、NVMe、远端存储的任何一次下沉动作。
**KV Cache 池化:**，指的是把这些缓存从单张 GPU 的显存中，统一管理并下沉到更大、更廉价的存储层级——例如集群共享内存、主机内存，或 NVMe 磁盘，形成一个可被多实例、多请求复用的“缓存池”。它要解决的核心问题是：显存容量有限且昂贵，而长上下文、高并发会让 KV Cache 迅速膨胀，池化让缓存突破单卡显存的物理上限。

# Prefill KV Cache offload
与prefix配合使用，根据kv cache 缓存在哪，可以继续分为 prefix caching offload CPU 和 分布式 KV Cache/KV pool 的弹性特性 

# Decode KV Cache offload