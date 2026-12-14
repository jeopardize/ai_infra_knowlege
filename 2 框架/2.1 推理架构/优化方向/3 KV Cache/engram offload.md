deepseek v4.1 针对kv cache进行了优化，增加了一个维度的特征Engram（n-gram特征引擎），将传统基于token的建模粒度扩展到1-gram 到4-gram的词级组合特征
> DSv4.1 中，engram权重高达196G

# engram offload卸载方案总结

| 方案 | 存储位置 | 多机支持 | 多P多D共享 | 获取流程 | 主要硬件引擎 |
| --- | --- | --- | --- | --- | --- |
| SGLang 方案1 | HBM | 是 | 否 | AllGather+Gather+AllReduce | MTE（算子）+UDMA |
| SGLang 方案2 | 本机DRAM  | 否 | 否 | 1次H2D拷贝 | MTE（算子）|
| MemFabric单机  | 本机DRAM | 否 | 否 | 1次H2D拷贝（GVA加速） | MTE（算子）|
|   |   |   |   |   |   |
|   |   |   |   |   |   |