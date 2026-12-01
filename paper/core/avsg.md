# avsg

> AVSG: ACCELERATED VECTORIZED SPARSE GATHER
FOR EFFICIENT KV CACHE OFFLOAD IN SPARSEATTENTION LLM SERVING

each request contributes Nq = Nmtp + 1 tokens.：每一轮生成请求，需要校验的 token 总数 = MTP 预猜 token 数 + 主模型原生预测的 1 个 token

