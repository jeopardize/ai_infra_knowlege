# GPU架构

gpu/cuda 关系

![gpu内部结构](images/gpu_arch.png)

## Gpu内部结构

![gpu内部结构](images/image-20260315112329303-3545024.png)

其中SM是执行响亮运算的地方，所有KV，Q/K/V的矩阵计算都在这里

<u>**关键概念**：</u>

DMA（直接内存访问）：CPU不需要亲自搬运数据，发出指令让硬件自动完成数据在磁盘，主内存，GPU之间的搬运；cpu可以去干别的事情

HBM（高带宽内存）：GPU显存的3D堆叠技术，本质是把多块内存芯片叠成正方体，<font color='red'>增大了GPU核心的接触面积</font>，从而大幅提升传输带宽。H100可达800GB/s(显存带宽)

CPC（图形处理集群）：本身不做运算，他是一个组织管理单元，把一批SM打包在一起统一调度

L2缓存 在GPU推理中扮演一个中转站的角色。充当显存和所有SM之间的共享缓冲区

​	eg：当某个SM需要模型参数时候，会先看L2缓存里是否有，有的话直接拿<font color ='red'>（缓存命中）</font>，比从显存中读快得多。如果没有，才会从显存中把数据搬进L2，<font color='red'>同时存一份</font>

cuda 和 算子什么关系？
CUDA：是 NVIDIA 推出的并行计算平台+编程模型，提供 GPU 的底层计算能力，用来编写 GPU 程序，调度 GPU 线程、内存、执行计算。
算子（Operator）：深度学习里的算子，是完成一个具体计算操作的单元，比如卷积、矩阵乘法、ReLU、Softmax 等，是算法层面的概念。
两者的联系
算子需要 CUDA 来实现硬件加速：很多深度学习算子（卷积、矩阵乘）会写 CUDA kernel，把算子计算放到 GPU 上并行执行，利用 GPU 大量 CUDA Core 加速运算。
CUDA 是算子的底层实现工具：算子是一个逻辑计算功能；CUDA 是把这个算子逻辑映射到 GPU 硬件上运行的手段。
举例：PyTorch 的 torch.nn.Conv2d 卷积算子，底层可以调用 CUDA 编写的卷积 kernel，在 GPU 上跑；如果不用 CUDA，算子只能在 CPU 上串行执行。




## SM & warp
> warp详细讲解文档： https://www.cnblogs.com/1024incn/p/4541313.html

0

书写算子本质上是在写核函数，触发一次，会有n个线程进入进行运行：
1. 核函数 = 很多线程 会同时 跑同一个函数，add(block_num, block_thread), 调用需要说明线程个数（block_thread <= 2048)，block个数
> - block对应的就是一个sm，内部线程使用同一个共享内存L1，线程之间会互相等待，但是不同块之间的线程不会等待；
2. 线程编号：$i = 快号 * 每块线程数 + 块内编号$
> - 最后一块通常线程跑不满，所以需要加判断他位于数组内，才会执行
3. 32 个一组：warp，warp内的线程走同一条路，读相邻的地址
4. 
```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i<n){ 
c[i] = a[i] + b[i]
}
```



## Tensor Core

## HBM/cache




# 算子题目
## Reduce 求和
reduce(lambda x,y:x+y, [1,2,3,4,5]), 对这个数组进行加合

按顺序改，每改一版都跑一次 profile：
1. 单线程串行
```cpp
__global__ void reduce_v0(const int* in, int* out, int n) {
    // 只让 0 号线程干活，其余核心全在等
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int sum = 0;
        for (int i = 0; i < n; ++i) sum += in[i];
        out[0] = sum;
    }
}
```
2. 全局原子加，也就是与他临近的那个元素相加
```cpp
__global__ void reduce_v1(const int* in, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, in[i]);   // 千万线程在显存前排队
}
// <<<GRID, BLOCK>>>；调用前 cudaMemset(out, 0, sizeof(int))
```
3. 共享内存树形归约
```cpp
__global__ void reduce_v2(const int* in, int* out, int n) {
    __shared__ int s[BLOCK];
    int tid = threadIdx.x, i = blockIdx.x * BLOCK + tid; // 找到这一块sm的起始位置
    s[tid] = (i < n) ? in[i] : 0;
    __syncthreads();

    for (unsigned int s2 = 1; s2 < BLOCK; s2 *= 2) {   // 8 轮：1,2,4,...,128
        if (tid % (2 * s2) == 0)
            s[tid] += s[tid + s2];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];   // 每块只写回 1 个数
}
```

4. 让干活的线程相邻
```cpp
__global__ void reduce_v3(const int* in, int* out, int n) {
    __shared__ int s[BLOCK];
    int tid = threadIdx.x, i = blockIdx.x * BLOCK + tid;
    s[tid] = (i < n) ? in[i] : 0;
    __syncthreads();

    // 关键：倒数第二个参数由 tid%(2s) 换成连续区间
    for (unsigned int s2 = BLOCK / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) s[tid] += s[tid + s2];   // 前一半连续线程干活
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}
```
5. 避免共享内存 bank conflict（改索引映射）
```cpp
__global__ void reduce_v4(const int* in, int* out, int n) {
    __shared__ int s[BLOCK];
    int tid = threadIdx.x, i = blockIdx.x * BLOCK + tid;
    s[tid] = (i < n) ? in[i] : 0;
    __syncthreads();

    // 把“相邻”改成“交错”，同 warp 每次读落在不同 bank
    for (unsigned int s2 = BLOCK / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) s[tid] += s[tid + s2];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}
```
6. 读显存时先在寄存器里加一次（减少流量）
```cpp
__global__ void reduce_v5(const int* in, int* out, int n) {
    __shared__ int s[BLOCK];
    int tid = threadIdx.x;
    int i   = blockIdx.x * (BLOCK * 2) + tid;   // 每个块吃 2*BLOCK 个
    int acc = 0;
    if (i     < n) acc += in[i];
    if (i + BLOCK < n) acc += in[i + BLOCK];    // 进共享内存前先加好
    s[tid] = acc;
    __syncthreads();

    for (unsigned int s2 = BLOCK / 2; s2 > 0; s2 >>= 1) {
        if (tid < s2) s[tid] += s[tid + s2];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}
// 注意：grid 大小改成 (N + BLOCK*2 - 1) / (BLOCK*2)
```
7. 最后一 warp 用 shuffle，寄存器直传（去同步）
```cpp
__device__ void warp_reduce(volatile int* s, int tid) {
    if (tid < 32) {                 // 只剩 32 个，不再需要 __syncthreads
        int v = s[tid];
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) s[0] = v;
    }
}

__global__ void reduce_v6(const int* in, int* out, int n) {
    __shared__ int s[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * (BLOCK * 2) + tid;
    int acc = 0;
    if (i < n) acc += in[i];
    if (i + BLOCK < n) acc += in[i + BLOCK];
    s[tid] = acc;
    __syncthreads();

    for (unsigned int s2 = BLOCK / 2; s2 > 32; s2 >>= 1) {  // 停到 32 为止
        if (tid < s2) s[tid] += s[tid + s2];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];   // 末段走 warp_reduce
}
```
8. 完全展开 + 每线程多元素（grid-stride）
```cpp
template <unsigned int BLOCK2>
__global__ void reduce_v7(const int* in, int* out, int n) {
    __shared__ int s[BLOCK2];
    int tid = threadIdx.x, bid = blockIdx.x;
    int acc = 0;
    // 网格跨步：每个线程在进块前把多个元素先加好
    for (int i = bid * (BLOCK2 * 2) + tid; i < n; i += gridDim.x * BLOCK2 * 2) {
        acc += in[i];
        if (i + BLOCK2 < n) acc += in[i + BLOCK2];
    }
    s[tid] = acc;
    __syncthreads();

    if (BLOCK2 >= 512) { if (tid < 256) s[tid] += s[tid + 256]; __syncthreads(); }
    if (BLOCK2 >= 256) { if (tid < 128) s[tid] += s[tid + 128]; __syncthreads(); }
    if (BLOCK2 >= 128) { if (tid <  64) s[tid] += s[tid +  64]; __syncthreads(); }
    if (tid < 32) {
        int v = s[tid];
        if (BLOCK2 >=  64) v += __shfl_down_sync(0xffffffff, v, 32);
        v += __shfl_down_sync(0xffffffff, v, 16);
        v += __shfl_down_sync(0xffffffff, v,  8);
        v += __shfl_down_sync(0xffffffff, v,  4);
        v += __shfl_down_sync(0xffffffff, v,  2);
        v += __shfl_down_sync(0xffffffff, v,  1);
        if (tid == 0) out[bid] = v;
    }
}
// 启动：reduce_v7<256><<<GRID2, 256>>>(in, out, N);
```



# 性能优化

## 性能分析方法

基线至少记录四类信息：
- 工作负载：形状，Batcxh、精度、布局和 输入分布
- 实现环境包括GPU、软件版本和编译选项
- 测量边界：是否包含数据传输，初始化与排队
- 结果说明允许的数值误差



## Memory bandwidth



