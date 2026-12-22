# torch

PyTorch 提供现成的高层算子

```text
pytorch/
├── torch/                  # Python 前端 + C++ 绑定的核心
│   ├── csrc/               #   C++ 源码（Python 绑定、autograd、jit 等）
│   ├── _dynamo/            #   torch.compile 的 Dynamo 追踪器
│   ├── _inductor/          #   Inductor 编译后端（Triton/C++ 代码生成）
│   ├── _functorch/         #   vmap/grad/compose 函数式变换
│   ├── _subclasses/        #   Tensor 子类机制（FakeTensor 等）
│   ├── _export/            #   torch.export 导出
│   ├── autograd/           #   Python 层自动求导
│   ├── nn/                 #   神经网络模块
│   ├── optim/              #   优化器
│   ├── distributed/        #   分布式训练（c10d、DDP、FSDP、RPC）
│   ├── cuda/ mps/ xpu/ mtia/#  各设备后端 Python API
│   ├── jit/ fx/            #   TorchScript 与 FX 图
│   ├── nn/  fft/ linalg/ sparse/ nested/ quantization/ ao/ ...
│   └── backends/           #   mkldnn、onnx、openmp 等
├── aten/                   # ATen 张量库（C++ 算子核心）
│   └── src/Aten/           #   native 算子、dispatch、core/cpu/cuda 实现
├── c10/                    # 核心抽象层（TensorImpl、Storage、调度器、宏）
├── caffe2/                 # 遗留 Caffe2 核心（现仅存少量序列化/核心部分）
├── functorch/             # functorch 顶层 API（转发到 torch._functorch）
├── test/                   # 全部测试（test_*.py、cpp/、distributed/、inductor/、jit/…）
├── torchgen/               # 代码生成器（解析 native_functions.yaml → 算子注册）
├── docs/                   # Sphinx 文档（source/ 为 rst/md 源）
├── cmake/                  # CMake 构建模块
├── scripts/                # CI/构建辅助脚本
├── tools/                  # codegen 模板、lint 配置
├── .ci/ .github/           # CI 配置、workflows、docker 镜像定义
├── third_party/            # 外部依赖（fbgemm、cutlass、eigen、FP16…）
├── benchmarks/             # 性能基准测试
├── android/ ios/（在 .github 内）# 移动端构建支持
├── mypy_plugins/           # mypy 类型插件
└── setup.py CMakeLists.txt # 构建入口
```
# 常用


```python
torch.cuda.se›t_device(0)   

```
