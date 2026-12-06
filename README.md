# CMU 10-414 / 10-714：Deep Learning Systems（Fall 2026 中文双版本）

基于 CMU 2026 秋季最新一届 [Deep Learning Systems](https://dlsyscourse.org/)（主讲：Tim Dettmers & Tianqi Chen）构建的中文双版本学习站。全站严格逐讲展开全部 **24 节独立课程（L01–L23, L25）** 与 **5 套官方 `needle` 框架作业源码（HW0–HW4）**，双版本共 60 页，保留关键原版讲义图示、现场实现 Notebook 完整代码与 C++/CUDA NDArray 后端剖析。

## 在线阅读

- 交互精学版：https://seanium.github.io/cmu-dlsys-2026-cn/guide/
- 讲义精译版：https://seanium.github.io/cmu-dlsys-2026-cn/

## 课程模块（30 节 / 双版本共 60 页）

- **模块 I（L01–L09）**：Softmax 回归、手写反向传播、反向模式自动微分（AD）、优化与初始化、神经网络库抽象、归一化与 Dropout 及 2 节现场代码实现
- **模块 II（L10–L14）**：线性代数硬件加速（Cache/SIMD/Tiling）、卷积与 Im2col、GPU 架构与 CUDA 并行、NDArray Stride 视图及卷积实现
- **模块 III（L15–L25）**：RNN/LSTM、Transformer 与自回归语言模型、大模型分布式训练、生成模型（GAN/Diffusion）、LoRA 微调定制与模型编译部署
- **模块 IV（HW0–HW4）**：5 套官方 `dlsyscourse/hw0..hw4` `needle` 源码作业逐题精解（C++ 扩展、Autograd 引擎、`nn`/`optim`、C++/CUDA NDArray、ResNet9/LSTM）

## 本地构建

```bash
npm install
npm run build
```
