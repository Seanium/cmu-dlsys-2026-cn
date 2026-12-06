本页面为 **CMU 10-414 / 10-714：Deep Learning Systems（Fall 2026，主讲：Tim Dettmers & Tianqi Chen）** 的**交互精学版**总览。相比逐页对照原版幻灯片的[讲义精译版](../index.html)，精学版面向希望真正打通 **数学梯度流 × 框架计算图 × 底层内存与硬件并行** 的学习者，在零遗漏覆盖全部 24 讲与 5 套源码作业的基础上，着重展开关键推导、硬件微架构图解、工程陷阱分析与可交互式实验。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">支柱 I · 反向模式自动微分</div>
    <p>从手写两层 MLP 矩阵链式法则出发，抽象出 DAG 计算图、VJP 伴随量累加与支持高阶导的 Needle Autograd 引擎（L01–L05 / HW0–HW1）。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">支柱 II · 神经网络模块化抽象</div>
    <p>拆解参数初始化方差守恒、BatchNorm/LayerNorm 统计量分离、Adam 优化器与 <code>Module</code> 递归参数管理体系（L06–L09 / HW2）。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">支柱 III · CPU/CUDA 硬件加速</div>
    <p>直面访存墙：掌握 Stride 零拷贝视图、Cache/Register Tiling GEMM、CUDA Shared Memory 协作分块与 Im2col 卷积降维（L10–L14 / HW3–HW4）。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">支柱 IV · 序列、大模型与部署</div>
    <p>贯通 RNN/LSTM、Transformer 与 KV Cache、激活检查点与 3D 并行、生成模型、LoRA/QLoRA 微调及图编译推理引擎（L15–L25）。</p>
  </div>
</div>

## 为什么必须从零手写 Needle？系统视角的核心矛盾

只停留在调用 `torch.nn` API 的层面，往往难以诊断训练中的显存爆炸、算子访存瓶颈或自定义层数值不稳定。现代深度学习系统本质上是在同时求解四个相互制约的底层工程矛盾：

<div class="intuition-box" markdown="1">
<div class="box-label">核心系统瓶颈全景</div>

1. **表达灵活性 vs. 自动求导复杂度**：模型由任意嵌套的张量算子构成，参数量 $N$ 可达 $10^7\text{–}10^{11}$，但损失函数 $L \in \mathbb{R}$ 是标量。必须依赖**反向模式自动微分（Reverse-Mode AD）**，以单次反向遍历（开销仅为前向的常数倍）同时求得全部参数的梯度 $\nabla_\theta L$。
2. **零拷贝视图语义 vs. 连续物理访存**：`transpose`、`broadcast_to`、`reshape` 与切片操作应当仅修改元数据 `(shape, strides, offset)` 以实现 $O(1)$ 零拷贝；但底层 SIMD 向量化与 CUDA 合并访存（Coalesced Memory Access）要求数据连续排布，因此系统必须在逻辑视图与物理 `compact()` 之间精准划界。
3. **峰值算力 vs. 内存带宽墙（Memory Wall）**：现代 CPU/GPU 的浮点吞吐远超 DRAM 带宽。朴素三重循环矩阵乘的算术强度仅为 $O(1)\;\text{FLOP/Byte}$，执行时间完全受限于访存；必须借助 **Cache / Register / Shared Memory 分块（Tiling）** 提升数据复用率，将算术强度推升至 $O(b)$ 以触达算力屋顶。
4. **模型规模扩展 vs. 显存与推理延迟约束**：训练超大规模 Transformer 时，中间激活与优化器状态迅速撑爆单卡显存，催生了 Activation Checkpointing、混合精度、DP/PP/TP 并行与 LoRA/QLoRA；部署阶段则依赖图编译（TVM/Relax）、算子融合与低比特量化压榨端到端延迟。
</div>

## Needle 框架全栈架构与双向数据流

在整个 Fall 2026 学期的 5 套递进式作业（[HW0](hw0/)–[HW4](hw4/)）中，你将亲手把一个仅依赖 NumPy 的教学原型，逐步演进为拥有自研 **C++ / CUDA `NDArray` 后端**的完整深度学习框架 `needle`。下图标注了各层抽象边界以及前向计算（Forward）与反向伴随传播（Backward）在框架内的流向：

```text
   前向构图与执行 (Forward Pass)                         反向伴随传播 (Backward Pass)
   ==============================                        ==============================
                |                                                      ^
                v                                                      |  更新 Parameter.data
+--------------------------------------------------------------------------------------+
|  needle.nn / optim / init / data                           [L06–L09, L15–L18 | HW2,4]|
|    Module.parameters() 递归收集 Parameter ---> Optimizer.step() (SGD/Momentum/Adam)   |
|    Linear / Conv / BatchNorm1d / LayerNorm1d / Residual / Dropout / RNN / LSTM       |
+--------------------------------------------------------------------------------------+
                | 组装 TensorOp 计算图                                  ^ 写入 Tensor.grad
                v                                                      |
+--------------------------------------------------------------------------------------+
|  needle.autograd & ops (计算图与自动微分引擎)               [L04–L05 | HW1, HW4]       |
|    Tensor(Value) <--- op: TensorOp, inputs: List[Tensor], cached_data: NDArray       |
|    - 前向：op.compute(*input_arrays) -> 产生新 NDArray                                |
|    - 反向：DFS 拓扑序逆向遍历 -> op.gradient_as_tuple(out_grad, node) -> 多分支求和    |
+--------------------------------------------------------------------------------------+
                | 调用底层数组原语（屏蔽 CPU/GPU 差异）                  ^ 返回梯度 NDArray
                v                                                      |
+--------------------------------------------------------------------------------------+
|  needle.backend_ndarray.NDArray (多维视图抽象层)            [L13–L14 | HW3]            |
|    数据结构: (_device, _handle, _shape, _strides, _offset)                            |
|    寻址不变量: addr(i_0, ..., i_{d-1}) = offset + sum_{k=0}^{d-1} i_k * stride_k      |
|    - O(1) 零拷贝: permute / reshape / broadcast_to / slice / as_strided (Im2col)     |
|    - 物理重排:    compact() -> 将非连续 Stride 视图线性化为连续紧凑内存块               |
+--------------------------------------------------------------------------------------+
                | pybind11 C++/CUDA FFI 调用                           ^ 异步/同步返回句柄
                v                                                      |
+-----------------------------------------+   +----------------------------------------+
|  CPU Backend (ndarray_backend_cpu.cc)   |   |  GPU Backend (ndarray_backend_cuda.cu) |
|  [L10 | HW3]                            |   |  [L12 | HW3]                           |
|  - AlignedArray (256-byte 对齐)         |   |  - CudaArray (cudaMalloc/cudaMemcpy)   |
|  - MatmulTiled: L1/寄存器微核分块 + SIMD |   |  - Grid/Block/Thread + Warp 并行归约    |
|  - Compact / EwiseSetitem / ScalarOp    |   |  - Shared Memory 协作分块 + 线程粗化    |
+-----------------------------------------+   +----------------------------------------+
```

### 底层内存寻址公式与框架对比

`NDArray` 之所以能让 `transpose`、`broadcast_to` 和卷积的 `as_strided` 窗口提取在不复制任何字节的前提下完成，全靠一条统一的线性地址映射公式：

$$\text{addr}(i_0, i_1, \dots, i_{d-1}) = \text{offset} + \sum_{k=0}^{d-1} i_k \cdot \text{stride}_k$$

当张量处于标准行主序紧凑布局（`is_compact() == True`）时，满足 $\text{offset} = 0$ 且 $\text{stride}_k = \prod_{j=k+1}^{d-1} \text{shape}_j$（最内维 $\text{stride}_{d-1} = 1$）。若将某一维的 $\text{stride}_k$ 置为 $0$，即可实现零额外内存开销的 `broadcast_to` 广播语义。

<div class="compare-grid">
  <div class="compare-card">
    <h4>Needle（教学框架）的设计聚焦</h4>
    <p>代码总量精简到约 2000–3000 行核心实现，强制暴露每个抽象层的「第一性原理」：手写 DFS 拓扑排序、显式 <code>compact()</code> 边界、手写 C++ 寄存器微核与 CUDA Shared Memory Tiling，确保每一行梯度与每一次访存都完全透明。</p>
  </div>
  <div class="compare-card">
    <h4>与 PyTorch / JAX / TVM 的同源映射</h4>
    <p><code>Tensor</code> + <code>Op</code> 对应 PyTorch ATen/Autograd 的 <code>Node</code> 与 <code>Function</code>；<code>NDArray</code> 元数据模型直接对标 PyTorch <code>TensorImpl</code> 与 NumPy <code>PyArrayObject</code>；L19–L23 进一步衔接 Megatron 3D 并行与 TVM/Relax 编译栈。</p>
  </div>
</div>

## 交互实验室：反向模式自动微分（Reverse-Mode AD）初体验

在深入 [L04 自动微分](lec04/)、[L05 现场实现](lec05/) 与 [HW1 Autograd 引擎](hw1/) 之前，请先操作下方交互实验室，直观验证**计算图出现多分支汇聚（Fan-out）时，反向伴随量（Adjoint）如何沿各条路径求和累加**：

<div data-widget="dlsys-autograd-sim"></div>

<div class="formula-card" markdown="1">
<div class="box-label">实验对应的前向计算图与反向伴随量推导</div>

设输入节点 $v_1 = x_1,\; v_2 = x_2$，中间与输出节点定义为：

$$v_3 = v_1 \cdot v_2, \qquad v_4 = \ln(v_1 + 4), \qquad y = v_3 + v_4$$

按照反向拓扑序 $y \to (v_4, v_3) \to (v_2, v_1)$ 计算各节点的伴随量 $\bar{v}_i = \frac{\partial y}{\partial v_i}$：

1. **输出节点初始化**：$\bar{y} = 1$。
2. **向 $v_3, v_4$ 传播**：$\bar{v}_3 = \bar{y}\cdot\frac{\partial y}{\partial v_3} = 1$，$\bar{v}_4 = \bar{y}\cdot\frac{\partial y}{\partial v_4} = 1$。
3. **向 $v_2$ 传播**：仅有一条出边 $v_2 \to v_3$，故 $\bar{v}_2 = \bar{v}_3 \cdot \frac{\partial v_3}{\partial v_2} = v_1 = x_1$。
4. **向 $v_1$ 传播（双分支汇聚）**：节点 $v_1$ 同时流入 $v_3$ 与 $v_4$，必须累加两条路径的偏伴随量（Partial Adjoint）：
   $$\bar{v}_1 = \bar{v}_{1 \to 3} + \bar{v}_{1 \to 4} = \bar{v}_3 \frac{\partial v_3}{\partial v_1} + \bar{v}_4 \frac{\partial v_4}{\partial v_1} = x_2 + \frac{1}{x_1 + 4}$$
</div>

<div class="takeaway" markdown="1">
**HW1 高频 Bug 预警**：在实现 `compute_gradient_of_variables` 时，两个最常见的工程错误是：① 未按**逆拓扑序**遍历，导致某个节点在尚未收齐所有下游父节点的偏伴随量前就提前向其上游反向传播；② 在字典 `node_to_output_grads_list[node]` 中直接覆盖梯度而非追加列表并调用 `sum_node_list`，导致像上方 $v_1$ 一样的多分支节点丢失其余分支的梯度贡献。
</div>

## Fall 2026 全课程知识地图与学习路线（24 讲 + 5 套 HW）

下表完整索引全部 **29 个独立学习章节**（24 讲课程 `lec01/`–`lec23/`、`lec25/` + 5 套源码作业 `hw0/`–`hw4/`，官方课表由 L23 跳至 L25）。每个章节的精学版均包含原版讲义图示、完整公式推导展开、硬件/内存可视化与自测题。

### 模块 I · 自动微分与神经网络库（L01–L09）

| 讲次 | 日期 | 章节入口（交互精学版） | 主讲 | 核心数学与工程攻克点 |
| :---: | :---: | :--- | :---: | :--- |
| L01 | 8/25 | [L01 深度学习系统导论与课程架构](lec01/) | Dettmers | DL 系统的三层价值、Fall 2026 AI 辅助深度自测工作流、Needle 全局路线图 |
| L02 | 8/27 | [L02 机器学习基础复习与 Softmax 回归](lec02/) | Dettmers | Log-Sum-Exp 数值防溢出、矩阵化 Softmax 梯度 $\frac{1}{m}X^\top(Z - I_y)$ 严格推导 |
| L03 | 9/1 | [L03 手动构建多层神经网络与反向传播](lec03/) | Dettmers | 两层 ReLU MLP 反向传播、任意深度网络伴随矩阵 $G_{i+1}$ 递推与维度对齐验证法 |
| L04 | 9/3 | [L04 自动微分——前向模式与反向模式 AD](lec04/) | Chen | 前向 vs. 反向 AD 复杂度边界、逆拓扑序算法、通过扩展计算图计算二阶海森-向量积 |
| L05 | 9/8 | [L05 自动微分现场实现（Notebook）](lec05/) | Chen | `Value`/`Tensor`/`Op` 类层次、Lazy Evaluation 与 `compute_gradient_of_variables` 源码走查 |
| L06 | 9/10 | [L06 全连接网络、初始化与现代优化器](lec06/) | Dettmers | 前向/反向方差守恒推导 Kaiming 初始化、Momentum 指数滑动平均与 Adam 偏差修正 |
| L07 | 9/15 | [L07 深度学习框架与神经网络库模块化抽象](lec07/) | Chen | 声明式 vs. 命令式计算图、`Module`/`Parameter`/`Optimizer`/`DataLoader` 解耦设计 |
| L08 | 9/17 | [L08 归一化、残差连接与正则化](lec08/) | Dettmers | BatchNorm vs. LayerNorm 归一化轴向与推理解耦、残差恒等通路梯度保护、Inverted Dropout |
| L09 | 9/22 | [L09 神经网络库现场实现（Notebook）](lec09/) | Chen | 递归遍历 `_unpack_params` 收集参数、在计算图中隔离权重更新（`.detach()`）防显存泄漏 |

### 模块 II · 硬件加速与 GPU 后端（L10–L14）

| 讲次 | 日期 | 章节入口（交互精学版） | 主讲 | 核心数学与工程攻克点 |
| :---: | :---: | :--- | :---: | :--- |
| L10 | 9/24 | [L10 线性代数硬件加速——缓存、向量化与分块](lec10/) | Chen | Roofline 与算术强度定量分析、SIMD 对齐、L1 Cache 与寄存器两级分块 GEMM 推导 |
| L11 | 9/29 | [L11 卷积神经网络系统——Im2col、Padding 与 Stride](lec11/) | Dettmers | NHWC 张量布局、卷积与矩阵乘等价映射、翻转核与空洞插入（Dilate）推导卷积反向传播 |
| L12 | 10/1 | [L12 GPU 硬件加速——SIMT、Shared Memory 与 CUDA](lec12/) | Chen | SM/Warp 32 线程锁步执行、合并访存、Shared Memory 协作加载与线程粗化（Thread Coarsening） |
| L13 | 10/6 | [L13 硬件加速与 NDArray 后端现场实现（Notebook）](lec13/) | Chen | `(shape, strides, offset)` 视图不变量、多维索引展平与 pybind11 C++/CUDA 绑定机制 |
| L14 | 10/8 | [L14 卷积算子与 Im2col Strided 现场实现（Notebook）](lec14/) | Dettmers | 用 `as_strided` 构造 6D 滑窗视图将 7 重循环卷积零拷贝归约为单次高效 GEMM |

### 模块 III · 序列模型、Transformer 与大模型系统（L15–L25）

| 讲次 | 日期 | 章节入口（交互精学版） | 主讲 | 核心数学与工程攻克点 |
| :---: | :---: | :--- | :---: | :--- |
| L15 | 10/20 | [L15 序列建模、RNN 与 LSTM 系统实现](lec15/) | Dettmers | BPTT 雅可比连乘导致梯度消失/爆炸、LSTM 细胞状态加法高速公路与门控算子融合 |
| L16 | 10/22 | [L16 RNN / LSTM 现场代码实现（Notebook）](lec16/) | Dettmers | `RNNCell`/`LSTMCell` 矩阵拼接一次乘、多层序列堆叠与截断反向传播隐藏态解绑 |
| L17 | 10/27 | [L17 Transformer 架构与自回归语言模型](lec17/) | Dettmers | $1/\sqrt{d_k}$ 方差缩放推导、$O(T^2 d)$ 复杂度瓶颈、因果掩码与自回归解码 KV Cache 显存账本 |
| L18 | 10/29 | [L18 Transformer 现场代码实现（Slides + Notebook）](lec18/) | Dettmers | 多头注意力 `(B, H, T, d_h)` 张量维度变换、Pre-Norm Residual Block 与完整自回归实现 |
| L19 | 11/5 | [L19 大模型训练系统——显存优化与分布式并行](lec19/) | Chen | 显存四项精准预算、Activation Checkpointing $\sqrt{n}$ 显存权衡、DP/PP（1F1B）/TP 通信量分析 |
| L20 | 11/10 | [L20 深度生成模型系统——GAN、VAE 与扩散模型](lec20/) | Chen | GAN 博弈目标、VAE ELBO 与重参数化路径梯度、DDPM 前向加噪闭式解与反向去噪采样 |
| L21 | 11/12 | [L21 生成模型现场代码实现（Notebook）](lec21/) | Chen | 在 Needle 内手写 GAN 交替更新循环，精确控制 `detach()` 避免判别器梯度污染生成器 |
| L22 | 11/17 | [L22 预训练模型定制——PEFT / LoRA 与模型适配](lec22/) | Chen | LoRA 低秩更新 $\Delta W = BA$ 参数/优化器显存缩减计算、QLoRA NF4 量化与多适配器批处理 |
| L23 | 11/19 | [L23 模型部署、机器学习编译与推理优化](lec23/) | Chen | 计算图编译（TVM/Relax）、算子融合消除中间 DRAM 读写、静态内存复用规划与 INT4 权重量化 |
| L25 | 11/24 | [L25 深度学习系统前沿方向与全课程回顾](lec25/) | Both | 从 Needle 到生产级 AI Infra 生态地图：低精度、编译栈、端云推理引擎与开放研究问题 |

### 模块 IV · Needle 官方源码作业（HW0–HW4）

| 作业 | 先修讲次 | 源码精解入口（交互精学版） | 工程里程碑与核心验收集 |
| :---: | :---: | :--- | :--- |
| HW 0 | L01–L03 | [HW0 源码精解：NumPy / C++ Softmax 与两层 MLP](hw0/) | 打通 IDX 二进制解析、手写两层 ReLU MLP 与 `pybind11` C++ 矩阵梯度扩展 |
| HW 1 | L04–L05 | [HW1 源码精解：Needle 自动微分引擎](hw1/) | 实现全套 `TensorOp` 反向 VJP 规则（含广播归约逆运算）与 DFS 反向拓扑求导引擎 |
| HW 2 | L06–L09 | [HW2 源码精解：Needle `nn`、`optim`、`init` 与 `data`](hw2/) | 构建完整神经网络库，解决 `LogSumExp`/`BatchNorm1d` 数值稳定与 Adam 权重衰减细节 |
| HW 3 | L10, L12–L13 | [HW3 源码精解：C++ & CUDA `NDArray` 高性能后端](hw3/) | 彻底摆脱 NumPy，完成零拷贝 Stride 视图、C++ 寄存器分块 GEMM 与 CUDA Shared Memory Kernel |
| HW 4 | L11, L14–L18 | [HW4 源码精解：基于自研 CUDA 后端实现 ResNet9 与 LSTM](hw4/) | 在自研 CUDA 后端落地 `dilate`/`conv`、ResNet9（CIFAR-10）与 LSTM 语言模型（PTB） |

### 按工程目标定制的三条进阶路径

- **路径 A · 全栈深度学习系统通读（推荐）**：严格按 `L01 → HW0 → L04–L05 → HW1 → L06–L09 → HW2 → L10,L12–L13 → HW3 → L11,L14–L18 → HW4 → L19–L25` 推进，完整复现 CMU 16 周训练强度。
- **路径 B · AI Infra / 算子与编译专项**：聚焦 [L04](lec04/)（AD 图变换）→ [L10](lec10/)（CPU Cache/Tiling）→ [L12](lec12/)（CUDA 并行架构）→ [L13](lec13/)–[L14](lec14/)（Stride 视图与 Im2col）→ [HW3](hw3/) → [L23](lec23/)（图编译与推理部署）。
- **路径 C · 大模型训练与高效微调专项**：聚焦 [L06](lec06/)–[L08](lec08/)（初始化/Adam/Norm）→ [L17](lec17/)–[L18](lec18/)（Transformer 与 KV Cache）→ [L19](lec19/)（显存优化与 3D 分布式并行）→ [L22](lec22/)（LoRA/QLoRA）→ [L23](lec23/)（量化推理）。

## 课前系统直觉自测

在正式进入 [Lecture 01](lec01/) 之前，可以先用下面三道覆盖全课核心机制的思考题检验当前的系统直觉，点击展开查看完整推导：

{% details 自测题 1：为什么深度学习框架几乎一律采用反向模式 AD，而非前向模式 AD？ %}
设函数 $f: \mathbb{R}^n \to \mathbb{R}^m$ 表示神经网络从所有可训练参数 $\theta \in \mathbb{R}^n$ 到输出 $y \in \mathbb{R}^m$ 的映射，单次前向计算代价为 $C$。

- **前向模式 AD（Forward-Mode AD）**：每次前向传播固定一个输入基向量 $e_i$，计算雅可比-向量积（JVP）$J e_i$，得到雅可比矩阵 $J \in \mathbb{R}^{m \times n}$ 的**一列**。求完整梯度需要 $n$ 次前向传播，总复杂度 $O(n \cdot C)$。
- **反向模式 AD（Reverse-Mode AD）**：每次反向传播固定一个输出伴随向量 $u_j$，计算向量-雅可比积（VJP）$u_j^\top J$，得到雅可比矩阵 $J$ 的**一行**。求完整梯度仅需 $m$ 次反向传播，总复杂度 $O(m \cdot C)$。

在深度学习训练中，参数规模 $n \in [10^6, 10^{11}]$，而标量损失函数输出维度 $m = 1$（$n \gg m$）。因此反向模式 AD 仅需 $O(C)$ 即可一次求出全部参数梯度，比前向模式快 $n$ 个数量级；代价是必须在显存中暂存前向中间激活值（这也直接引出了 [L19](lec19/) 的 Activation Checkpointing 技术）。
{% enddetails %}

{% details 自测题 2：对形状为 $(4, 6)$ 的行主序紧凑张量执行 `transpose(1, 0)` 后，为何它是零拷贝的，且 `is_compact()` 为何变为 `False`？ %}
原始行主序紧凑张量 `A` 满足：

$$\text{shape} = (4, 6), \qquad \text{strides} = (6, 1), \qquad \text{offset} = 0$$

执行 `B = A.permute((1, 0))` 时，底层物理内存缓冲区 `_handle` 没有任何字节移动，仅交换元组元数据：

$$\text{shape}_B = (6, 4), \qquad \text{strides}_B = (1, 6), \qquad \text{offset}_B = 0$$

元素 `B[i, j]` 映射到物理地址 $0 + 1 \cdot i + 6 \cdot j = \text{addr}_A(j, i)$，语义完全等价于转置。但标准行主序紧凑布局对形状 $(6, 4)$ 要求的步长应为 $(4, 1)$，而当前 $\text{strides}_B = (1, 6) \neq (4, 1)$：在逻辑上相邻的两个元素 `B[i, j]` 与 `B[i, j+1]` 在物理内存中相隔 6 个元素。因此 `is_compact()` 返回 `False`，在送入要求行连续的底层 SIMD/GEMM 内核前，必须经由 `compact()` 按新逻辑顺序重新写回连续内存（详见 [L13](lec13/) 与 [HW3](hw3/)）。
{% enddetails %}

{% details 自测题 3：将 $N \times N$ 矩阵乘法按边长 $b \times b$ 进行片上缓存/Shared Memory 分块后，算术强度提升多少倍？ %}
计算 $C = A B$（$A, B, C \in \mathbb{R}^{N \times N}$，FP32 每元素 4 字节），总浮点运算量固定为 $2N^3\;\text{FLOPs}$。

- **朴素实现（无分块，缓存不足以容纳整行/整列）**：计算每个 $C_{ij}$ 需读取 $A$ 的一行（$N$ 个元素）和 $B$ 的一列（$N$ 个元素），总访存约 $2N^3 \times 4 = 8N^3\;\text{Bytes}$，算术强度：
  $$\text{AI}_{\text{naive}} = \frac{2N^3}{8N^3} = 0.25\;\text{FLOP/Byte}$$
- **分块实现（块大小 $b \times b$ 驻留于 L1 Cache 或 GPU Shared Memory）**：共有 $(N/b)^2$ 个输出子块，每个输出子块沿 $K$ 维迭代 $N/b$ 步，每步加载 $A, B$ 各一个 $b \times b$ 子块（$2b^2$ 个元素）并在片上完成 $2b^3$ 次浮点运算。总主存读入量降为：
  $$\left(\frac{N}{b}\right)^2 \cdot \frac{N}{b} \cdot 2b^2 \cdot 4 = \frac{8N^3}{b}\;\text{Bytes}$$
  算术强度直接提升 $b$ 倍：
  $$\text{AI}_{\text{tiled}} = \frac{2N^3}{8N^3 / b} = 0.25\,b\;\text{FLOP/Byte}$$

当 $b = 64$ 时，算术强度从 $0.25$ 跃升至 $16\;\text{FLOP/Byte}$，使计算引擎得以摆脱主存带宽束缚，真正释放多核 CPU 与 GPU 的峰值算力（详见 [L10](lec10/) 与 [L12](lec12/)）。
{% enddetails %}
