在完成前面二十二讲的系统构建之后——从自动微分（Needle Autograd）、神经网络模块、C++/CUDA 高性能矩阵乘与卷积、Transformer 架构，到分布式训练与 LoRA 微调——本讲（Lecture 23）将视角切换至深度学习生命周期中决定商业与工程落地的最后一公里：**模型部署（Model Deployment）与机器学习编译（Machine Learning Compilation, MLC）**。本精学版在完整涵盖陈天奇教授 25 页课堂讲义的基础上，深度展开现代 **Apache TVM Unity（Relax + TensorIR）编译栈**、**权重量化与反量化融合编译**、**KV-Cache 显存规划与 PagedAttention**，以及**端侧与云端大模型推理服务架构**的数学推导与硬件级剖析。

---

## 一、课程定位与部署系统全景：训练栈 vs. 推理部署栈

在训练阶段（L01–L22），系统优化的唯一核心是**在配备标准数据中心 GPU 与完整 Python 生态的集群上最大化吞吐（tokens/s 或 samples/s）**；而一旦模型权重收敛并进入生产部署阶段，目标运行环境的硬约束会发生本质逆转。

![Slide 5：模型部署全景——训练产出的模型需脱离 Python/Needle 训练环境，跨平台部署至服务器 CPU、独立 GPU、移动智能手机与嵌入式单板机等异构硬件。](/assets/images/lec23_s05.png)

### 训练环境与部署环境的本质差异

| 维度 | 模型训练（Training，L01–L22） | 模型部署与推理（Deployment & Inference，L23） |
| :--- | :--- | :--- |
| **运行时依赖** | Python 解释器 + 完整训练框架（PyTorch / Needle）+ CUDA 工具链 | **无 Python（No-Python）**：极简 C++/Rust/Swift/Kotlin/WASM 运行时，二进制体积极小 |
| **硬件同构性** | 高度集中于 NVIDIA/AMD 数据中心 GPU 或 TPU | 极度碎片化：x86/ARM 服务器 CPU、移动端 GPU（Metal/Vulkan/OpenCL）、NPU、浏览器 WebGPU |
| **核心性能指标** | 全局吞吐量（Samples/s、MFU） | 端到端低延迟（Latency、TTFT、TPOT）、单位成本吞吐、内存峰值与功耗/发热包络 |
| **计算图特性** | 需保存所有前向中间激活以供反向传播计算梯度 | 仅需前向推理；中间激活可高度复用并激进融合；自回归 LLM 需额外维护动态 **KV Cache** |
| **数值精度** | FP32 / BF16 / FP16 混合精度（保留 FP32 主权重与优化器状态） | 激进低比特量化：FP8、INT8（W8A8）、INT4（W4A16）乃至 INT3/INT2 权重量化 |
| **系统集成边界** | 以离线数据管线（DataLoader）为主 | 必须与在线业务的**数据预处理**（图像解码/Tokenizer）和**后处理**（NMS/采样解码）低拷贝衔接 |

<div class="callout" markdown="1">
**核心工程洞察：为什么“推理部署”不是简单地关掉 `requires_grad`？**  
训练框架的动态调度（Python Dispatch）在每次算子调用时都会产生数十微秒的宿主机开销；对于 Batch Size 为 1 的端侧推理或大模型解码阶段，Python 解释器与未融合小算子的 Kernel Launch 延迟甚至会超过 GPU/NPU 实际计算时间。同时，移动端 App 无法打包数百 MB 的 Python 运行时与 cuDNN 动态库。因此，生产部署必须将模型从训练框架中**解耦、序列化、优化编译**为紧凑的原生执行工件。
</div>

---

## 二、传统推理引擎的内部剖析与算子库驱动瓶颈

### 经典导出与图解释器管线

传统部署方案将训练好的模型参数与拓扑结构导出为标准化交换格式（**ONNX**、**CoreML**、**TFLite**），再交由各硬件厂商维护的后端推理引擎（**TensorRT**、**ARMComputeLib**、**TFLite**、**CoreML**）加载运行。

![Slide 7：模型导出与推理引擎部署链路——提取计算图与权重后序列化为 ONNX/CoreML/TFLite，再分发给各硬件平台专属后端框架执行。](/assets/images/lec23_s07.png)

如 Slide 8 所述，大多数传统推理引擎在内核上都是**计算图解释器（Computational Graph Interpreter）**：

1. **静态拓扑排序与内存规划（Static Memory Planning）**：在加载模型时，遍历 DAG 计算图分析每个中间激活张量 $A_i$ 的**活跃区间（Liveness Interval）** $[t_{\text{def}}(i), t_{\text{last\_use}}(i)]$。只要两个激活张量的活跃区间互不重叠，它们就可以安全复用同一块物理内存槽（Memory Pool / Arena），将总激活显存从朴素累加 $\sum_i |A_i|$ 压缩至时间轴上的最大活跃切面（Peak Live Cut）：
   $$M_{\text{act}}^{\text{opt}} = \max_{t \in \{1,\dots,T\}} \sum_{i:\; t_{\text{def}}(i) \le t \le t_{\text{last\_use}}(i)} |A_i|$$
2. **算子分发（Operator Dispatch）**：运行时按拓扑序循环遍历每个节点，查表调用底层手工优化的算子库（如 cuBLAS、cuDNN、oneDNN、ARM Compute Library）。

### 为什么“算子库驱动（Library-Driven）”遭遇工程死锁？

当模型架构与硬件生态同时爆发时，传统推理引擎面临著名的 **$M \times N \times K$ 组合爆炸**：

```text
  M 个前端框架/模型变体        N 类算子 × 融合组合 × 量化格式         K 种异构硬件后端
  ┌─────────────────┐       ┌──────────────────────────┐       ┌─────────────────────┐
  │ PyTorch / JAX   │       │ Conv / GEMM / Attention  │       │ NVIDIA Hopper/Ada   │
  │ Needle / TF     │  ───► │ + Bias + SwiGLU + RoPE   │  ───► │ Apple Metal / ANE   │
  │ Llama / MoE /   │       │ × FP16 / FP8 / W4A16 /   │       │ Qualcomm Adreno/HTP │
  │ Diffusion / ... │       │   W8A8 / Sparse ...      │       │ x86 AVX-512 / ARM   │
  └─────────────────┘       └──────────────────────────┘       └─────────────────────┘
                    手工算子库工程量 = O(N × K) 且新算子/动态形状无法覆盖！
```

具体表现为三大痛点：
- **新硬件冷启动成本极高**：每一代新 GPU/NPU 出现，都需要数百人年的汇编/CUDA 专家重新编写上百个核心算子。
- **长尾算子与融合组合无法穷举**：大模型中层出不穷的新算子（RMSNorm、RoPE、SwiGLU、W4A16 组量化反量化融合、FlashDecoding）往往不在旧版 ONNX/TFLite 标准算子集中，导致回退到低效的未融合执行或 CPU 回退（Fallback）。
- **动态性（Dynamism）支持薄弱**：传统静态图引擎要求编译期锁定所有张量维度，而自回归 LLM 推理中的序列长度 $S$、批次大小 $B$ 与 KV-Cache 长度每步都在变化，静态引擎往往被迫采用 Padding 填充或维护多份不同形状的编译引擎副本。

---

## 三、机器学习编译全栈深度剖析：TVM Unity（Relax + TensorIR）

**机器学习编译（MLC）**的根本范式转变是：**不再把算子视为黑盒库调用，而是用统一的多层中间表示（IR）把“高层计算图”与“底层循环硬件原语”全部白盒化，通过自动化变换与代码生成一次性穿透软件与硬件边界。**

![Slide 11：机器学习编译全栈——从 ML Models 出发，经由高层 IR 优化与变换、张量算子级优化，直接进行跨平台代码生成，统一覆盖 CPU、GPU、移动/边缘端与数据中心集群。](/assets/images/lec23_s11.png)

### 3.1 IRModule 双层统一抽象：Relax 与 TensorIR

在 Slide 12–16 中，陈天奇教授以 `IRModule` 展示了编译器如何在一个模块内管理多个相互依赖的函数。在最新的 **Apache TVM Unity** 架构中，这种思想演化为两层深度协同的 IR（均可用 Python AST 风格的 **TVMScript** 读写）：

1. **高层计算图 IR：Relax（Relay Next）**
   - 表示算子级数据流、控制流与内存分配，核心突破是引入了**一等公民的符号形状（First-Class Symbolic Shapes）**，例如 `R.Tensor((1, "n"), "float16")`——编译器在无需知道具体序列长度 `n` 的情况下，即可在编译期完成形状推导、动态内存规划与算子融合。
   - 通过 `R.call_tir(prim_func, args, out_sinfo)` 直接跨层调用底层 TensorIR 算子函数，实现了“图级变换 ↔ 算子级变换 ↔ 外部库（cuBLAS/FlashAttention）”的无缝混编。
2. **底层循环 IR：TensorIR**
   - 严格对应 Slide 19 总结的三要素：**多维缓冲区（Buffer）**、**循环嵌套（Loop Nests）**与**数组计算（Block / Array Computation）**。
   - 保留语义块的读写区域注解（`T.reads` / `T.writes`），确保调度器在执行分块、重排、共享内存缓存等变换时能够**形式化验证依赖合法性**。

下面将讲义 Slide 12–16 中的 `@model(x, w, b)` 与 `@dot-add(x, w, b)` 编译流水线，用完整的现代 TVMScript（Relax + TensorIR）呈现，直观展示从图级到循环级的下沉与融合全过程：

```python
import tvm
from tvm.script import ir as I, relax as R, tir as T

@I.ir_module
class ModelModule:
    # 底层 TensorIR 函数：对应 Slide 15 经过底层融合优化后的 @dot-add
    @T.prim_func
    def dot_add(
        X: T.Buffer((16, 16), "float32"),
        W: T.Buffer((16, 16), "float32"),
        B: T.Buffer((16,), "float32"),
        Y: T.Buffer((16, 16), "float32"),
    ):
        for i, j in T.grid(16, 16):
            for k in T.grid(16):
                with T.block("dot_add"):
                    vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                    with T.init():
                        # 融合偏置初始化：消除独立的 Z[i,j] = Y[i,j] + B[j] 缓冲区与写回
                        Y[vi, vj] = B[vj]
                    Y[vi, vj] = Y[vi, vj] + X[vi, vk] * W[vj, vk]

    # 高层 Relax 函数：对应 Slide 16 运行时图调度器 @model(x, w, b)
    @R.function
    def model(
        x: R.Tensor((16, 16), "float32"),
        w: R.Tensor((16, 16), "float32"),
        b: R.Tensor((16,), "float32"),
    ) -> R.Tensor((16, 16), "float32"):
        with R.dataflow():
            # 跨层调用已编译的底层 TensorIR 算子 dot_add
            lv0 = R.call_tir(
                dot_add, (x, w, b), out_sinfo=R.Tensor((16, 16), "float32")
            )
            out = R.nn.softmax(lv0, axis=-1)
            R.output(out)
        return out
```

### 3.2 高层 IR 优化：算子融合分类与访存收益定量推导

在 Slide 13 与 Slide 17 中，高层 IR 优化最核心的 Pass 是**算子融合（Operator Fusion）**。TVM 根据算子的数据访问模式将算子分为四类，并据此定义自动融合规则：

| 算子类别 | 数据依赖特征 | 典型算子 | 融合规则 |
| :--- | :--- | :--- | :--- |
| **Injective（单射/逐元素）** | 输出索引与输入索引一一映射 | `add`, `relu`, `silu`, `cast`, `dequantize` | 任意数量的 Injective 算子均可互相融合 |
| **Reduction（归约）** | 沿某一轴聚合降维 | `sum`, `max`, `softmax`, `layernorm` | 可与后续 Injective 融合（构成 Reduction + Epilogue） |
| **Complex-out-fusable** | 高计算复杂度输出（如矩阵乘/卷积） | `matmul (dot)`, `conv2d` | 可将紧随其后的任意 Injective 链（Bias/激活/残差加）融合成 Epilogue |
| **Opaque（不透明）** | 复杂不规则访存或外部黑盒库 | `sort`, `nms`, `topk` | 通常作为融合边界，不跨界融合 |

**定量剖析 Slide 14 → Slide 15 的融合收益**：  
设 $X \in \mathbb{R}^{M \times K}$、$W \in \mathbb{R}^{N \times K}$、$b \in \mathbb{R}^{N}$，数据类型为 FP32（4 字节）：
- **未融合版本（Slide 14）**：
  1. `dot` 读入 $X, W$ 并写出完整中间矩阵 $Y \in \mathbb{R}^{M \times N}$ 到片外 DRAM/HBM（写出 $4MN$ 字节）；
  2. `add` 再次从 DRAM/HBM 读回 $Y$ 与 $b$（读入 $4MN + 4N$ 字节），再写出 $Z \in \mathbb{R}^{M \times N}$（写出 $4MN$ 字节）。
  - 仅针对中间结果 $Y$ 就多出了 **$8MN$ 字节的无效 HBM 读写往返**，并且额外占用 $4MN$ 字节的显存峰值缓冲区 `Z`！
- **融合版本（Slide 15）**：
  - 在累加寄存器中直接用 `b[j]` 初始化 `Y[i, j]`（或在归约循环结束后直接在寄存器中加 `b[j]` 再一次性写回 HBM），**彻底消除 $8MN$ 字节的片外内存往返**与整个中间缓冲区 `Z`，同时减少一次 GPU Kernel Launch 开销。

### 3.3 底层循环变换原语与 GPU 合并访存深度剖析（Slides 18–22）

在底层 TensorIR 中，同一份数学规约（如 Slide 18 中的 `tvm.compute`）通过一系列**保持语义等价的调度原语（Schedule Primitives）**映射到不同硬件的存储与并行层级：

| 调度原语 | 语义变换 | 对应的硬件优化目标 |
| :--- | :--- | :--- |
| `split(loop, factor)` | 将单层循环拆分为外层 `outer` 与内层 `inner` | 为 Cache 分块（Tiling）、SIMD 向量化或 GPU 线程网格划分制造维度 |
| `reorder(l1, l2, ...)` | 改变嵌套循环的迭代先后顺序 | 改善空间局部性（Stride-1 访问）、提升寄存器/Cache 数据复用率 |
| `bind(loop, axis)` | 将循环轴映射到硬件并行轴（`blockIdx.x`, `threadIdx.x`, `vthread`） | 将串行循环转化为 CUDA/Metal/Vulkan 并行线程网格 |
| `cache_read` / `cache_write` | 插入 `shared` 或 `local` 级中间缓冲区并搬运数据块 | 显式利用 GPU Shared Memory（协作加载）与寄存器累加器（参见 L12） |
| `vectorize` / `unroll` | 将最内层定长循环展开为向量指令或无分支标量流 | 触发 CPU AVX-512/NEON 指令、GPU `float4` 128-bit 向量化加载 |
| `tensorize` | 将内层微内核循环替换为硬件矩阵指令 | 映射到 NVIDIA Tensor Core（`wmma` / `mma.sync`）或 ARM `sdot` 指令 |

<div class="callout" markdown="1">
**高阶硬件陷阱剖析：细读 Slide 20–22 的 GPU 线程绑定与合并访存（Memory Coalescing）！**  
观察 Slide 22 演示的变换序列：
```python
x = get_loop("x")              # range(128)
xo, xi = split(x, 4)           # xo in [0..31], xi in [0..3]
reorder(xi, xo)                # 外层 xi (4), 内层 xo (32)
bind_thread(xo, "threadIdx.x") # 32 threads per block (正好 1 个 Warp)
bind_thread(xi, "blockIdx.x")  # 4 blocks
# 生成访问地址：C[threadIdx.x * 4 + blockIdx.x]
```
这段变换在**数学语义上完全正确**（128 个线程无冲突地覆盖索引 $0\dots 127$），但在 **NVIDIA GPU 硬件执行层面却是一个经典的非合并访存（Uncoalesced Access）反例**！
- 在 `blockIdx.x = 0` 的单个 Warp 中，32 个相邻线程（`threadIdx.x = 0, 1, 2, ..., 31`）同时访问的 FP32 元素地址为：`0, 4, 8, 12, ..., 124`，跨度达到 $125 \times 4 = 500$ 字节，横跨 **4 条独立的 128B L1/L2 Cache Line**！
- 每次加载 `A`、`B` 或写回 `C`，内存控制器都必须发射 **4 次 128B 缓存行事务**（有效带宽利用率仅 $25\%$）！
- **修正方案**：将外层块循环绑定到 `blockIdx.x`，将内层连续步长-1 的循环绑定到 `threadIdx.x`：
  ```python
  xo, xi = split(x, 32)          # xo in [0..3], xi in [0..31]
  bind_thread(xo, "blockIdx.x")
  bind_thread(xi, "threadIdx.x")
  # 生成访问地址：C[blockIdx.x * 32 + threadIdx.x]
  ```
  此时同一 Warp 内的 32 个线程访问连续的 32 个 FP32 元素（恰好 $32 \times 4 = 128$ 字节），**1 次内存事务即可完成全部加载，有效带宽利用率 $100\%$**！这也正是为什么编译器不能只做语法合法的变换，还必须借助**自动搜索与代价模型**来甄别硬件性能优劣。
</div>

### 3.4 基于学习代价模型的自动调优（AutoTVM / Ansor / MetaSchedule）

Slide 18 中的 $1024 \times 1024 \times 1024$ 矩阵乘，仅考虑多级分块因子、循环顺序、向量化长度、共享内存双缓冲与线程粗化，其合法调度配置空间 $\mathcal{S}(e)$ 就轻松超过 $10^6 \sim 10^9$ 种组合。如果对每个配置都编译并下发到真机实测（每次约 $0.2\text{–}1\text{ s}$），遍历空间将耗时数周甚至数十年。

![Slide 23：基于学习代价模型的自动调优闭环——利用轻量化代理模型 $\hat{f}(e, c)$ 替代绝大部分真机实测，仅将高潜力候选配置 $c$ 编译为可执行码 $x$ 下发至目标设备测得真实代价 $f(x)$ 并增量回传训练数据集 $\mathcal{D}$。](/assets/images/lec23_s23.png)

现代自动调优器（如 TVM 的 AutoTVM、Ansor 与 MetaSchedule）将该问题形式化为**黑盒代理优化（Surrogate-Assisted Black-Box Optimization）**：

$$c^* = \arg\min_{c \in \mathcal{S}(e)} f\big(\text{codegen}(e, c)\big)$$

其闭环工作流包含三个数学与工程关键设计：

1. **程序特征提取（Loop-Nest Feature Extraction）**：将 AST/TensorIR 调度实例 $(e, c)$ 抽象为硬件感知的结构化特征向量 $\phi(e, c)$，覆盖：各存储层级（寄存器 / Shared Memory / L1 / L2 / DRAM）的读写字节数与数据复用比、最内层步长（Stride-1 合并访存指标）、Bank Conflict 估算、算术指令分布（FMA/ALU 比例）以及 GPU 线程块占用率（Occupancy）。
2. **排序损失训练代理模型（Ranking-Based ML Cost Model）**：搜索规划器真正关心的不是预测毫秒数的绝对误差，而是**候选配置之间的相对性能排序**。因此 XGBoost / MLP 代价模型 $\hat{f}_\theta(e, c)$ 通常采用 **Pairwise Ranking Loss**（成对排序损失）：
   $$\mathcal{L}(\theta) = \sum_{(i, j) \in \mathcal{D}} \log\Big(1 + \exp\big(-\operatorname{sign}(y_i - y_j)\cdot (\hat{f}_\theta(c_i) - \hat{f}_\theta(c_j))\big)\Big)$$
   其中 $y_i = 1 / \text{latency}(x_i)$ 表示实测吞吐量。模型单次推断仅需微秒级，可在几秒内评估上万个进化搜索生成的候选配置。
3. **探索与利用平衡（Exploration-Exploitation）**：搜索规划器采用**进化搜索（Evolutionary Search）+ $\epsilon$-贪婪策略**，每轮挑出 Top-$k$（如 $k=64$）个最优预测配置，辅以少量随机探索配置，批量下发给目标硬件（例如树莓派或 GPU 集群节点）通过 RPC 实测真实延迟 $f(x)$，将新样本追加至 $\mathcal{D}$ 并增量微调 $\hat{f}_\theta$。通常仅需 $500 \sim 2000$ 次真机测量即可逼近甚至超越厂商手工库性能。

---

## 四、权重量化系统与低比特反量化融合编译

在现代大语言模型（LLM）部署中，仅仅做 FP16 的算子编译远不足以满足显存和速度需求——**权重量化（Weight Quantization）**与**量化感知的编译器代码生成**已成为端侧与云端 LLM 推理的决定性技术。

### 4.1 Roofline 证明：为什么 LLM Decode 阶段强受限于显存带宽？

考察 Transformer 线性层（QKV 投影、Output 投影、FFN 投影）的矩阵乘 $Y = X W^T$，其中激活输入 $X \in \mathbb{R}^{B \times d_{\text{in}}}$，权重矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，权重每元素占 $b_w$ 字节，激活每元素占 $b_a$ 字节。

- **浮点运算量（FLOPs）**：$\text{FLOPs} = 2 B d_{\text{in}} d_{\text{out}}$（乘加各算 1 FLOP）。
- **片外显存访存量（Bytes）**：$\text{Bytes} = b_w d_{\text{in}} d_{\text{out}} + b_a B (d_{\text{in}} + d_{\text{out}})$。

因此，该层的**算术强度（Arithmetic Intensity, AI）**为：

$$\text{AI}(B) = \frac{2 B d_{\text{in}} d_{\text{out}}}{b_w d_{\text{in}} d_{\text{out}} + b_a B (d_{\text{in}} + d_{\text{out}})} \approx \frac{2B}{b_w} \quad (\text{当 } B \ll d_{\text{in}}, d_{\text{out}} \text{ 时})$$

在自回归解码（Decode）阶段，每生成一个新 token，每个请求仅输入 1 个 token，当并发批次较小时（如端侧 $B = 1$）：
- 若采用 **FP16 权重（$b_w = 2\text{ Bytes}$）**：$\text{AI}(1) = \frac{2 \times 1}{2} = 1\ \text{FLOP/Byte}$。
- 对照典型硬件的 Roofline 拐点（Ridge Point $= \frac{\text{峰值算力}}{\text{显存带宽}}$）：
  - **NVIDIA H100 SXM5（FP16 Tensor Core）**：$\frac{989\ \text{TFLOPS}}{3.35\ \text{TB/s}} \approx \mathbf{295\ \text{FLOPs/Byte}}$；
  - **Apple M3 Max（FP16 GPU）**：$\frac{14.2\ \text{TFLOPS}}{400\ \text{GB/s}} \approx \mathbf{35.5\ \text{FLOPs/Byte}}$。

**结论极其震撼**：在 $B = 1$ 的 FP16 解码下，GPU 的算力利用率甚至不到 $1\%$，**$99\%$ 以上的时间都在干等权重从 HBM/DRAM 搬运到片上！**  
若将权重从 FP16（$b_w = 2$）压缩至 **INT4（$b_w = 0.5$）**：
1. 权重显存占用直接下降近 **$4\times$**（例如 70B 模型从 $140\text{ GB}$ 降至 $\approx 36\text{ GB}$，使其能装进单张消费级/工作站 GPU 或 64GB 统一内存笔记本）；
2. HBM 权重搬运量减少近 $4\times$，Decode 阶段吞吐理论上限直接提升 **$4\times$**（实测通常达到 $3.2\times \sim 3.8\times$）。

### 4.2 分组均匀量化数学推导与精度保护策略

为了在 4-bit 极低位宽下避免大模型精度崩塌，现代部署普遍采用**分组量化（Group-wise Quantization）**：沿输入通道维度将权重切分为每组 $g$ 个元素（典型值 $g \in \{32, 64, 128\}$），每组独立维护缩放因子 $s$ 与零点 $z$。

1. **非对称仿射量化（Asymmetric Affine Quantization，$b_q$ bit 无符号整数 $q \in [0, 2^{b_q}-1]$）**：
   $$s = \frac{w_{\max} - w_{\min}}{2^{b_q} - 1}, \qquad z = \operatorname{round}\!\left(-\frac{w_{\min}}{s}\right)$$
   $$q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right) + z,\; 0,\; 2^{b_q}-1\right), \qquad \hat{w} = s \cdot (q - z)$$
2. **对称量化（Symmetric Quantization，有符号整数 $q \in [-2^{b_q-1}, 2^{b_q-1}-1]$）**：省略零点 $z = 0$，仅存 $s = \frac{\max |w|}{2^{b_q-1}-1}$，反量化简化为单次乘法 $\hat{w} = s \cdot q$。
3. **有效平均位宽（Effective Bits per Weight）**：计入每组存储 FP16 缩放因子（$b_{\text{scale}} = 16$）与零点（$b_{\text{zp}} \in \{0, 4, 16\}$）的元数据开销：
   $$b_{\text{eff}} = b_q + \frac{b_{\text{scale}} + b_{\text{zp}}}{g}$$
   例如当 $b_q = 4,\ g = 128$ 且采用 FP16 scale + INT4 zero-point 时，$b_{\text{eff}} = 4 + \frac{16 + 4}{128} = \mathbf{4.156\text{ bits}}$，元数据额外开销仅占 $3.9\%$。

#### 主流量化范式横向对比

| 量化方案 | 精度格式 | 核心解决痛点 | 关键算法与硬件要求 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **W4A16（GPTQ / AWQ）** | 权重 INT4，激活 FP16/BF16 | 解决 Decode 访存瓶颈与显存容量限制 | **GPTQ**：基于近似二阶 Hessian 逆矩阵逐列补偿量化误差；**AWQ**：识别占 $1\%$ 的显著权重通道并施以激活感知缩放 $s_j$，保护离群激活对应的权重 | 端侧部署、中小 Batch 云端 LLM 推理 |
| **W8A8（SmoothQuant）** | 权重 INT8，激活 INT8 | 大模型激活值存在跨通道大幅离群点（Outliers），直接 INT8 量化精度崩溃 | 数学等价变换 $Y = (X \operatorname{diag}(s)^{-1}) \cdot (\operatorname{diag}(s) W^T)$，将激活离群幅度平滑迁移到更易量化的权重上；需硬件 INT8 Tensor Core | 中大 Batch 云端服务（Ampere/Ada GPU） |
| **FP8（E4M3 / E5M2）** | 权重 FP8，激活 FP8 | 兼具接近 FP16 的动态范围与 $2\times$ 带宽/算力红利 | 硬件原生支持 FP8 矩阵乘（NVIDIA Hopper/Blackwell Tensor Core），几乎无需复杂校准即可保持无损精度 | 大规模云端高并发 LLM 生产服务 |

### 4.3 编译器级核心优化：寄存器内反量化算子融合（On-the-fly Dequantize-GEMV Fusion）

初学者在实现 W4A16 推理时极易落入一个致命陷阱：**先调用一个独立的 `dequantize` 核函数把 INT4 权重还原成 FP16 写回 HBM，再调用 cuBLAS 执行 FP16 GEMM**。

```text
[反例：未融合执行 —— 比原始 FP16 更慢！]
HBM (W_int4: 0.5B) ──► Kernel 1: Dequant ──► HBM (W_fp16: 2B 写出)
                                                    │
HBM (X_fp16) ───────────────────────────────► Kernel 2: FP16 GEMM (再读 2B W_fp16!) ──► Y
总 HBM 权重搬运量 = 0.5 + 2.0 + 2.0 = 4.5 Bytes/elem（比原生 FP16 的 2.0 Bytes 暴涨 2.25×！）

[正解：MLC 编译器融合（TVM TensorIR / Marlin / MLC-LLM）]
HBM (W_int4: 0.5B, 打包为 uint32 含 8 个 INT4)
   │  (向量化 ld.global.v4 一次读取 32 个 INT4)
   ▼
GPU Registers / Shared Memory
   ├─ 位解包与快速位运算转 FP16（LOP3 / PRMT 指令，零 HBM 写回）
   ├─ 乘以片上缓存的 group scale s 与零点修正 z
   └─ 立即与寄存器中的激活 X_fp16 执行 FMA / Tensor Core MMA 累加
   ▼
HBM (仅写出最终结果 Y)
总 HBM 权重搬运量 = 0.52 Bytes/elem（真正兑现 ~3.8× Decode 加速！）
```

由于不同模型与量化算法衍生出海量打包布局（`int4` 交错打包、对称/非对称、不同 group size、NF4 查表等），手工为每种组合编写 CUDA/Metal/Vulkan 融合内核几乎不可能。**TVM Relax + TensorIR 通过在高层图中将 `dequantize`（Injective）自动融合进 `matmul` 的输入读取端，再利用 TensorIR 调度原语将解包计算 `compute_inline` 到寄存器层级**，实现了跨 NVIDIA CUDA、Apple Metal、Android Vulkan 与 WebGPU 的统一自动低比特代码生成。

---

## 五、KV-Cache 显存规划与 PagedAttention 系统架构

在大模型推理中，随着上下文窗口从 4K 迈向 128K 乃至 1M，**KV Cache（键值缓存）**迅速超越模型权重成为制约最大并发数（Batch Size）的首要显存瓶颈。

### 5.1 KV-Cache 显存占用的精确公式与实战算账

对于一个 $L$ 层 Decoder-only Transformer（采用 MHA、GQA 或 MQA），每层维护 $n_{kv}$ 个键值注意力头、每个头维度 $d_h$、数据类型占 $b_{kv}$ 字节。在批次大小为 $B$、当前序列总长度为 $S$ 时，同时存储 Key 与 Value（因子 $2$）所需的总 KV-Cache 显存为：

$$M_{\text{KV}} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot B \cdot S \cdot b_{kv}$$

代入两个真实主流开源模型（FP16，$b_{kv} = 2\text{ Bytes}$）进行精确核算：

| 模型配置 | 层数 $L$ | KV 头数 $n_{kv}$（GQA） | 头维度 $d_h$ | 单 Token KV 显存 | 单请求 $S = 8192$ | 并发 $B = 32,\ S = 8192$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3-8B** | 32 | 8（$n_q=32$） | 128 | $128\text{ KB/tok}$ | $1.0\text{ GB}$ | **$32.0\text{ GB}$**（是 W4 权重的 $8\times$！） |
| **Llama-3-70B** | 80 | 8（$n_q=64$） | 128 | $320\text{ KB/tok}$ | $2.5\text{ GB}$ | **$80.0\text{ GB}$**（单张 H100 80GB 仅 KV 就爆仓！） |

注意 GQA（Grouped-Query Attention）的巨大系统价值：若 Llama-3-70B 未采用 GQA 而是传统 MHA（$n_{kv} = 64$），上述 KV 显存将直接暴涨 **$8\times$** 达到惊人的 $640\text{ GB}$！

### 5.2 连续分配的碎片灾难与 PagedAttention 虚拟内存映射

传统推理引擎要求每个请求的 KV Cache 在显存中占用一块**物理连续的张量**。由于在生成结束前无法预知输出长度，系统只能按最大上下文长度 `max_seq_len` 预先划拨整块显存，导致三类严重浪费（实测浪费高达 **60%–80%** 的 KV 显存）：
1. **内部碎片（Internal Fragmentation）**：按 `max_seq_len = 8192` 预留，实际回复仅 200 token，超过 97% 的预留槽位从未被写入。
2. **保留碎片（Reservation Waste）**：已生成部分与未来将生成部分之间的空洞，在请求结束前无法借给其他请求。
3. **外部碎片（External Fragmentation）**：不同请求长度各异，释放后留下大量不连续的碎块，无法满足新请求的连续大块申请。

**PagedAttention（vLLM / MLC-LLM / SGLang 核心机制）**直接借鉴操作系统的**虚拟内存分页（Virtual Memory Paging）**思想彻底根治了碎片问题：

```text
  请求 A 的逻辑 KV 块（Logical Blocks，每块固定 B_tok = 16 tokens）
  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
  │ Block 0 (系统)│  │ Block 1 (提问)│  │ Block 2 (生成)│
  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
         │                 │                 │
         ▼                 ▼                 ▼
  ┌───────────────────────────────────────────────────┐
  │      Block Table（块映射表：Logical -> Physical）  │
  │   Req A: [ 0 -> P_3,  1 -> P_7,  2 -> P_1 ]       │
  │   Req B: [ 0 -> P_3 (共享 Prefix!), 1 -> P_5 ]    │
  └──────┬─────────────────┬─────────────────┬────────┘
         │                 │                 │
         ▼                 ▼                 ▼
  物理显存 KV 块池（Physical KV Cache Pool，非连续离散分配，按需逐块申请）
  ┌───────┬───────┬───────┬───────┬───────┬───────┬───────┬───────┐
  │  P_0  │  P_1  │  P_2  │  P_3  │  P_4  │  P_5  │  P_6  │  P_7  │
  │ (空闲) │(A-B2) │ (空闲) │(A&B共享│ (空闲) │(B-B1) │ (空闲) │(A-B1) │
  └───────┴───────┴───────┴───────┴───────┴───────┴───────┴───────┘
```

这一抽象瞬间释放了两大系统红利：
- **零外部碎片、极低内部碎片**：每个请求仅在最后一个未填满的 Block 浪费平均 $\frac{B_{\text{tok}}}{2} = 8$ 个 token 的显存，有效利用率跃升至 **$> 96\%$**。
- **跨请求前缀共享与写时复制（Prefix Caching / Copy-on-Write / RadixAttention）**：当多个并发请求共享相同的 System Prompt、多轮对话历史或 Few-shot 文档时，它们的逻辑 Block 0 直接指向同一份物理块 `P_3`（引用计数 `ref_count += 1`），无需重复计算 Prefill 也无需拷贝物理显存；仅当某个分支向末尾块追加不同新 token 时触发 Copy-on-Write。

### 5.3 编译期静态激活规划 vs. 运行期动态分页池

在完整的现代 LLM 编译器（如 TVM Relax + MLC-LLM）中，模型显存被清晰地划分为**三块独立治理的区域**：

1. **静态权重区（Static Weights）**：编译期确定精确字节数，推理全程只读常驻（支持 `mmap` 零拷贝加载）。
2. **编译期规划的中间激活区（Compile-Time Planned Activations）**：对于每一层临时产生的 `Q/K/V`、`Attention Out`、`FFN Gate/Up` 等短生命周期张量，TVM Relax 的 `StaticPlanBlockMemory` Pass 基于符号上界（如 `max_batch_tokens`）在编译期计算出**全局复用的静态内存池**，运行期零 `cudaMalloc` 系统调用开销。
3. **运行期动态分页 KV-Cache 池（Runtime Paged KV Pool）**：在推理引擎启动时，将剩余全部可用显存一次性划拨为物理 Block Pool，由服务调度器在运行期动态执行 Block Table 映射、Prefix 复用与换入换出。

---

## 六、端侧与云端 LLM 推理服务架构全景

将编译优化好的模型真正接入线上业务或终端设备，还需要针对 **Prefill（预填充）**与 **Decode（自回归解码）**两个截然不同的计算阶段设计系统级调度引擎。

### 6.1 两阶段性能指标与物理瓶颈

- **Prefill 阶段（处理用户输入的 $S_{\text{in}}$ 个 Prompt Token）**：一次性并行计算整个输入序列的矩阵乘与自注意力，等效批量大小为 $S_{\text{in}}$（通常数百至数万），**高度计算密集（Compute-Bound）**。决定用户体验的 **TTFT（Time to First Token，首字延迟）**。
- **Decode 阶段（逐个自回归生成 $S_{\text{out}}$ 个 Token）**：每步仅处理每个请求的 1 个最新 token 并读取全量权重与历史 KV Cache，**高度显存带宽密集（Memory-Bandwidth-Bound）**。决定用户的阅读流畅度指标 **TPOT / ITL（Time Per Output Token / Inter-Token Latency，词间延迟）**。

### 6.2 云端高吞吐 LLM 服务四大核心机制（vLLM / SGLang / TensorRT-LLM）

1. **连续批处理（Continuous Batching / Iteration-Level Scheduling）**：
   - 传统 Static Batching 必须等一个 Batch 里**最长**的请求生成完毕后，其他已早早输出 `<EOS>` 的请求槽位才能释放，造成严重的“木桶效应”算力气泡。
   - Continuous Batching 将调度粒度细化到**每一个解码迭代步（Iteration）**：只要某个请求输出结束符，立刻将其移出批次并在下一微步无缝插入队列中等待的新请求，并发吞吐通常提升 **$3\times \sim 10\times$**。
2. **分块预填充（Chunked Prefill）**：
   - 当一个 16K 长度的新请求到达时，若一次性执行完整 Prefill 会霸占 GPU 数百毫秒，导致同卡上正在 Decode 的所有用户出现明显卡顿（TPOT 尖峰抖动）。
   - Chunked Prefill 将长 Prompt 切分为固定大小的块（如每次 512 tokens），与当前正在进行的 Decode 请求拼成一个混合批次（Hybrid Batch）协同执行——既用 Prefill 的高计算密度“白嫖”了原本空转的 Tensor Core，又将 TPOT 稳稳钉在 SLO 阈值内。
3. **Prefill-Decode 分离部署（PD Disaggregation）**：
   - 由于 Prefill（高算力敏感）与 Decode（高显存带宽与容量敏感）的硬件偏好天然冲突，超大规模云端集群将计算节点拆分为独立的 **Prefill 集群**与 **Decode 集群**：Prefill 节点完成首字计算后，通过高带宽 **NVLink / InfiniBand RDMA** 异步流式推送 KV Cache 至 Decode 节点接力生成，实现 TTFT 与 TPOT 的彻底解耦优化。
4. **投机解码（Speculative Decoding）**：
   - 针对低 Batch 场景下 Decode 算术强度过低的问题，引入一个极小的草稿模型（Draft Model $q$，或 Eagle / Medusa 多头预测器）以极低延迟串行猜出未来 $\gamma$ 个候选 token $x_1, \dots, x_\gamma$，再由大目标模型（Target Model $p$）**单次并行前向传播同时验证全部 $\gamma + 1$ 个位置**（把 $\gamma$ 次低算术强度 Decode 折叠为 1 次类 Prefill 的批量验证！）。
   - 通过修正拒绝采样规则——以概率 $\min\!\big(1, \frac{p(x_t)}{q(x_t)}\big)$ 接受候选 token，若拒绝则从残差分布 $\operatorname{norm}(\max(0, p - q))$ 补采——**在数学上严格保证最终输出分布与目标大模型逐 token 采样完全同分布（零质量损失）**。

### 6.3 端侧本地编译部署（MLC-LLM / TVM Unity / llama.cpp / ExecuTorch）

与云端追求高并发吞吐不同，端侧设备（iPhone、Android 旗舰、MacBook Apple Silicon、车机与嵌入式模组）的核心诉求是**隐私安全、离线可用、零云端推理账单以及受限功耗/内存下的实时响应**：

| 工程维度 | 云端 LLM 服务（vLLM / SGLang / TRT-LLM） | 端侧 LLM 编译部署（MLC-LLM / TVM / llama.cpp） |
| :--- | :--- | :--- |
| **典型硬件与内存** | 多卡 H100/B200（$80\text{–}192\text{ GB}$ HBM3/3e，$3.35\text{–}8\text{ TB/s}$） | 统一内存架构 UMA（手机 $8\text{–}16\text{ GB}$ / Mac $32\text{–}128\text{ GB}$，$60\text{–}546\text{ GB/s}$） |
| **典型并发 $B$** | 高并发（$B = 32 \sim 512+$） | 单用户交互（$B = 1$） |
| **主导精度方案** | FP8（W8A8）、BF16、或高并发 W4A16 | 极致压缩 W4A16（Q4_K_M / AWQ）、甚至 W3/W2 量化 |
| **关键瓶颈** | KV-Cache 显存容量、多卡 Tensor Parallel 通信延迟、TTFT/TPOT 干扰 | 严格内存红线（防系统 OOM 杀后台）、UMA 带宽上限、移动端 SoC 热节流（Thermal Throttling） |
| **运行时与代码生成** | Python/C++ 异步调度服务 + CUDA/CUTLASS/FlashInfer 内核 | **纯原生无 Python**：TVM 直接编译为 Metal / Vulkan / OpenCL / WebGPU 着色器 + 轻量级 C++/Swift/Kotlin 运行时 |

---

## 七、深度推导与工程自测题

{% details 自测题 1：GPU 线程绑定与全局内存合并访存定量分析（结合 Slide 20–22） %}

**题目**：给定长度为 $N = 1024$ 的 FP32 向量加法 `C[x] = A[x] + B[x]`，运行在 Warp 大小为 32、L2/DRAM 最小缓存行粒度为 128 字节（即 32 个 FP32 元素）的 NVIDIA GPU 上。比较以下两种 TensorIR 调度方案加载数组 `A` 所需的全局内存事务总数与有效带宽利用率：
- **方案 A（沿用 Slide 22 思路）**：`xo, xi = split(x, 32)`（其中 `xo` 范围 `0..31`，`xi` 范围 `0..31`），执行 `reorder(xi, xo)`，再绑定 `bind(xo, "threadIdx.x")`、`bind(xi, "blockIdx.x")`。
- **方案 B（合并访存调度）**：`xo, xi = split(x, 32)`，直接绑定 `bind(xo, "blockIdx.x")`、`bind(xi, "threadIdx.x")`。

**解答与推导**：

1. **分析方案 A**：
   - 索引表达式为 `idx = xo * 32 + xi = threadIdx.x * 32 + blockIdx.x`。
   - 考察 `blockIdx.x = 0` 对应的唯一一个 Warp（`threadIdx.x = 0, 1, ..., 31`），32 个线程同时访问的 `A` 元素下标为：
     $$0,\; 32,\; 64,\; 96,\; \dots,\; 992$$
   - 相邻线程的字节地址跨度为 $32 \times 4 = 128\text{ Bytes}$，**正好各自落在一条互不相同的 128B 缓存行中**！
   - 因此，仅读取 `A` 的 32 个 FP32（128 字节有效数据），单个 Warp 就会触发 **32 次 128B 内存事务**（传输 $4096\text{ Bytes}$）。全部 32 个 Block 共触发 $32 \times 32 = \mathbf{1024}$ 次内存事务，有效带宽利用率仅为 $\frac{1}{32} = \mathbf{3.125\%}$！

2. **分析方案 B**：
   - 索引表达式为 `idx = xo * 32 + xi = blockIdx.x * 32 + threadIdx.x`。
   - 在 `blockIdx.x = b` 的 Warp 中，32 个线程访问连续下标 $32b, 32b+1, \dots, 32b+31$，跨越连续的 $32 \times 4 = 128\text{ Bytes}$ 且 128B 对齐。
   - 单个 Warp 仅需 **1 次 128B 内存事务**即可完成加载；全部 32 个 Block 共触发 $\mathbf{32}$ 次内存事务，有效带宽利用率达到 **$\mathbf{100\%}$**！

3. **工程结论**：
   在 GPU 调度中，**最内层步长为 1（Stride-1）的连续维必须优先绑定到 `threadIdx.x`**，确保 Warp 内 32 个线程的全局内存访问严格合并（Coalesced）。这也是为什么不能仅凭语法合法性盲目应用 `reorder` 与 `bind`。

{% enddetails %}

{% details 自测题 2：Llama-3-70B 推理显存账本与 Roofline 临界 Batch Size 推导 %}

**题目**：考虑在 NVIDIA H100 SXM5（显存 $80\text{ GB}$，HBM3 带宽 $BW = 3.35\text{ TB/s}$，FP16 Tensor Core 峰值算力 $P_{\text{peak}} = 989\text{ TFLOPS}$）上部署 **Llama-3-70B**（参数量 $N_p = 70 \times 10^9$，$L = 80$，$n_{kv} = 8$，$d_h = 128$，FP16 KV Cache $b_{kv} = 2\text{ Bytes}$）。
1. 分别计算 **FP16** 与 **W4A16（$b_{\text{eff}} = 4.25\text{ bits}$）** 下的权重显存占用；单卡 H100 能否装下？
2. 若部署在单卡 H100（采用 W4A16 权重），并保留 $10\text{ GB}$ 用于激活缓冲与框架开销，在每个并发请求上下文长度均为 $S = 4096$ 且采用 PagedAttention（忽略极小内部碎片）的条件下，单卡最多可同时支持多少个并发请求 $B_{\max}$？
3. 在 Decode 阶段线性层计算中，分别推导 FP16 权重与 W4A16 权重下，从显存带宽受限转为计算受限的**临界并发批次 $B^*$**。

**解答与推导**：

1. **权重显存占用**：
   - **FP16（$2\text{ Bytes/param}$）**：$M_W^{\text{FP16}} = 70 \times 10^9 \times 2\text{ B} = 140\text{ GB} \approx \mathbf{130.4\text{ GiB}}$，远超单卡 $80\text{ GB}$，必须至少 2 卡张量并行（TP=2）。
   - **W4A16（$4.25\text{ bits} = 0.53125\text{ Bytes/param}$）**：
     $$M_W^{\text{W4A16}} = 70 \times 10^9 \times 0.53125\text{ B} \approx \mathbf{37.19\text{ GB}}$$
     可以轻松装入单张 $80\text{ GB}$ H100！

2. **单卡最大并发请求数 $B_{\max}$**：
   - 可用于 Paged KV-Cache 的剩余显存：
     $$M_{\text{KV,avail}} = 80 - 37.19 - 10 = \mathbf{32.81\text{ GB}}$$
   - 单个请求在 $S = 4096$ 时的 KV-Cache 占用：
     $$M_{\text{KV}}^{(1)} = 2 \times 80 \times 8 \times 128 \times 4096 \times 2\text{ B} = 1{,}342{,}177{,}280\text{ B} = \mathbf{1.25\text{ GiB}} \approx 1.342\text{ GB}$$
   - 最大并发数：
     $$B_{\max} = \left\lfloor \frac{32.81}{1.342} \right\rfloor = \mathbf{24\text{ 个并发请求}}$$

3. **Roofline 临界批次 $B^*$ 推导**：
   - H100 FP16 硬件算术强度拐点（Ridge Point）为：
     $$\text{AI}_{\text{ridge}} = \frac{P_{\text{peak}}}{BW} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295.2\ \text{FLOPs/Byte}}$$
   - 令线性层 Decode 算术强度 $\text{AI}(B) \approx \frac{2B}{b_w} = \text{AI}_{\text{ridge}}$，解得临界批次：
     $$B^* = \frac{b_w \cdot \text{AI}_{\text{ridge}}}{2}$$
   - **FP16（$b_w = 2\text{ B}$）**：$B^*_{\text{FP16}} \approx \frac{2 \times 295.2}{2} \approx \mathbf{295}$。
   - **W4A16（$b_w \approx 0.531\text{ B}$，计算仍为 FP16 Tensor Core）**：$B^*_{\text{W4A16}} \approx \frac{0.531 \times 295.2}{2} \approx \mathbf{78}$。
   - **工程结论**：当并发 $B = 24 < 78$ 时，即便用上了 W4A16，整个 Decode 阶段仍处于带宽受限区（$B = 24$ 时的硬件算力利用率约 $24/78 \approx 31\%$），这正是为什么端侧（$B=1$）与中小并发云端服务必须死磕**权重压缩、反量化融合与显存带宽优化**的根本原因！

{% enddetails %}

{% details 自测题 3：高层融合与底层反量化融合的 HBM 访存定量对比 %}

**题目**：考察一个隐藏维度为 $d_{\text{in}} = 4096,\ d_{\text{out}} = 14336$ 的单请求（$B = 1$）LLM FFN 投影层 $Y = X W^T + b$，激活与输出均为 FP16（2 字节），权重采用对称分组 INT4 量化（$g = 128$，每组 1 个 FP16 缩放因子 $s$）。计算以下两种实现方式的总 HBM 读写字节数，并求出理想带宽受限下的加速比：
1. **未融合实现（3 个独立 Kernel）**：Kernel 1 执行 `dequantize(W_int4, s) -> W_fp16`；Kernel 2 执行 `gemv(X, W_fp16) -> T`；Kernel 3 执行 `add(T, b) -> Y`。
2. **MLC 全融合实现（1 个融合 TensorIR Kernel）**：在片上寄存器内实时解包反量化 `W_int4`、与 `X` 执行乘加累加、并在写回前直接加上偏置 `b`。

**解答与推导**：

首先计算各张量字节大小：
- 权重元素数：$N_W = 4096 \times 14336 = 58{,}720{,}256$。
- 量化权重 `W_int4` 大小：$0.5 \times N_W = 29.36\text{ MB}$；分组缩放因子 `s` 大小：$\frac{N_W}{128} \times 2 = 0.9175\text{ MB}$；合计 $30.28\text{ MB}$。
- 反量化后 `W_fp16` 大小：$2 \times N_W = 117.44\text{ MB}$。
- 向量 `X`（$4096 \times 2 = 8\text{ KB}$）、`b`、`T`、`Y`（各 $14336 \times 2 = 28\text{ KB}$），相对权重处于 $10^{-3}$ 量级。

1. **未融合实现总 HBM 访存量**：
   - Kernel 1（`dequantize`）：读 `W_int4` + `s`（$30.28\text{ MB}$）+ 写 `W_fp16`（$117.44\text{ MB}$）$= 147.72\text{ MB}$。
   - Kernel 2（`gemv`）：读 `X`（$0.008\text{ MB}$）+ 读 `W_fp16`（$117.44\text{ MB}$）+ 写 `T`（$0.028\text{ MB}$）$= 117.48\text{ MB}$。
   - Kernel 3（`add`）：读 `T` + 读 `b` + 写 `Y` $= 0.084\text{ MB}$。
   - **总计**：$V_{\text{unfused}} = 147.72 + 117.48 + 0.084 \approx \mathbf{265.28\text{ MB}}$，且产生 3 次 Kernel Launch 开销与 $117.44\text{ MB}$ 临时显存峰值。

2. **MLC 全融合实现总 HBM 访存量**：
   - 单核内读取 `W_int4` + `s`（$30.28\text{ MB}$）、`X`（$0.008\text{ MB}$）、`b`（$0.028\text{ MB}$），写回 `Y`（$0.028\text{ MB}$）。
   - **总计**：$V_{\text{fused}} \approx \mathbf{30.34\text{ MB}}$。

3. **理论访存加速比**：
   $$\text{Speedup} = \frac{V_{\text{unfused}}}{V_{\text{fused}}} = \frac{265.28}{30.34} \approx \mathbf{8.74\times}$$
   即便与原生 FP16 融合 `gemv+add`（$117.50\text{ MB}$）相比，全融合 W4A16 依然实现了 $\frac{117.50}{30.34} \approx \mathbf{3.87\times}$ 的净加速，充分证明了**“量化算法必须与机器学习编译器的融合代码生成协同设计”**这一现代 AI Infra 铁律。

{% enddetails %}
