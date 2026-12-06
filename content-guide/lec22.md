在大模型（LLM 与扩散模型）参数规模跨过百亿、千亿门槛之后，深度学习系统的核心命题发生了一次结构性转移：从“如何从零训练一个模型”转向**“如何在冻结绝大多数预训练参数的前提下，以最低的显存、算力与部署成本将通用基座定制为千人千面的领域专家”**。本精学指南在完整覆盖 Lecture 22 全部主题的基础上，深入展开 **ControlNet 零卷积梯度推导**、**PEFT / LoRA 低秩分解矩阵数学**、**全参微调 vs LoRA vs QLoRA（NF4 与双重量化）字节级显存账本**、**多租户 LoRA 并发服务系统（S-LoRA / Punica）** 以及 **XGrammar 受限解码引擎的 CPU-GPU 流水线协同设计**。

---

## 1. 全栈定位：为什么预训练定制是系统工程问题？

回顾本课程第一阶段建立的经典机器学习三要素——假设空间 $h_\theta(x)$、损失函数 $\ell(h_\theta(x), y)$ 与小批量梯度优化：

![Lecture 22 Slide 4：机器学习三要素回顾（假设空间、交叉熵损失与小批量 SGD）](/assets/images/lec22_s04.png)

当参数向量 $\theta$ 的维度从百万级膨胀到 $70\text{B}$（700 亿）级时，“为每个领域单独收集数据、从零训练并独立部署模型”的模式在**数据成本、训练显存墙（Memory Wall）和线上多租户存储/推理成本**三个维度同时崩溃：

![Lecture 22 Slide 5：从分领域从零建模转向基于大规模预训练模型的领域定制范式](/assets/images/lec22_s05.png)

从计算图数据流视角审视，一个大型预训练模型暴露出**四个正交的系统可定制切入点（Customizable Interfaces）**：

```text
[1. Prompt / Context] ──▶ [2. Embedding Space] ──▶ [3. Model Weights] ──▶ [4. Output Logits]
   自然语言提示 / RAG         视觉 Token 投影            LoRA / QLoRA /          重复惩罚 / CFG
   上下文学习 (ICL)          Soft Prompts / CLIP       ControlNet 零卷积       XGrammar 掩码过滤
   ─────────────────────    ─────────────────────     ────────────────────    ──────────────────
   零训练成本，受限于窗口      轻量对齐跨模态语义          改变内部表示与知识       100% 强制格式合规
```

| 定制层次 | 代表技术 | 训练参数比例 | 显存增量 | 推理延迟开销 | 核心适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prompt / Context** | ICL、System Prompt、RAG | $0\%$ | KV Cache 随上下文线性增长 | Prefill 随 Prompt 长度增加 | 快速原型、动态外部知识注入 |
| **Token Embeddings** | CLIP 条件注入、LLaVA / MiniGPT-4 Projector、Prompt Tuning | $< 0.5\%$ | 仅视觉编码器/投影层极小 | 视觉 Token 显著增加 Prefill 序列长度 | 多模态理解、文生图语义对齐 |
| **Weights（PEFT）** | **LoRA / QLoRA**、ControlNet | $0.1\% \sim 2\%$ | 相比全参微调降低 $5\times \sim 25\times$ | 单租户可合并至**零开销**；多租户需 SGMV 融合内核 | 领域知识注入、风格定制、指令对齐、空间控制 |
| **Output Logits** | Repetition Penalty、**XGrammar CFG 受限解码** | $0\%$ | 仅需数 MB 语法掩码缓存 | 经异步重叠后 $< 50\ \mu\text{s/token}$（几乎零开销） | JSON Schema、函数调用、代码 AST 严格合规 |

<div class="callout" markdown="1">
**系统工程核心洞见**：在现代 AI Infra 中，以上四层往往组合使用而非互斥——例如使用 **QLoRA** 在单卡上定制领域权重，通过 **LLaVA 投影层**接入多模态图像输入，在线上通过 **S-LoRA 多租户引擎**共享单一基座显存，并在解码端挂载 **XGrammar** 强制输出严格可解析的 JSON 函数调用。
</div>

---

## 2. 图像生成模型定制：CLIP、潜空间扩散与 ControlNet 零卷积证明

### 2.1 CLIP 对称对比损失与跨模态嵌入对齐

CLIP 在包含 $N$ 对图文样本 $\{(I_i, T_i)\}_{i=1}^{N}$ 的大 Batch 上同时训练视觉编码器 $f_I$ 与文本编码器 $f_T$，将图像和文本映射到单位超球面上的共享嵌入空间 $\hat{u}_i = \frac{f_I(I_i)}{\|f_I(I_i)\|_2}$、$\hat{v}_j = \frac{f_T(T_j)}{\|f_T(T_j)\|_2}$。其对齐目标为对称的 InfoNCE 交叉熵损失：

$$\mathcal{L}_{\text{CLIP}} = \frac{1}{2N} \sum_{i=1}^{N} \left[ -\log \frac{\exp(\hat{u}_i^\top \hat{v}_i / \tau)}{\sum_{j=1}^{N} \exp(\hat{u}_i^\top \hat{v}_j / \tau)} - \log \frac{\exp(\hat{v}_i^\top \hat{u}_i / \tau)}{\sum_{j=1}^{N} \exp(\hat{v}_i^\top \hat{u}_j / \tau)} \right]$$

其中 $\tau$ 为可学习的温度参数。一旦预训练完成，冻结的 CLIP 文本编码器即可作为现成的通用条件编码器 $\tau_\theta(c)$，把任意自然语言 Prompt 编码为 Token 级语义矩阵 $C \in \mathbb{R}^{L \times d_c}$ 注入扩散模型。

### 2.2 潜空间条件扩散的算力账本

像素空间扩散模型（DDPM）在 $512 \times 512 \times 3$ 像素张量上反复执行 50–1000 步 U-Net 去噪，自注意力层的显存与算力呈像素数二次方爆炸。**Latent Diffusion Model（LDM / Stable Diffusion）**先用冻结的感知压缩 VAE 将像素空间下采样 $f = 8$ 倍至潜空间：

$$x \in \mathbb{R}^{512 \times 512 \times 3} \xrightarrow{\ \mathcal{E}\ } z \in \mathbb{R}^{64 \times 64 \times 4}$$

张量总元素数从 $786{,}432$ 压缩至 $16{,}384$，**单步空间-通道数据量直降 $48\times$**。在潜空间中，条件逆向 SDE 写为：

$$dz_t = -\left[\frac{1}{2}\beta_t z_t - \beta_t \frac{\epsilon_\theta\bigl(z_t, \tau_\theta(c), t\bigr)}{\sigma_t}\right] dt + \sqrt{\beta_t}\, dW_t$$

条件信号 $C = \tau_\theta(c)$ 通过 U-Net 内部的 **Cross-Attention** 注入：Query 来自潜空间特征图 $Q = \phi(z_t) W_Q$，Key 与 Value 来自 CLIP 文本嵌入 $K = C W_K,\ V = C W_V$，从而实现文本语义对每个潜空间位置的细粒度引导。

### 2.3 ControlNet 零卷积（Zero Convolution）的数学严格性

当需要向预训练 Stable Diffusion 注入像素级空间条件 $c_f$（如 Canny 边缘图、人体骨骼姿态图）时，如果直接微调整个 U-Net，小规模条件数据集会导致预训练生成能力迅速灾难性遗忘（Catastrophic Forgetting）。ControlNet 将每个预训练模块 $\mathcal{F}(\cdot; \Theta)$ 拆分为冻结主干与带**零卷积（Zero Convolution, $\mathcal{Z}$）**的可训练副本 $\Theta_c$：

```text
           输入特征 x
          ┌────┴──────────────────────┐
          ▼                           ▼
   ┌──────────────┐          ┌────────────────┐
   │ Locked Copy  │          │ Zero Conv Z1   │ ◀── 空间条件 c_f
   │ F(x; Θ)      │          └────────┬───────┘
   │ (梯度冻结)    │                   ▼ (x + Z1(c_f))
   └──────┬───────┘          ┌────────────────┐
          │                  │ Trainable Copy │
          │                  │ F(·; Θ_c)      │
          │                  └────────┬───────┘
          │                           ▼
          │                  ┌────────────────┐
          │                  │ Zero Conv Z2   │
          │                  └────────┬───────┘
          ▼                           │
         ( + ) ◀──────────────────────┘
          │
          ▼
     输出特征 y_c = F(x; Θ) + Z2(F(x + Z1(c_f); Θ_c))
```

**数学公式与第一步梯度非死锁推导**：

设零卷积为权重 $W_Z$ 与偏置 $b_Z$ 均初始化为 $0$ 的 $1\times 1$ 卷积算子 $\mathcal{Z}(u; W_Z, b_Z) = W_Z u + b_Z$。前向输出为：

$$y_c = \mathcal{F}(x; \Theta) + \mathcal{Z}\Bigl(\mathcal{F}\bigl(x + \mathcal{Z}(c_f; \Theta_{z1}); \Theta_c\bigr); \Theta_{z2}\Bigr)$$

1. **初始化等价性（$t=0$）**：由于 $\Theta_{z1} = 0$ 且 $\Theta_{z2} = 0$，有 $\mathcal{Z}(c_f; \Theta_{z1}) = 0$ 且 $\mathcal{Z}(\cdot; \Theta_{z2}) = 0$，因此 $y_c|_{t=0} = \mathcal{F}(x; \Theta)$。系统在第 0 步**精确复现原预训练模型输出**，不会产生任何破坏性初始噪声。
2. **为什么零权重不会导致梯度死锁？** 考察线性层 $v = W u + b$ 对权重与输入的偏导数：
   $$\frac{\partial v}{\partial W} = u^\top, \qquad \frac{\partial v}{\partial b} = I, \qquad \frac{\partial v}{\partial u} = W^\top$$
   在第 1 步反向传播中，记 $\mathcal{Z}_2$ 的输入为 $u_2 = \mathcal{F}(x; \Theta_c) \neq 0$（因为 $\Theta_c$ 复制自预训练权重而非零！）。尽管在 $t=0$ 时 $W_{z2} = 0$ 导致传回 $\Theta_c$ 与 $\Theta_{z1}$ 的梯度 $\frac{\partial \mathcal{L}}{\partial u_2} = W_{z2}^\top \frac{\partial \mathcal{L}}{\partial y_c} = 0$，但是 **$\mathcal{Z}_2$ 自身权重的梯度非零**：
   $$\frac{\partial \mathcal{L}}{\partial W_{z2}} = \frac{\partial \mathcal{L}}{\partial y_c} \cdot u_2^\top \neq 0$$
   因此第 1 次梯度下降更新后立刻有 $W_{z2}^{(1)} \neq 0$；从第 2 步起，非零梯度便顺利穿过 $W_{z2}^{(1)}$ 流入整个可训练副本 $\Theta_c$ 和 $\Theta_{z1}$，以完全平滑的方式激活条件控制分支！

---

## 3. 参数高效微调（PEFT）与 LoRA 低秩分解深度剖析

面对百亿参数的大语言模型（Slide 14），全参数微调不仅训练显存极高，而且每定制一个垂直领域就必须保存和部署一份数十 GB 的完整副本。**LoRA（Low-Rank Adaptation, Hu et al.）**基于一个关键实证假设：**预训练模型在适配特定下游任务时，权重更新矩阵 $\Delta W$ 具有极低的内在秩（Low Intrinsic Rank）**。

![Lecture 22 Slide 16：LoRA 低秩适配架构——冻结预训练主权重 W，引入低秩可训练旁路 A、B](/assets/images/lec22_s16.png)

### 3.1 低秩因式分解数学形式与缩放因子

对于神经网络中的任意线性投影层（如 Transformer 中的 $W_Q, W_K, W_V, W_O$ 与 FFN 的 $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$），设预训练冻结权重为 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$。LoRA 将增量更新参数化为两个低秩矩阵的乘积：

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

其中：
- $x \in \mathbb{R}^{d_{\text{in}}}$ 为输入激活向量（批处理时为 $X \in \mathbb{R}^{N \times d_{\text{in}}}$，计算形式为 $Y = X W_0^\top + \frac{\alpha}{r} (X A^\top) B^\top$）；
- $A \in \mathbb{R}^{r \times d_{\text{in}}}$ 为降维投影矩阵，$B \in \mathbb{R}^{d_{\text{out}} \times r}$ 为升维投影矩阵；
- 秩（Rank）满足 $r \ll \min(d_{\text{in}}, d_{\text{out}})$，典型取值为 $r \in \{4, 8, 16, 32, 64\}$；
- $\alpha$ 为常数超参数，缩放因子 $s = \frac{\alpha}{r}$ 的工程意义在于：**当你改变秩 $r$ 进行实验时，无需重新大幅调整学习率**（在 $r$ 增大时 $\frac{\alpha}{r}$ 自动抵消内积求和维度的尺度放大效应）。

**参数压缩比精算**：单层可训练参数量由 $d_{\text{in}} \cdot d_{\text{out}}$ 锐减至 $r(d_{\text{in}} + d_{\text{out}})$。以 Llama-3 8B 中 $d_{\text{in}} = d_{\text{out}} = 4096$ 的注意力投影层为例，取 $r = 16$：
- 原权重矩阵 $W_0$ 参数量：$4096 \times 4096 = 16{,}777{,}216$（16.78M）；
- LoRA 旁路 $A + B$ 参数量：$16 \times (4096 + 4096) = 131{,}072$（0.13M）；
- **单层可训练参数比例仅为 $0.78\%$，压缩率达 $128\times$！**

### 3.2 非对称初始化与反向传播矩阵梯度

与 ControlNet 零卷积思想异曲同工，LoRA 必须在训练初始时刻满足 $\Delta W|_{t=0} = 0$ 以避免破坏预训练基座。其标准初始化为：

$$A \sim \mathcal{N}(0, \sigma^2)\ \text{（工程上常用 Kaiming Uniform）}, \qquad B = \mathbf{0}$$

设批处理前向传播为 $Z = X A^\top \in \mathbb{R}^{N \times r}$，$Y = X W_0^\top + s \cdot Z B^\top \in \mathbb{R}^{N \times d_{\text{out}}}$（$s = \frac{\alpha}{r}$），反向传回的上游梯度为 $G_Y = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{N \times d_{\text{out}}}$。利用矩阵链式法则逐项求导：

1. **对 $B$ 的梯度**（形状 $d_{\text{out}} \times r$）：
   $$\frac{\partial \mathcal{L}}{\partial B} = s \cdot G_Y^\top Z = s \cdot G_Y^\top (X A^\top)$$
   由于 $A$ 非零随机初始化，**在第 1 步 $G_B \neq 0$**，$B$ 立刻获得有意义的方向更新。
2. **对 $A$ 的梯度**（形状 $r \times d_{\text{in}}$）：
   $$\frac{\partial \mathcal{L}}{\partial Z} = s \cdot G_Y B, \qquad \frac{\partial \mathcal{L}}{\partial A} = \left(\frac{\partial \mathcal{L}}{\partial Z}\right)^\top X = s \cdot B^\top G_Y^\top X$$
   在第 1 步因为 $B = 0$，所以 $G_A^{(0)} = 0$；从第 2 步起 $B^{(1)} \neq 0$，随后 $A$ 与 $B$ 协同演化。
3. **对输入 $X$ 的梯度**（继续向前一层反向传播，形状 $N \times d_{\text{in}}$）：
   $$\frac{\partial \mathcal{L}}{\partial X} = G_Y W_0 + s \cdot G_Y B A$$
   **关键系统观察**：虽然 $W_0$ 冻结、**完全省去了计算 $\frac{\partial \mathcal{L}}{\partial W_0} = G_Y^\top X$ 的巨大 GEMM**（这是全参微调反向传播中约一半的矩阵乘计算量！），但为了把梯度传回更浅层的 LoRA 模块，**依然必须计算 $G_Y W_0$**，且前向时仍需保留输入激活 $X$（除非启用 Activation Checkpointing）以计算 $G_B$ 和 $G_A$。因此 **LoRA 节省的主要是权重梯度与优化器状态显存，而前向/反向的激活显存（Activation Memory）并不会因 LoRA 自动消失**！

### 3.3 工程代码剖析：支持零开销推理合并的 `LoRALinear`

下面给出可直接对照 Needle / PyTorch 风格的 `LoRALinear` 核心实现，重点关注 `merge_weights()` 与 `unmerge_weights()` 如何在单租户部署时彻底消除推理期旁路延迟：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.base_layer = base_layer
        # 1. 严格冻结预训练主权重，阻断权重梯度分配与优化器状态创建
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.r = r
        self.scaling = alpha / r
        self.merged = False
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 2. 低秩可训练参数：A (r, d_in) 采用 Kaiming 初始化，B (d_out, r) 严格全零初始化
        self.lora_A = nn.Parameter(torch.empty(r, in_features, dtype=base_layer.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=base_layer.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            # 权重已离线合并：与原始 Linear 完全等价，零额外 FLOPs、零额外访存
            return self.base_layer(x)
        base_out = self.base_layer(x)
        # 必须先算 (x @ A^T) 降维至 r，再乘 B^T 升维，避免构造巨大的 (d_out, d_in) 中间矩阵 ΔW！
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return base_out + self.scaling * lora_out

    @torch.no_grad()
    def merge_weights(self) -> None:
        """部署期单租户零开销合并：W' = W_0 + (alpha / r) * (B @ A)"""
        if not self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.add_(delta_w)
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        """热切换 Adapter 时无损剥离增量权重：W_0 = W' - (alpha / r) * (B @ A)"""
        if self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.sub_(delta_w)
            self.merged = False
```

> **实现陷阱警示**：在未合并的前向计算中，千万不要写成 `F.linear(x, W0 + scaling * (B @ A))`！构造显式的 `B @ A` 需要 $O(d_{\text{out}} d_{\text{in}} r)$ 次乘加操作并分配 $d_{\text{out}} \times d_{\text{in}}$ 的临时显存；而按结合律先算 `(x @ A^T) @ B^T` 仅需 $O(N r (d_{\text{in}} + d_{\text{out}}))$ 计算量，在训练和小批量推理下快几个数量级。

---

## 4. 显存账本精算：全参数微调 vs LoRA vs QLoRA（NF4 与双重量化）

在工程实践中，决定你能否在单张消费级 GPU（24 GB）或单张 A100（80 GB）上微调大模型的不是算力，而是**静态模型状态显存（Static Model States Memory）**。

### 4.1 混合精度 AdamW 字节级显存公式

对于包含 $\Phi$ 个可训练参数的模型，标准 BF16/FP16 混合精度 + FP32 AdamW 优化器需要为每个**可训练参数**驻留以下 5 份张量：

| 显存组成部分 | 精度 | 每可训练参数字节数 | 存在原因 |
| :--- | :--- | :--- | :--- |
| 模型工作权重（Working Weights） | BF16 / FP16 | $2\text{ B}$ | 前向与反向矩阵乘使用 Tensor Core |
| 权重梯度（Gradients） | BF16 / FP16 | $2\text{ B}$ | 反向传播累加梯度 |
| 主权重副本（FP32 Master Weights） | FP32 | $4\text{ B}$ | 防止极小学习率步长在 BF16 下发生精度下溢丢失 |
| Adam 一阶动量 $m_t$ | FP32 | $4\text{ B}$ | 梯度指数移动平均 |
| Adam 二阶方差 $v_t$ | FP32 | $4\text{ B}$ | 梯度平方指数移动平均 |
| **合计（每可训练参数）** | — | **$16\text{ B/param}$** | 若梯度也以 FP32 累加则为 **$18\text{ B/param}$** |

对比之下，被**冻结**的基座参数 $\Phi_{\text{base}}$ **无需梯度、无需 FP32 Master 副本、也无需 Adam $m_t, v_t$ 状态**，仅需存储自身前向权重：
- **BF16 冻结基座（LoRA）**：仅占 $2\text{ B/param}$；
- **4-bit NF4 + 双重量化冻结基座（QLoRA）**：仅占 $\approx 0.516\text{ B/param}$（即 $\approx 4.127\text{ bit/param}$）！

### 4.2 7B 与 70B 模型微调显存账本对比

假设在 Transformer 全部线性层（Attention + FFN）挂载 $r = 16$ 的 LoRA，可训练参数占比约 $\rho \approx 0.6\%$（7B 约 $42\text{M}$ 参数，70B 约 $420\text{M}$ 参数）：

| 模型规模 | 微调方案 | 基座权重显存 | 可训练参数 + 梯度 + AdamW（$16\text{ B/p}$） | **静态总显存（不含激活）** | 典型所需最小硬件（配合 Checkpointing） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **7B** | 全参数微调（BF16 + FP32 AdamW） | $14.0\text{ GB}$（可训练） | $+98.0\text{ GB}$ | **$112.0\text{ GB}$** | $2\times 80\text{GB}$ A100（ZeRO-2/3） |
| **7B** | **LoRA（BF16 基座，$r=16$）** | $14.0\text{ GB}$（冻结） | $0.67\text{ GB}$ | **$14.67\text{ GB}$** | $1\times 24\text{GB}$ RTX 4090 / A10G |
| **7B** | **QLoRA（NF4 + DQ，$r=16$）** | **$3.61\text{ GB}$**（冻结） | $0.67\text{ GB}$ | **$4.28\text{ GB}$** | **$1\times 12\text{GB}$–$16\text{GB}$ 消费级显卡** |
| **70B** | 全参数微调（BF16 + FP32 AdamW） | $140.0\text{ GB}$（可训练） | $+980.0\text{ GB}$ | **$1{,}120.0\text{ GB}$** | $2\times 8\times 80\text{GB}$ A100（16 卡节点） |
| **70B** | **LoRA（BF16 基座，$r=16$）** | $140.0\text{ GB}$（冻结） | $6.72\text{ GB}$ | **$146.7\text{ GB}$** | $2\times 80\text{GB}$ A100 |
| **70B** | **QLoRA（NF4 + DQ，$r=16$）** | **$36.1\text{ GB}$**（冻结） | $6.72\text{ GB}$ | **$42.8\text{ GB}$** | **$1\times 48\text{GB}$ A6000 / $1\times 80\text{GB}$ A100** |

**震撼的工程结论**：仅靠 LoRA，静态显存就相比全参数微调降低了 **$7.6\times$**；进一步叠加 **QLoRA** 后，静态显存更是骤降 **$26\times$**——单张 48GB/80GB GPU 即可微调 70B 级大模型，同时在下游基准上保持与 16-bit 全参数微调几乎一致的精度！

### 4.3 QLoRA 三大底层系统创新剖析（Dettmers et al., 2023）

为什么普通 INT4 量化微调容易精度崩塌，而 QLoRA（由本课程联合主讲人 Tim Dettmers 团队提出）却能几乎无损？核心在于三项硬件-统计联合设计：

#### 1. 4-bit NormalFloat（NF4）：面向正态权重的信息论最优数据类型

大量实证表明，预训练神经网络的权重张量在经过分块归一化后高度服从零均值正态分布 $\mathcal{N}(0, \sigma^2)$。均匀 INT4 量化在稀疏的尾部浪费了大量编码码点，而在高密度的零点附近分辨率不足。

**NF4 的分位量化（Quantile Quantization）构造法**：
利用标准正态分布 $\mathcal{N}(0, 1)$ 的逆累积分布函数（分位函数）$Q_X(p) = \Phi^{-1}(p)$，构造 $2^4 = 16$ 个**等概率质量**的量化码点，使得每个 4-bit 桶落入的权重数量在期望上完全相等：

$$q_i = \frac{1}{2} \left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$

为了确保数字 $0$ 拥有**零量化误差的精确表示**（对 ReLU/Padding/稀疏权重至关重要），NF4 将正负半轴非对称切分为：负半轴取 7 个分位点、正半轴取 8 个分位点、外加精确零点 $0$（共 $7 + 1 + 8 = 16$ 个码点），再整体归一化至 $[-1, 1]$ 区间，固化为一个 16 元素的硬件友好查表（LUT）。量化时将权重张量划分为大小为 $B_1 = 64$ 的小块（Block-wise Quantization），每块计算绝对最大值缩放因子 $c_1 = \max_{j \in \text{block}} |w_j|$，再将 $w_j / c_1$ 映射到最近的 NF4 码点索引（4 bit）。

#### 2. 双重量化（Double Quantization, DQ）：压缩量化常数本身的元数据开销

细粒度分块（$B_1 = 64$）虽然大幅抑制了离群值（Outliers）造成的量化误差，但每个块都必须存一个 FP32 缩放因子 $c_1^{\text{FP32}}$，其平摊到每个原始权重上的元数据开销为：

$$\text{Overhead}_{\text{single}} = \frac{32\text{ bit}}{64\text{ params}} = 0.5\text{ bit/param}$$

双重量化提出对这些第一级缩放因子 $c_1^{\text{FP32}}$ **再执行一次 8-bit 块量化**（第二级块大小 $B_2 = 256$，使用 FP8 存第一级缩放因子，FP32 存第二级缩放因子 $c_2^{\text{FP32}}$）。此时每参数元数据开销降至：

$$\text{Overhead}_{\text{double}} = \frac{8\text{ bit}}{64} + \frac{32\text{ bit}}{64 \times 256} = 0.125 + 0.00195 \approx 0.127\text{ bit/param}$$

每个参数净省 $0.373\text{ bit}$——对 65B/70B 模型而言，仅这一项就凭空省出约 **$3.2\text{ GB}$ 显存**，且几乎零精度损失！

#### 3. 存储精度与计算精度分离 + 分页优化器（Paged Optimizers）

QLoRA 的前向与反向传播遵循严格的**“低精度存储 + 高精度即时反量化计算”**流水线：

$$Y^{\text{BF16}} = X^{\text{BF16}} \cdot \underbrace{\operatorname{dequant}\!\left(\operatorname{dequant}(c_2^{\text{FP32}}, c_1^{\text{FP8}}),\ W^{\text{NF4}}\right)}_{\text{片上 SRAM/寄存器内即时还原为 BF16}} + \frac{\alpha}{r} X^{\text{BF16}} (A^{\text{BF16}})^\top (B^{\text{BF16}})^\top$$

- 基座权重在 HBM 显存中永远保持 4-bit NF4 形态，仅在算子加载到 GPU 片上执行 GEMM 的瞬间即时反量化为 BF16，用完即弃；
- 反向传播仅计算 BF16 的 LoRA 梯度 $\nabla_A, \nabla_B$（同时通过即时反量化的 $W^{\text{BF16}}$ 计算 $\nabla_X$ 传回前层）；
- **分页优化器（Paged Optimizers）**：借助 NVIDIA Unified Memory 机制，当训练遇到超长序列导致激活显存瞬时尖峰时，自动将优化器状态页（Page）透明换出至主机 CPU RAM，在 `optimizer.step()` 需要更新参数时再按需换回 GPU，彻底消除长序列微调的偶发 OOM。

---

## 5. 多租户 LoRA 并发服务系统（S-LoRA / Punica）

回到 Slide 14 提出的工业界核心难题：**“How do we ship domain specific model variants?”**

在企业级 MaaS（Model-as-a-Service）平台中，成百上千个客户基于同一个开源基座（例如 Llama-3 70B）各自微调了专属 LoRA（金融风控 LoRA、医疗问诊 LoRA、法律合同 LoRA、代码补全 LoRA 等）。如果把每个 LoRA 离线合并成独立模型部署，1000 个客户就需要 $1000 \times 140\text{ GB} = 140\text{ TB}$ 显存，完全不可行；而如果在线单请求串行切换 `merge/unmerge`，又会破坏 Continuous Batching 批处理吞吐。

现代多租户推理引擎（代表系统：**Punica** 与 **S-LoRA**）通过**“共享基座 GEMM + 分组低秩融合算子 + 统一分页显存池”**彻底解决了这一难题。

### 5.1 异构批处理数学拆分与 SGMV / MBGMV 算子

设当前推理 Batch 包含 $B$ 个并发请求（Decode 步每个请求 1 个 Token 向量 $x_i \in \mathbb{R}^{1 \times d_{\text{in}}}$），其中第 $i$ 个请求绑定第 $k(i)$ 号 LoRA 适配器 $(A_{k(i)}, B_{k(i)})$，且不同适配器的秩 $r_{k(i)}$ 允许各不相同（如 $r=8, 16, 32$ 混布）：

```text
  异构请求 Batch X = [x_1 (LoRA #1), x_2 (LoRA #1), x_3 (LoRA #2), x_4 (LoRA #3)]
          │
          ├───────────────────────────────────────────────────┐
          ▼                                                   ▼
  ┌──────────────────────────┐                   ┌───────────────────────────┐
  │   共享基座 GEMM (统一大核) │                   │ 分组低秩内核 SGMV / MBGMV  │
  │   H_base = X @ W_0^T     │                   │ 按 Adapter ID 聚合索引：   │
  │   (吃满 Tensor Core 算力) │                   │  • [x_1, x_2] -> A_1, B_1 │
  └────────────┬─────────────┘                   │  • [x_3]      -> A_2, B_2 │
               │                                 │  • [x_4]      -> A_3, B_3 │
               │                                 └─────────────┬─────────────┘
               ▼                                               ▼
              ( + ) ◀──────────────────────────────────────────┘
               │
               ▼
         批输出 Y = H_base + ΔY（各请求获得专属领域输出）
```

数学上，输出矩阵的第 $i$ 行可分解为共享主项与租户定制增量项：

$$y_i = \underbrace{x_i W_0^\top}_{\text{全 Batch 合并为单次大 GEMM}} + \underbrace{\frac{\alpha_{k(i)}}{r_{k(i)}} \bigl(x_i A_{k(i)}^\top\bigr) B_{k(i)}^\top}_{\text{Segmented Gather Matrix-Vector (SGMV)}}$$

**为什么必须定制 CUDA 融合算子 SGMV / MBGMV，而不能用 Python for-loop 逐个适配器调 PyTorch？**
1. **消除 Kernel Launch 开销**：若 Batch 中有 64 个不同租户，循环发起 $64 \times 2 = 128$ 次极小规模的 cuBLAS GEMV，CUDA 核函数启动延迟将远超计算本身；
2. **SGMV（Punica）与 MBGMV（S-LoRA）单核融合**：通过维护段指针数组（Segment Offset）与适配器显存页表，在**单次 CUDA Kernel 启动**中，不同 Thread Block 并行处理不同租户的 $(x_i A_k^\top)$ 与乘 $B_k^\top$ 操作，并直接将中间极小维度向量（长度 $r \le 64$）保留在 Shared Memory / 寄存器中，大幅减少 HBM 往返读写。

### 5.2 统一分页显存管理（Unified Paging, S-LoRA）

在动态负载下，不同请求的 KV Cache 长度不断增长，且各租户的 LoRA 适配器秩 $r_k$ 各异。如果把 KV Cache 和 LoRA 权重放在两块割裂的显存区，极易造成严重内存碎片与 OOM。

**S-LoRA 的核心系统设计**：
- 将剩余显存统一划分为固定尺寸的**统一内存页（Unified Memory Pool）**，每个页大小设计为与隐藏维度 $H$ 对齐；
- **KV Cache** 与 **动态活跃 LoRA 权重块（$A_k, B_k$ 的行切片）**共用同一套页表分配器，彻底消除外部碎片；
- 所有数千个租户的 LoRA 权重常驻大容量 CPU 主存（1000 个 $r=16$ 的 7B LoRA 总计仅 $\sim 80\text{ GB}$ CPU 内存），调度器按当前 Batch 所需集合通过异步 PCIe DMA 将活跃 LoRA 预取到 GPU 统一页池中，实现**单张 A100 同时高吞吐服务数千个定制 LoRA 适配器**！

---

## 6. 多模态嵌入空间映射与 XGrammar 受限解码引擎

### 6.1 多模态视觉 Token 映射（LLaVA / MiniGPT-4）的系统账本

Slide 17 展示了在 `token embeddings` 接口直接将纯文本 LLM 升级为视觉-语言大模型（VLM）的范式：

![Lecture 22 Slide 17：LLaVA 与 MiniGPT-4 的多模态视觉 Token 嵌入映射架构及“极限熨烫”视觉问答示例](/assets/images/lec22_s17.png)

以 **LLaVA-1.5** 为例追踪完整张量维度变换：
1. **图像编码（Frozen CLIP ViT-L/14）**：输入分辨率 $336 \times 336 \times 3$ 的图像被切分为 $(336/14)^2 = 24 \times 24 = 576$ 个图像块（Patches），经 ViT 编码输出视觉特征矩阵 $Z_v \in \mathbb{R}^{576 \times 1024}$；
2. **模态投影器（Projector）**：经过轻量的两层 MLP（`Linear(1024, 4096) -> GELU -> Linear(4096, 4096)`）将视觉特征映射到 LLM 词嵌入维度，得到 $H_v \in \mathbb{R}^{576 \times 4096}$；
3. **序列拼接**：将 576 个“视觉 Token”嵌入与 $L_{\text{text}}$ 个文本 Token 嵌入沿序列维度拼接，组成 $H_{\text{in}} \in \mathbb{R}^{(576 + L_{\text{text}}) \times 4096}$ 直接送入 Transformer Decoder。

**系统训练与推理启示**：
- **两阶段解耦训练**：第一阶段（特征对齐预训练）**完全冻结 ViT 与 LLM**，仅训练几百万参数的 MLP Projector，让视觉嵌入落入 LLM 可读的语义流形；第二阶段（视觉指令微调）解冻 Projector + LLM（或结合 LoRA），用多模态指令数据微调出类似幻灯片中“极限熨烫”场景的深度常识推理能力。
- **推理 Prefill 成本账**：单张高清图像（如动态分块 AnyRes 切为 5 个子图）可产生高达 $5 \times 576 = 2{,}880$ 个视觉 Token，直接推高 Prefill 阶段的 $O(L^2)$ 注意力计算与 KV Cache 占用——这也是后续多模态推理系统大力研究视觉 Token 压缩（如 Q-Former、Pixel Shuffle、Token Merging）的根本动因。

### 6.2 Logits 后处理与 XGrammar 受限解码系统剖析

在 Agent 工具调用、结构化 JSON 提取与 SQL 生成场景中，即便微调过模型，自由采样依然存在极小概率生成非法语法（如漏掉右括号或未转义引号）导致下游程序崩溃。通过在 Logits 层注入语法掩码 $M_t \in \{0, -\infty\}^{|V|}$：

$$\tilde{z}_t = z_t + M_t, \qquad P(y_t = v \mid y_{<t}) = \operatorname{softmax}(\tilde{z}_t)_v$$

可以**从数学上保证 100% 严格符合上下文无关文法（CFG）**。但正如 Slide 19–21 指出的，朴素实现面临严峻的 **CPU-GPU 速度失配危机**：
- 现代 LLM（如 Llama-3 / Qwen-2.5）词表规模 $|V| \approx 128{,}000 \sim 152{,}000$；
- 经 TensorRT-LLM / vLLM / MLC-LLM 优化后，单步 GPU Decode 延迟可低至 **$5\text{–}15\text{ ms}$**；
- 如果 CPU 在每一步解码时对全部 128K Token 逐个模拟下推自动机（Pushdown Automaton, PDA）状态转移，耗时可达 $30\text{–}100\text{ ms}$，**GPU 大部分时间都在空等 CPU 计算掩码！**

**XGrammar 引擎的三大核心加速机制（Slide 21 深度展开）**：

```text
  [离线语法编译期 (一次执行)]
   CFG 语法定义 (如 JSON Schema)
        │
        ▼  按解析栈顶局部规则扫描全词表 |V| = 128K
   ┌────────────────────────────────────────────────────────────┐
   │  > 99% 上下文无关 Token  ──▶ 预编译为紧凑压缩位图 (Bitmask)  │
   │  <  1% 上下文相关 Token  ──▶ 记录极短的运行时校验候选子集     │
   └────────────────────────────────────────────────────────────┘

  [在线解码流水线 (CPU-GPU 异步重叠)]
   GPU 时间轴： |== Step t Forward (10 ms) ==| Apply Mask | Sample |== Step t+1 Forward ==|
   CPU 时间轴： | Lookup Precompiled Mask + Check <1% Outlier (<0.05 ms) | ──▶ DMA Bitmask
```

1. **词表二分：上下文无关（>99%）vs 上下文相关（<1%）**：
   - 在解析 JSON 或编程语言时，一个 Token 是否合法绝大多数时候只取决于**当前解析栈顶的局部语法规则**（例如正处于字符串内部、数字内部或关键字前缀），不依赖弹出栈顶后父规则的状态。XGrammar 在编译期直接为每个局部规则状态预先算好这 >99% Token 的合法性位图缓存（Adaptive Token Mask Cache），运行时仅需 $O(1)$ 查表；
   - 仅当某个 Token 跨越规则边界（例如引号 `"` 结束了当前字符串、或 `}` 结束了当前对象并触发退栈），其合法性才依赖更深的栈上下文。这类**上下文相关 Token 占比不足 1%**，运行时仅需对这一极小子集执行增量 PDA 检查，既保证对任意复杂递归 CFG 的 **100% 完备性**，又将单步计算量压缩 **$100\times$ 以上**。
2. **持久执行栈（Persistent Execution Stack）**：
   - 面对语法歧义（多条并行解析路径）与回溯，XGrammar 用带引用计数的持久树形栈替代深拷贝栈，实现 $O(1)$ 路径分叉与回滚，避免内存爆炸。
3. **CPU-GPU 异步重叠执行（Overlap）**：
   - 当 GPU 执行第 $t$ 步的 Transformer 层前向计算时，CPU 异步根据第 $t-1$ 步刚刚采样的 Token 推进 PDA 状态、查表并校验 <1% 例外 Token，生成紧凑 Bitmask（128K 词表仅占 $128{,}000 / 8 = 16\text{ KB}$！），在 GPU 完成 LM Head 投影前即通过极轻量的位掩码内核写入 $-\infty$，实现**端到端几乎零延迟开销的结构化解码**。

---

## 7. 深度推导与工程自测题

{% details 深度推导 1：为什么 LoRA 不能将 A 和 B 同时初始化为 0？第一步与第二步梯度流精确追踪 %}
**问题**：既然 LoRA 要求在训练起点 $t=0$ 满足 $\Delta W = \frac{\alpha}{r} B A = 0$，为什么不能直接设 $A = 0, B = 0$，而必须采用非对称初始化（$A \sim \mathcal{N}(0, \sigma^2),\ B = 0$）？

**逐步推导**：
记前向传播为 $Y = X W_0^\top + s X A^\top B^\top$，其中 $s = \frac{\alpha}{r}$，上游损失梯度为 $G_Y = \frac{\partial \mathcal{L}}{\partial Y}$。根据矩阵求导公式：
$$\frac{\partial \mathcal{L}}{\partial B} = s \cdot G_Y^\top X A^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = s \cdot B^\top G_Y^\top X$$

1. **若同时初始化 $A^{(0)} = 0$ 且 $B^{(0)} = 0$**：
   代入梯度公式得：
   $$\left.\frac{\partial \mathcal{L}}{\partial B}\right|_{t=0} = s \cdot G_Y^\top X \cdot \mathbf{0} = \mathbf{0}, \qquad \left.\frac{\partial \mathcal{L}}{\partial A}\right|_{t=0} = s \cdot \mathbf{0} \cdot G_Y^\top X = \mathbf{0}$$
   因此无论迭代多少步，始终有 $A^{(t)} = 0,\ B^{(t)} = 0$，形成**永久性鞍点死锁**，旁路永远无法学习！

2. **若采用非对称初始化 $A^{(0)} \neq 0$（随机正态/Kaiming），$B^{(0)} = 0$**：
   - **第 0 步前向**：$\Delta W^{(0)} = s B^{(0)} A^{(0)} = 0$，输出严格等于预训练模型 $X W_0^\top$；
   - **第 0 步反向**：$G_A^{(0)} = 0$，但 **$G_B^{(0)} = s G_Y^\top X (A^{(0)})^\top \neq 0$**，于是 SGD/Adam 更新后得到 $B^{(1)} = -\eta G_B^{(0)} \neq 0$；
   - **第 1 步反向**：由于此时 $B^{(1)} \neq 0$，代入得 $G_A^{(1)} = s (B^{(1)})^\top G_Y^\top X \neq 0$，自此 $A$ 与 $B$ 双双进入正常非零梯度流！
   - （思考延伸：对称地设 $A = 0, B \sim \mathcal{N}(0, \sigma^2)$ 同样可打破死锁；实际工程常用 $B=0$ 而非 $A=0$，二者在梯度动力学上有细微的尺度与特征空间投影差异，详见 LoRA+ / Hayou et al. 的分析。）
{% enddetails %}

{% details 深度推导 2：70B 模型在单张 80GB A100 上的微调方案选型与显存精算 %}
**场景**：你需要在一张 **80 GB A100 GPU** 上微调一个 **70B 参数**的开源大语言模型（序列长度 $L=2048$，微批大小 $B=1$，隐藏维度 $d=8192$，层数 $N_{\text{layer}}=80$）。请通过字节级计算说明：
1. BF16 LoRA（$r=16$，全部线性层可训练参数约 $420\text{M}$）能否放下？
2. QLoRA（NF4 + 双重量化，同样 $r=16$）总静态显存是多少？剩余多少显存留给激活与 KV/临时缓冲区？

**逐步计算**：
1. **检查 BF16 LoRA**：
   - 冻结的 70B BF16 基座权重：$70 \times 10^9 \times 2\text{ B} = 140\text{ GB}$；
   - 仅基座权重本身就已超过 80 GB 单卡容量（$140\text{ GB} > 80\text{ GB}$），因此 **BF16 LoRA 在单张 80GB A100 上直接 OOM，至少需要 2 张 80GB 卡**。
2. **检查 QLoRA（NF4 + Double Quantization）**：
   - 4-bit NF4 权重本体：$70 \times 10^9 \times 0.5\text{ B} = 35.0\text{ GB}$；
   - 双重量化（$B_1=64, B_2=256$）缩放元数据：$70 \times 10^9 \times \frac{0.127}{8}\text{ B} \approx 1.11\text{ GB}$；
   - 冻结基座合计：$35.0 + 1.11 = 36.11\text{ GB}$；
   - $420\text{M}$ LoRA 参数在混合精度 AdamW 下的权重 + 梯度 + FP32 Master + $m, v$ 状态（$16\text{ B/param}$）：$0.42 \times 10^9 \times 16\text{ B} = 6.72\text{ GB}$；
   - **静态总显存**：$36.11 + 6.72 \approx \mathbf{42.83\text{ GB}}$。
   - **剩余可用显存**：$80 - 42.83 \approx \mathbf{37.17\text{ GB}}$！配合 **Gradient Checkpointing**（仅在每层边界保存输入激活 $B \cdot L \cdot d \cdot 2\text{ B} = 1 \times 2048 \times 8192 \times 2\text{ B} = 32\text{ MB/layer}$，80 层总计仅 $2.56\text{ GB}$），外加 FlashAttention 与 CUDA 工作空间，可非常从容地在单张 80GB A100（甚至 48GB A6000 配合 Paged AdamW）上完成 70B 模型微调！
{% enddetails %}

{% details 深度思考 3：生产部署中，何时应离线合并 LoRA 权重，何时应采用 SGMV 多租户动态服务？ %}
**核心权衡分析**：

1. **应采用离线权重合并（$W' = W_0 + \frac{\alpha}{r}BA$）的场景**：
   - **单一业务/大流量专线模型**（例如全公司统一的单一客服模型或代码补全模型）；
   - 合并后模型张量拓扑与原基座 100% 一致，可无缝接入 vLLM / TensorRT-LLM / FP8 量化推理引擎，**零额外算子调用、零额外显存占用、零延迟增加**；
   - 注意：若基座计划部署为 **W4A16（如 AWQ/GPTQ）低比特量化模型**，必须先在高精度（FP16/BF16）下合并 $W' = W_0 + \frac{\alpha}{r}BA$，**再对合并后的 $W'$ 执行校准与量化**，切不可粗暴地把 FP16 LoRA 强行叠加量化误差。

2. **应采用 S-LoRA / Punica 动态多租户服务（SGMV 融合内核）的场景**：
   - **长尾多租户 SaaS 平台**（同一集群同时托管几十至数千个客户专属 Adapter，单个 Adapter 流量稀疏且突发性强）；
   - **同卡混布不同任务 LoRA**（例如同一个 Agent 请求流在第一步用规划 LoRA、第二步用工具调用 LoRA、第三步用摘要 LoRA）；
   - **需要秒级热更新与 A/B 灰度测试**：无需重启推理服务或重新切分大模型权重，只需将数 MB 级新 Adapter 权重注册进统一页池即可生效。
   - **系统开销边界**：只要单层 $r \ll d$（例如 $r \le 64, d = 4096$），SGMV 的额外访存与算力通常仅占共享基座 GEMM 的 $5\%\text{–}15\%$，却换来了**数十倍至数百倍的显存复用率提升**。
{% enddetails %}
