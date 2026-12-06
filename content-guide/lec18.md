本精学导读面向 **Lecture 18（Transformers Implementation）**，将课堂幻灯片（GPU 存储层次与 FlashAttention）与现场编程 Notebook（从单头自注意力到多头注意力、完整 Transformer Block 与高效变体分析）打通，重点补齐课堂中一带而过的四大硬核工程主线：**批量多头注意力的张量形状与内存视图变换**、**Pre-Norm 与 Post-Norm 残差模块的梯度流推导**、**自回归因果掩码与增量解码一致性校验**，以及 **FlashAttention 分块 Online Softmax 的完整数学证明与 HBM IO 账本**。

---

## 一、系统上下文与学习地图

在 CMU 10-414/714 的课程体系中，Lecture 18 处于“算法原语 → 硬件加速 → 大模型系统”的关键枢纽位置：

```text
[L10/L12 CPU Cache & GPU Shared Memory Tiling] ──┐
                                                  ├──▶ [L18 Transformer 工程实现 & FlashAttention] ──▶ [L19 大模型显存与分布式训练]
[L17 Transformer 理论架构 & 自回归语言模型] ──────┘                     │
                                                                       ▼
                                                            [HW4 Needle 后端集成与语言模型]
```

从系统工程师的视角看，把论文里的公式 $\mathrm{softmax}(QK^T/\sqrt{d})V$ 落成工业级正确且高速的代码，必须跨过四道核心关卡：

| 工程关卡 | 解决的核心瓶颈 | 涉及的底层原语 / 硬件机制 |
| :--- | :--- | :--- |
| **1. 批量多头维度编排** | 多样本 $\times$ 多头并行计算独立注意力矩阵 | 真正的 Batched MatMul（BMM）、`reshape`/`swapaxes` 步长视图 |
| **2. 归一化与残差布局** | 深层 Transformer 训练初期的梯度爆炸与收敛稳定性 | Post-Norm vs Pre-Norm 梯度流、RMSNorm、Final LN |
| **3. 因果掩码与自回归校验** | 防止训练期未来 token 信息泄漏、确保训练与推理严格等价 | 上三角 $-\infty$ 掩码、未来扰动零梯度检验、Prefill vs KV Cache 增量等价 |
| **4. 突破 HBM 内存墙** | $O(T^2)$ 注意力矩阵读写受限于 HBM ~700 周期高延迟 | GPU SM SRAM 分块（Tiling）+ Online Softmax 单遍重标定融合 |

---

## 二、批量多头注意力（Batched Multi-Head Attention）深度剖析

### 2.1 为什么 Transformer 第一次真正需要 Batched MatMul（BMM）？

在 MLP、卷积网络（`im2col`）与 RNN 中，即便输入是批量张量，**右侧权重矩阵 $W$ 在所有样本间是共享的**。设批量大小为 $N$，样本 $i$ 的局部展开矩阵为 $X^{(i)} \in \mathbb{R}^{M \times K}$，共享权重为 $W \in \mathbb{R}^{K \times D}$，则只需将 $N$ 个样本沿行维零拷贝合并（`reshape(N * M, K)`），即可化归为**单次 2D GEMM**：

$$\underbrace{\begin{bmatrix} X^{(1)} \\ X^{(2)} \\ \vdots \\ X^{(N)} \end{bmatrix}}_{(NM) \times K} \underbrace{W}_{K \times D} = \underbrace{\begin{bmatrix} X^{(1)} W \\ X^{(2)} W \\ \vdots \\ X^{(N)} W \end{bmatrix}}_{(NM) \times D}.$$

但在多头自注意力中，**左右两个操作数都随批量维 $n \in \{0,\dots,N-1\}$ 和头维 $h \in \{0,\dots,H-1\}$ 独立变化**：

$$S^{(n,h)} = K^{(n,h)} \left(Q^{(n,h)}\right)^T \in \mathbb{R}^{T \times T}, \qquad O^{(n,h)} = A^{(n,h)} V^{(n,h)} \in \mathbb{R}^{T \times d_h}.$$

这里不存在共享右矩阵，因此无法通过行堆叠合并为一次 2D GEMM，必须在底层的 C++/CUDA 后端提供**批量矩阵乘法（Batched MatMul）**，并行发射 $N \cdot H$ 组独立矩阵乘任务（在 cuBLAS 中对应 `cublasGemmStridedBatchedEx`）。在 NumPy/PyTorch 中，`@` 算子对维数 $>2$ 的张量自动将前导维度视为批量维，仅对最后两维 `(-2, -1)` 执行矩阵乘。

### 2.2 全流程张量形状与内存视图变换追踪

记批量大小为 $N$、序列长度为 $T$、模型总维度为 $d$、注意力头数为 $H$、单头维度为 $d_h = d / H$（要求 $H \mid d$）。下面逐行拆解 Notebook 中的 `multihead_attention` 实现：

```text
输入 X: (N, T, d)   [连续行主序，stride = (T*d, d, 1)]
   │
   ├─ 1) 融合线性投影 X @ W_KQV，其中 W_KQV: (d, 3d)
   │     └─► 输出: (N, T, 3d)  [2D GEMM 等价：reshape(N*T, d) @ (d, 3d)]
   │
   ├─ 2) 沿最后一维三等分 np.split(..., 3, axis=-1)
   │     └─► K, Q, V 各自形状: (N, T, d)
   │         [注意：切分后每个切片沿最后一维步长仍为 1，但行步长为 3d，是非连续视图！]
   │
   ├─ 3) 拆分多头维 reshape(N, T, H, d_h)
   │     └─► 形状: (N, T, H, d_h)
   │         [注：因为前一步 split 返回了非连续视图，NumPy 在此步会自动执行一次拷贝以生成连续布局]
   │
   ├─ 4) 交换时间步维 T 与头维 H：swapaxes(1, 2)
   │     └─► 形状: (N, H, T, d_h)  [纯元数据零拷贝！stride 从 (T*d, d, d_h, 1) 变为 (T*d, d_h, d, 1)]
   │
   ├─ 5) 批量缩放点积：K @ Q.swapaxes(-1, -2) / sqrt(d_h) + mask
   │     ├─ K:                 (N, H, T, d_h)
   │     ├─ Q.swapaxes(-1,-2): (N, H, d_h, T)   [纯元数据零拷贝]
   │     ├─ BMM 结果:          (N, H, T, T)     [共 N*H 组独立的 (T, d_h) × (d_h, T)]
   │     └─ + mask (T, T):     广播至 (1, 1, T, T) 后逐元素相加
   │
   ├─ 6) 行归一化：attn = softmax(..., axis=-1)
   │     └─► 形状: (N, H, T, T)   [每一行之和为 1]
   │
   ├─ 7) 加权聚合：attn @ V
   │     ├─ attn: (N, H, T, T)
   │     ├─ V:    (N, H, T, d_h)
   │     └─► 输出: (N, H, T, d_h)  [共 N*H 组独立的 (T, T) × (T, d_h)]
   │
   ├─ 8) 合并多头：.swapaxes(1, 2).reshape(N, T, d)
   │     ├─ swapaxes(1, 2): (N, T, H, d_h)  [非连续视图]
   │     └─ reshape(N, T, d): (N, T, d)     [必须触发物理重排 copy/compact！PyTorch 中写作 .transpose(1,2).contiguous().view(N,T,d)]
   │
   └─ 9) 输出投影：@ W_out，其中 W_out: (d, d)
         └─► 最终输出 Y: (N, T, d)
```

<div class="callout" markdown="1">
**关键避坑指南：为什么 Notebook 写的是 `K @ Q.swapaxes(-1, -2)` 却能与 PyTorch 数值完全一致？**

细心的读者一定会发现：主流 Transformer 论文（Vaswani et al., 2017）写作 $\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_h}}\right)V$，而本讲 Notebook 却写作 `K, Q, V = np.split(X @ W_KQV, 3, axis=-1)` 后再算 `K @ Q.swapaxes(-1, -2)`，**两者竟然与 PyTorch `nn.MultiheadAttention` 误差为 $10^{-7}$**！原因在于“负负得正”的记号对应：

1. PyTorch `nn.MultiheadAttention.in_proj_weight` 的行排列顺序严格是 **`[W_Q; W_K; W_V]`**（Q 在前、K 在中、V 在后），形状为 $(3d, d)$。
2. 转置后 `W_KQV = in_proj_weight.T` 的列块依次是 $[W_Q^T,\; W_K^T,\; W_V^T]$。
3. Notebook 代码将第一块命名为 `K`（实际上装的是 PyTorch 的 $Q_{\text{pt}}$），第二块命名为 `Q`（实际上装的是 PyTorch 的 $K_{\text{pt}}$），第三块为 `V`。
4. 因此代码计算的 `K @ Q.swapaxes(-1, -2)` 在数值上**严格等于** $Q_{\text{pt}} K_{\text{pt}}^T$，因果掩码 $M$（上三角为 $-\infty$）也恰好屏蔽掉了“当前查询位置 $i$ 看到未来键位置 $j > i$”的注意力权重！

工程中强烈建议统一采用 $Q$ 在前、$K$ 在后（`Q, K, V = split(...)`，算 `Q @ K^T`）的业界标准命名，避免在实现交叉注意力（Cross-Attention，$Q$ 与 $K, V$ 来源不同）或 KV Cache 时发生维度错位！
</div>

### 2.3 用 `einsum` 与 `einops` 重写多头注意力（对应 Slide 3）

手写多层 `reshape` + `swapaxes` 极易因轴序写错引入静默 Bug（例如把 `(N, T, H, d_h)` 误 `reshape` 为 `(N, H, T, d_h)`，形状相同但数值完全错乱！）。Slide 3 强调使用 `einops` + `einsum` 显式标注语义轴名：

```python
from einops import rearrange
import torch

def mha_einops(X, mask, heads, W_QKV, W_out):
    # X: (b, t, d), W_QKV: (d, 3*d), mask: (t, t)
    qkv = torch.einsum("btd, dk -> btk", X, W_QKV)
    # 显式拆出 (3, heads, d_h)，杜绝 reshape 轴序错位
    q, k, v = rearrange(qkv, "b t (three h dh) -> three b h t dh", three=3, h=heads)
    scores = torch.einsum("bhid, bhjd -> bhij", q, k) / (q.shape[-1] ** 0.5) + mask
    attn = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhij, bhjd -> bhid", attn, v)
    out = rearrange(out, "b h t dh -> b t (h dh)")
    return torch.einsum("btd, do -> bto", out, W_out), attn
```

### 2.4 多头注意力反向传播（Backward Pass）完整梯度形状推导

若要在自研自动微分框架（如 Needle HW4）中验证或手写融合反向算子，必须清楚每一步的伴随梯度（Adjoint）矩阵乘结构。设上游输出梯度为 $\bar{O} = \frac{\partial \mathcal{L}}{\partial O} \in \mathbb{R}^{N \times H \times T \times d_h}$（已从最终输出 $\bar{Y} \in \mathbb{R}^{N \times T \times d}$ 反向穿过 $W_o$ 与多头合并），记 $S = \frac{QK^T}{\sqrt{d_h}} + M$、$A = \mathrm{softmax}(S)$、$O = A V$：

1. **对 $V$ 与 $A$ 的梯度**（批量矩阵乘反向）：
   $$\bar{V} = A^T \bar{O} \in \mathbb{R}^{N \times H \times T \times d_h}, \qquad \bar{A} = \bar{O} V^T \in \mathbb{R}^{N \times H \times T \times T}.$$
2. **反向穿过逐行 Softmax**：对第 $i$ 行，已知 $\frac{\partial A_{ij}}{\partial S_{ik}} = A_{ij}(\delta_{jk} - A_{ik})$，由此得到极为简洁的逐元素形式：
   $$\bar{S}_{ij} = A_{ij} \left( \bar{A}_{ij} - \sum_{k=1}^{T} A_{ik} \bar{A}_{ik} \right).$$
   用矩阵记号写作（$\odot$ 为逐元素乘，按行求和后广播）：
   $$\bar{S} = A \odot \left( \bar{A} - \mathrm{sum}\left(A \odot \bar{A},\; \text{axis}=-1,\; \text{keepdims=True}\right) \right) \in \mathbb{R}^{N \times H \times T \times T}.$$
   注意：掩码位置 $M_{ij} = -\infty$ 处 $A_{ij} = 0$，因此 $\bar{S}_{ij} = 0$，未来位置的梯度自动清零！
3. **对 $Q$ 与 $K$ 的梯度**：
   $$\bar{Q} = \frac{1}{\sqrt{d_h}} \bar{S} K \in \mathbb{R}^{N \times H \times T \times d_h}, \qquad \bar{K} = \frac{1}{\sqrt{d_h}} \bar{S}^T Q \in \mathbb{R}^{N \times H \times T \times d_h}.$$

观察可见，前向包含 2 次核心 BMM（$QK^T$ 与 $AV$），反向包含 4 次核心 BMM（$A^T\bar{O}$、$\bar{O}V^T$、$\bar{S}K$、$\bar{S}^TQ$），这正是大模型训练中注意力反向计算量约为前向 2 倍的直接数学根源。

---

## 三、Pre-Norm vs Post-Norm Transformer Block 深度对比

Notebook 中实现的 `transformer(...)` 与 PyTorch `nn.TransformerEncoderLayer` 默认设置均为 **Post-Norm**（原始 Vaswani et al., 2017 结构），但当今几乎所有大语言模型（GPT-2/3、LLaMA 1–3、Mistral、Qwen、DeepSeek）都全面转向了 **Pre-Norm**。

### 3.1 架构图与前向方程对比

```text
          Post-Norm（原始论文 / Notebook 实现）                      Pre-Norm（现代 LLM 标准架构）

                    输入 x_l                                                输入 x_l
                       │                                                       │
           ┌───────────┤                                           ┌───────────┤
           │           ▼                                           │           ▼
           │    [ Multi-Head Attn ]                                │      [ LayerNorm ]
           │           │                                           │           │
           └───► ( + 残差相加 )                                     │           ▼
                       │                                           │    [ Multi-Head Attn ]
                       ▼                                           │           │
                 [ LayerNorm ]                                     └───► ( + 残差相加 )  ◄── 恒等高速主干
                       │                                                       │
           ┌───────────┤                                           ┌───────────┤
           │           ▼                                           │           ▼
           │    [ FFN (2-layer) ]                                  │      [ LayerNorm ]
           │           │                                           │           │
           └───► ( + 残差相加 )                                     │           ▼
                       │                                           │    [ FFN (2-layer) ]
                       ▼                                           │           │
                 [ LayerNorm ]                                     └───► ( + 残差相加 )  ◄── 恒等高速主干
                       │                                                       │
                    输出 x_{l+1}                                            输出 x_{l+1}
                                                                  （全部 L 层结束后再加 1 个 Final LN）
```

记第 $\ell$ 层的子层函数（Attention 或 FFN）为 $F_\ell(\cdot)$，两者单步更新公式为：

- **Post-Norm**：
  $$x_{\ell+1} = \mathrm{LN}\Big(x_\ell + F_\ell(x_\ell)\Big)$$
- **Pre-Norm**：
  $$x_{\ell+1} = x_\ell + F_\ell\Big(\mathrm{LN}(x_\ell)\Big)$$

### 3.2 梯度流（Gradient Flow）的严格 Jacobian 推导

考虑连续堆叠 $L$ 个子层，计算损失 $\mathcal{L}$ 对底层表示 $x_0$ 的梯度 $\frac{\partial \mathcal{L}}{\partial x_0}$。

**1. Post-Norm 的梯度连乘衰减/放大效应：**
对 $\mathrm{LN}(u) = \frac{u - \mu}{\sqrt{\sigma^2 + \epsilon}}$（初始化时 $\gamma=1,\beta=0$），其 Jacobian 的谱范数尺度约为 $\frac{1}{\sigma_u}$。在初始化阶段，假设 $x_\ell$ 与 $F_\ell(x_\ell)$ 近似独立且均具有单位方差（$\mathrm{Var}(x_\ell) \approx 1,\; \mathrm{Var}(F_\ell(x_\ell)) \approx 1$），则相加后的方差翻倍：$\mathrm{Var}(x_\ell + F_\ell(x_\ell)) \approx 2$，于是 LayerNorm 的缩放因子 $\frac{1}{\sigma} \approx \frac{1}{\sqrt{2}}$。反向穿过 $L$ 个子层时：

$$\frac{\partial x_L}{\partial x_0} = \prod_{\ell=0}^{L-1} \underbrace{\frac{\partial \mathrm{LN}(u_\ell)}{\partial u_\ell}}_{\text{尺度 }\approx \frac{1}{\sqrt{2}}} \left( I + \frac{\partial F_\ell(x_\ell)}{\partial x_\ell} \right).$$

**致命问题**：连乘因子 $\left(\frac{1}{\sqrt{2}}\right)^L$ 使得顶层梯度与底层梯度出现严重尺度失配（靠近输出层的参数梯度方差显著大于底层，或受 $\frac{\partial F_\ell}{\partial x_\ell}$ 波动主导），若不在训练初期施加 **Learning Rate Warmup**，Adam 优化器在最初几百步就会因二阶矩估计偏差导致训练发散！

**2. Pre-Norm 的恒等梯度高速公路：**
将 Pre-Norm 递归展开 $L$ 步：

$$x_L = x_0 + \sum_{\ell=0}^{L-1} F_\ell\big(\mathrm{LN}(x_\ell)\big).$$

对 $x_0$ 求偏导：

$$\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L} \left( I + \sum_{\ell=0}^{L-1} \frac{\partial F_\ell(\mathrm{LN}(x_\ell))}{\partial x_0} \right).$$

**核心优势**：无论网络有多深（$L=32, 80, 128$），始终存在一条不经过任何 LayerNorm 除法缩放的**单位矩阵恒等通路 $I$** 将顶层梯度无损直传至最底层；同时由于每层输入先经过 $\mathrm{LN}$，子层内部梯度尺度天然有界，训练从第 1 步即高度稳定。

### 3.3 工程对比与 Pre-Norm 代码对齐验证

| 对比维度 | Post-Norm | Pre-Norm（现代 LLM 主流） |
| :--- | :--- | :--- |
| **残差主干是否受 LN 阻断** | 是（每层主干必须穿过 LN） | 否（主干为纯粹加法恒等流） |
| **Warmup 依赖性** | 强依赖（无 Warmup 极易发散） | 极弱（初始化即稳定收敛） |
| **深层方差增长问题** | 每层被 LN 重置为 1，无增长 | 残差主干方差随深度呈 $O(\ell)$ 增长，**必须在最后一层后加 Final LN**，并常将残差输出投影 $W_o, W_{\text{ff2}}$ 初始化缩小 $1/\sqrt{2L}$ |
| **深层表示能力（收敛上限）** | 同深度收敛后有时略优（深层分支相对主干占比大） | 极深层时分支相对主干占比 $O(1/\sqrt{\ell})$ 变小，易出现深层冗余；现代架构常辅以 **RMSNorm + SwiGLU + QK-Norm** 补偿 |
| **PyTorch 接口参数** | `nn.TransformerEncoderLayer(..., norm_first=False)`（默认） | `nn.TransformerEncoderLayer(..., norm_first=True)` |

将 Notebook 中的 `transformer` 改为 Pre-Norm 并与 PyTorch `norm_first=True` 验证只需调整两行括号位置：

```python
def transformer_prenorm(X, mask, heads, W_KQV, W_out, W_ff1, W_ff2, eps):
    # Pre-Norm: 先归一化，再进入子层，最后加回原始残差主干
    X_norm1 = layer_norm(X, eps)
    Z = X + multihead_attention(X_norm1, mask, heads, W_KQV, W_out)[0]
    Z_norm2 = layer_norm(Z, eps)
    return Z + relu(Z_norm2 @ W_ff1) @ W_ff2

# 验证：与 PyTorch norm_first=True 完全等价（初始化时 LN 的 gamma=1, beta=0）
# trans_pre = nn.TransformerEncoderLayer(d, heads, dim_feedforward=128,
#                                        dropout=0.0, batch_first=True, norm_first=True)
```

---

## 四、因果掩码与自回归解码一致性验证（Autoregressive Decoding Checks）

自回归语言模型（Decoder-Only Transformer）的核心约束是**因果性（Causality）**：位置 $t$ 的预测分布 $p(x_{t+1} \mid x_{\le t})$ 只能依赖 $0, 1, \dots, t$ 的 token，绝不允许看到任何未来位置 $j > t$ 的信息。

### 4.1 上三角因果掩码的数学构造

Notebook 中使用：

```python
M = torch.triu(-float("inf") * torch.ones(T, T), 1)
```

当 $T = 4$ 时，矩阵 $M$ 为：

$$M = \begin{bmatrix}
0 & -\infty & -\infty & -\infty \\
0 & 0 & -\infty & -\infty \\
0 & 0 & 0 & -\infty \\
0 & 0 & 0 & 0
\end{bmatrix}.$$

在加上 $M$ 并送入逐行 Softmax 后：
- 对于任意 $j > i$，$S_{ij} + M_{ij} = -\infty \implies e^{-\infty} = 0 \implies A_{ij} = 0$。
- 对于任意 $j \le i$，$M_{ij} = 0$，注意力权重正常参与归一化：$\sum_{j=0}^{i} A_{ij} = 1$。
- 因此第 $i$ 行的输出 $O_i = \sum_{j=0}^{i} A_{ij} V_j$ **仅是前 $i+1$ 个值向量的凸组合**。

> **为什么必须是加法掩码 $-\infty$ 而不是乘以 $0$ 掩码？**
> 若在 Softmax 前直接把 $S_{ij}$ 置 $0$，则 $e^0 = 1 \neq 0$，未来位置仍会分走大量注意力权重！若在 Softmax 后再乘 $0$，则行和不再等于 $1$，还必须额外重归一化。在 Softmax 前加 $-\infty$（FP16 下常可用 `-1e4` 或 `-inf` 配合安全 Softmax）是唯一一步到位的精确做法。

### 4.2 工程必做的三项自回归正确性校验（Autoregressive Checks）

在自己实现 Transformer（或改写 FlashAttention / KV Cache）时，仅验证“输出形状正确”远远不够。工业界与 HW4 开发中必须通过以下三项严格回归测试：

#### 校验 1：未来 Token 扰动零泄漏测试（Forward Causal Invariance）
构造两个仅在位置 $t_0$ 之后不同的输入序列 $X$ 与 $X'$（满足 $X_{:, :t_0+1, :} \equiv X'_{:, :t_0+1, :}$，而 $X_{:, t_0+1:, :}$ 替换为大幅随机噪声）。如果因果实现严格无误（包括注意力、LayerNorm、FFN 均不跨时间步混合），则前 $t_0+1$ 个位置的输出必须**逐位一致**：

$$\max_{n,\, t \le t_0,\, c} \left| Y_{n,t,c} - Y'_{n,t,c} \right| = 0.$$

*(注：若不慎使用了跨时间步统计的 BatchNorm，或者掩码矩阵被错误转置成下三角，这项测试会立刻暴露泄漏！)*

#### 校验 2：反向传播因果梯度测试（Backward Causal Jacobian Check）
在自动微分引擎中，对任意选定位置 $t_0$ 的标量损失 $\ell = \sum_c Y_{0, t_0, c}$ 执行反向传播，检查输入梯度 $\frac{\partial \ell}{\partial X_{0, j, :}}$：
- 对所有 $j > t_0$，必须满足 $\left\| \frac{\partial \ell}{\partial X_{0, j, :}} \right\|_\infty = 0$；
- 对 $j \le t_0$，梯度通常非零。

#### 校验 3：全序列并行 Prefill 与逐 Token 增量解码（KV Cache）等价性校验
训练或 Prefill 阶段，我们一次性传入完整序列 $X_{0:T-1}$ 并配合因果掩码 $M \in \mathbb{R}^{T \times T}$ 并行算出所有步的输出 $Y_{\text{full}} \in \mathbb{R}^{N \times T \times d}$。
推理 Decode 阶段，我们每次只输入单个新 token $x_t \in \mathbb{R}^{N \times 1 \times d}$，计算其 $q_t, k_t, v_t$，将 $k_t, v_t$ 追加至缓存 $K_{\text{cache}} = [k_0, \dots, k_t]$、$V_{\text{cache}} = [v_0, \dots, v_t]$，并**无需因果掩码**直接计算：

$$y_t^{\text{inc}} = \left(\mathrm{softmax}\left(\frac{q_t K_{\text{cache}}^T}{\sqrt{d_h}}\right) V_{\text{cache}}\right) W_o.$$

数学上，$y_t^{\text{inc}}$ 与全序列前向输出的第 $t$ 步切片 $Y_{\text{full}}[:, t:t+1, :]$ 必须**完全等价**（仅存在极小浮点累加序差异，FP32 下通常 $< 10^{-5}$）：

```python
import numpy as np

def verify_autoregressive_checks(multihead_fn, N=2, T=16, d=64, heads=4):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((N, T, d)).astype(np.float32)
    W_KQV = rng.standard_normal((d, 3 * d)).astype(np.float32) * 0.1
    W_out = rng.standard_normal((d, d)).astype(np.float32) * 0.1
    M = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)

    # Check 1: 未来 token 扰动零泄漏校验
    t0 = 7
    X_pert = X.copy()
    X_pert[:, t0 + 1:, :] += 100.0  # 大幅扰动未来位置
    Y_ref, _ = multihead_fn(X, M, heads, W_KQV, W_out)
    Y_pert, _ = multihead_fn(X_pert, M, heads, W_KQV, W_out)
    leak_err = np.max(np.abs(Y_ref[:, :t0 + 1, :] - Y_pert[:, :t0 + 1, :]))
    assert leak_err == 0.0, f"检测到未来信息泄漏！max diff = {leak_err}"

    # Check 2: 全序列并行 Prefill 与逐 token 增量 KV Cache 解码等价性
    K_cache, V_cache = [], []
    d_h = d // heads
    for t in range(T):
        x_t = X[:, t:t + 1, :]  # (N, 1, d)
        # 遵循 Notebook 约定：第一块为查询向量，第二块为键向量，第三块为值向量
        q_t, k_t, v_t = np.split(x_t @ W_KQV, 3, axis=-1)
        q_t, k_t, v_t = [a.reshape(N, 1, heads, d_h).swapaxes(1, 2) for a in (q_t, k_t, v_t)]
        K_cache.append(k_t)
        V_cache.append(v_t)
        K_all = np.concatenate(K_cache, axis=2)  # (N, H, t+1, d_h)
        V_all = np.concatenate(V_cache, axis=2)  # (N, H, t+1, d_h)

        scores = (q_t @ K_all.swapaxes(-1, -2)) / np.sqrt(d_h)  # (N, H, 1, t+1)
        scores = scores - scores.max(axis=-1, keepdims=True)
        attn_t = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        y_t = (attn_t @ V_all).swapaxes(1, 2).reshape(N, 1, d) @ W_out

        step_err = np.max(np.abs(y_t - Y_ref[:, t:t + 1, :]))
        assert step_err < 1e-5, f"第 {t} 步增量解码与全序列前向不一致！diff = {step_err}"
    print(f"所有自回归检验通过！leak_err={leak_err:.1e}, max_step_err<{1e-5}")
```

---

## 五、GPU 内存墙与 FlashAttention：Online Softmax 完整推导

### 5.1 从 Slide 5 的 GPU 存储延迟看标准注意力的“内存墙”

回顾 Slide 5 给出的 GPU SM 存储层级访存延迟：

```text
计算核心   Registers / Tensor Cores   ────►   1 cycle        (最高速，容量最小：每 SM ~256 KB)
片上高速   L1 Cache / Shared Memory   ────►  ~25 cycles      (SM 片上 SRAM：~128–228 KB)
片上二级   L2 Cache                   ────► ~200–400 cycles  (全芯片共享：数十 MB)
片外主存   HBM / Global Memory        ────►  ~700 cycles     (显存容量大：40–80+ GB，但延迟最高)
```

在标准（未融合）注意力实现中，执行 $Y = \mathrm{softmax}(Q K^T / \sqrt{d_h}) V$ 会触发三次独立的 HBM 往返读写：
1. **Kernel 1（GEMM）**：从 HBM 读 $Q, K \in \mathbb{R}^{T \times d_h}$，算出 $S \in \mathbb{R}^{T \times T}$ 并**写回 HBM**；
2. **Kernel 2（Softmax）**：从 HBM 读出完整的 $S \in \mathbb{R}^{T \times T}$，做完逐行 Softmax 后将 $P \in \mathbb{R}^{T \times T}$ **写回 HBM**；
3. **Kernel 3（GEMM）**：从 HBM 读出 $P \in \mathbb{R}^{T \times T}$ 与 $V \in \mathbb{R}^{T \times d_h}$，算出 $O \in \mathbb{R}^{T \times d_h}$ 写回 HBM。

算一下 **Softmax Kernel** 的算术强度（Arithmetic Intensity）：每个元素读写各 1 次（FP16 共 4 字节），仅执行约 5 次标量操作（减最大值、求指数、求和、除法），算术强度仅为 $\approx 1.25\text{ FLOP/Byte}$——远低于现代 GPU（如 H100/A100 动辄 $>200\text{ FLOP/Byte}$）的 Roofline 拐点！当序列长度 $T = 8192$ 时，单头单样本的 $S$ 和 $P$ 矩阵仅 FP16 就各占 $128\text{ MB}$，乘上 $N \cdot H$ 后直接爆显存并让 Tensor Core 长时间空等 HBM 数据。

### 5.2 FlashAttention 演进图解与 Online Softmax 严格数学证明

FlashAttention 的核心思想非常彻底：**绝不把 $T \times T$ 的中间矩阵 $S$ 与 $P$ 写回 HBM**！而是像 Lecture 12 的 CUDA Tiled GEMM 一样，把 $Q$ 切块为 $B_r \times d_h$，把 $K, V$ 切块为 $B_c \times d_h$，全部装入延迟仅 ~25 周期的 SM 片上 Shared Memory（SRAM）中，在片上完成 $Q_i K_j^T \to \text{Softmax} \to (\cdot) V_j$ 的链式融合计算，只把最终的 $O_i \in \mathbb{R}^{B_r \times d_h}$ 写回 HBM。

![Lecture 18 Slide 8：FlashAttention 分块数据流——将 Q、K、V 划分为适配片上 SRAM 的子块，沿内部循环 K 逐步累加输出 C Tile，同时追踪 Softmax 归一化分母 Z](/assets/images/lec18_s08.png)

然而，Softmax 是沿整行（所有列 $j = 1 \dots T$）耦合的全局归一化操作——**在只看到前几个 $K$ 分块时，我们并不知道整行的归一化分母 $Z$，更不知道整行的全局最大值 $m$**！Slides 9–11 展示了攻克这一耦合难题的三步演进：

#### 第 1 步：Simple Softmax（不可行——数值上溢）

![Lecture 18 Slide 9：Simple Softmax 直接累加指数项，虽可流式求和但在低精度下极易发生浮点上溢](/assets/images/lec18_s09.png)

直接按 $Z = \sum_{j=1}^{T} e^{x_j}$ 累加确实可以边分块边相加，但在 FP16（最大有限数 $65504 \approx e^{11.09}$）下，只要某个点积得分 $x_j > 11.1$，$e^{x_j}$ 就会直接上溢为 `inf`，导致 `inf / inf = NaN`。

#### 第 2 步：Stable Softmax（安全但需要多遍扫描）

![Lecture 18 Slide 10：Stable Softmax 通过减去全局最大值 m 彻底消除上溢，但传统做法必须先遍历整行求出全局最大值 m](/assets/images/lec18_s10.png)

引入整行最大值 $m = \max_{1 \le j \le T} x_j$ 平移指数：

$$Z = \sum_{j=1}^{T} e^{x_j - m}, \qquad \mathrm{softmax}(x)_i = \frac{e^{x_i - m}}{Z}.$$

此时所有指数项满足 $x_j - m \le 0 \implies e^{x_j - m} \in (0, 1]$，绝不上溢。但若直接照搬，必须先遍历所有 $K_j$ 算出全局 $m$，再重新加载所有 $K_j$ 算 $Z$，最后再加载一遍算输出，IO 代价无法接受。

#### 第 3 步：Online Softmax（单遍动态重标定——FlashAttention 的数学心脏）

![Lecture 18 Slide 11：Online Softmax 递推公式——利用指数相乘性质将旧最大值基准下的分母 Z 实时转换到新最大值基准，彻底实现单遍分块融合](/assets/images/lec18_s11.png)

**逐元素 Online Softmax 证明（Slide 11）：**
定义前 $k$ 个元素的局部最大值与该基准下的局部归一化分母：

$$m_k = \max(m_{k-1}, x_k), \qquad Z_k^{[m_k]} \triangleq \sum_{j=1}^{k} e^{x_j - m_k}.$$

将求和拆为前 $k-1$ 项与第 $k$ 项，并在前 $k-1$ 项中插入恒等因子 $e^{m_{k-1} - m_k} \cdot e^{m_k - m_{k-1}} = 1$：

$$\begin{aligned}
Z_k^{[m_k]} &= \sum_{j=1}^{k-1} e^{x_j - m_k} + e^{x_k - m_k} \\
&= \sum_{j=1}^{k-1} e^{(x_j - m_{k-1}) + (m_{k-1} - m_k)} + e^{x_k - m_k} \\
&= \underbrace{\left(\sum_{j=1}^{k-1} e^{x_j - m_{k-1}}\right)}_{Z_{k-1}^{[m_{k-1}]}} \cdot e^{m_{k-1} - m_k} + e^{x_k - m_k}.
\end{aligned}$$

因为 $m_k \ge m_{k-1}$，重标定因子 $e^{m_{k-1} - m_k} \in (0, 1]$，**既不会上溢，也只需要 $O(1)$ 额外标量状态 $(m_k, Z_k)$**！

**推广至分块 FlashAttention（Tile-Level 融合输出 $O$ 的同步重标定）：**
在实际 CUDA Kernel 中，外层固定一个查询分块 $Q_i \in \mathbb{R}^{B_r \times d_h}$ 驻留在寄存器/SRAM 中，内层遍历键值分块 $(K_j, V_j) \in \mathbb{R}^{B_c \times d_h}$（$j = 1, \dots, T/B_c$）：

1. 在片上算分块得分：$S_{ij} = \frac{Q_i K_j^T}{\sqrt{d_h}} \in \mathbb{R}^{B_r \times B_c}$。
2. 算当前块的局部统计量：
   $$\tilde{m}_{ij} = \mathrm{rowmax}(S_{ij}) \in \mathbb{R}^{B_r}, \qquad \tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij}) \in \mathbb{R}^{B_r \times B_c}, \qquad \tilde{\ell}_{ij} = \mathrm{rowsum}(\tilde{P}_{ij}) \in \mathbb{R}^{B_r}.$$
3. 更新截至第 $j$ 块的全局统计量：
   $$m_i^{\text{new}} = \max(m_i^{\text{old}}, \tilde{m}_{ij}), \qquad \ell_i^{\text{new}} = e^{m_i^{\text{old}} - m_i^{\text{new}}} \ell_i^{\text{old}} + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \tilde{\ell}_{ij}.$$
4. **同步重标定未归一化输出分子 $\tilde{O}_i$（FlashAttention-2 精简形式）**：
   $$\tilde{O}_i^{\text{new}} = \mathrm{diag}\!\left(e^{m_i^{\text{old}} - m_i^{\text{new}}}\right) \tilde{O}_i^{\text{old}} + \mathrm{diag}\!\left(e^{\tilde{m}_{ij} - m_i^{\text{new}}}\right) \tilde{P}_{ij} V_j.$$
5. 当所有 $K_j, V_j$ 分块循环结束后，仅执行**一次**最终归一化并写回 HBM：
   $$O_i = \mathrm{diag}\!\left(\ell_i^{\text{final}}\right)^{-1} \tilde{O}_i^{\text{final}}.$$

**IO 复杂度量化对比**：设 SM 片上 SRAM 容量为 $M$（单位：浮点数个数）。设定 $B_c = \lceil \frac{M}{4 d_h} \rceil$、$B_r = \min\!\left(\lceil \frac{M}{4 d_h} \rceil, d_h\right)$，外层循环遍历 $Q$ 的 $T / B_r$ 个分块，每个 $Q_i$ 需流式读取一遍完整的 $K, V$（共 $2 T d_h$ 个元素），因此总 HBM 访存量为：

$$\text{HBM Accesses}_{\text{Flash}} = \Theta\!\left(\frac{T}{B_r} \cdot T d_h\right) = \Theta\!\left(\frac{T^2 d_h^2}{M}\right).$$

代入典型硬件参数（$d_h = 64$，A100/H100 片上可用 SRAM $M \approx 10^5$ 字节 $\approx 5 \times 10^4$ 个 FP16 元素），系数 $\frac{d_h^2}{M} \approx \frac{4096}{50000} \approx 0.08 \ll 1$！相比标准注意力的 $\Theta(T^2 + T d_h)$ HBM 读写量，FlashAttention 在**数学完全精确（零近似误差）**的前提下，将 HBM 带宽开销降低了近一个数量级，并将激活显存从 $O(T^2)$ 降至 $O(T)$！

---

## 六、高效 Transformer 路线对比：稀疏、低秩 vs IO 感知精确注意力

Notebook 最后一部分对“高效 Transformer（Efficient Transformers）”发出了极其务实的系统拷问：**降低理论 FLOPs 的大 $O$ 复杂度，在真实 GPU 上真的更快、效果真的等价吗？**

| 方案类别 | 代表方法 | 理论计算复杂度 | 额外中间显存 | 数学近似度 | 真实 GPU 硬件执行表现 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **标准未融合注意力** | 朴素 PyTorch / NumPy 实现 | $O(T^2 d)$ | $O(T^2)$ | 精确 | 长序列下严重 Memory-Bound，显存极易 OOM |
| **显式稀疏注意力** | Sparse Transformer (arXiv:1904.10509)、Sliding Window + Global | $O(T \sqrt{T} d)$ 或 $O(T w d)$ | $O(T w)$ | 近似（丢弃远距离稠密交互） | **块状稀疏（Block-Sparse）**与滑动窗口在超长上下文中有实际加速；细粒度不规则稀疏反而严重破坏 Tensor Core 合并访存 |
| **低秩 / 线性注意力** | 去掉 Softmax 按 $K(Q^T V)$ 结合律、Linformer、Performer | $O(T d^2)$ | $O(T d + d^2)$ | 近似（丧失锐利 Softmax 聚焦能力） | 在 $T$ 不够极端大时，$O(T d^2)$ 常数因子与额外核映射开销大；且在语言建模困惑度（Perplexity）与检索召回任务上往往落后于标准注意力 |
| **IO 感知精确注意力** | **FlashAttention / FlashAttention-2/3** | $O(T^2 d)$（未降 FLOPs） | **$O(T)$** | **完全精确** | **将 Memory-Bound 转为 Compute-Bound**，充分利用 Tensor Core 与片上 SRAM，在绝大多数实际序列长度下完胜低秩/自动推断稀疏变体 |

<div class="callout" markdown="1">
**核心系统工程洞察（Systems Thinking Takeaway）**：
在现代 GPU 上，**FLOPs 很便宜，HBM 带宽很昂贵**。许多“高效 Transformer”论文只优化了渐近 FLOPs 却引入了非规整访存、串行依赖或精度退化；而 FlashAttention 反其道而行之——不减少一次矩阵乘 FLOPs，而是通过 **Online Softmax + SRAM 分块**大幅削减 HBM 访问，既保持了 100% 数学精确性，又实现了 2–4 倍端到端实测加速。而在数十万至百万 Token 的极端长序列场景下，最佳工程实践则是将**块状显式稀疏（如 Sliding Window / Ring / Block-Sparse）与 FlashAttention 融合内核**结合使用。
</div>

---

## 七、深度自测与工程实战思考题

{% details 自测题 1：多头注意力中漏写 `swapaxes(1, 2)` 直接 `reshape` 会发生什么？ %}
**问题**：某同学觉得 Notebook 中
```python
K = K.reshape(N, T, heads, d // heads).swapaxes(1, 2)
```
太繁琐，想一步到位直接写成：
```python
K = K.reshape(N, heads, T, d // heads)
```
代码运行时完全不会报错，形状也是 `(N, heads, T, d // heads)`。请问这会导致什么严重的数学错误？

**解答**：
原始张量 `K` 的形状为 `(N, T, d)`，内存沿最后一维 `d` 连续排布。第 $t$ 个时间步的特征向量占据连续的 $d$ 个元素，其中第 $h$ 个头的特征子向量是第 $t$ 行的切片 `K[n, t, h*d_h : (h+1)*d_h]`。

- **正确做法 `reshape(N, T, H, d_h).swapaxes(1, 2)`**：先在每个时间步内部把 $d$ 切成 $H$ 段，再把“头维 $H$”和“时间维 $T$”交换。交换后，切片 `K_correct[n, h, t, :]` 严格对应第 $t$ 个 token 的第 $h$ 个头特征。
- **错误做法 `reshape(N, H, T, d_h)`**：直接按总元素数 $T \cdot d$ 从头顺序切分成 $H$ 大块！结果第 0 个头拿走了前 $T / H$ 个 token 的**全部特征维**，第 1 个头拿走了接下来 $T / H$ 个 token 的全部特征维……不仅把不同时间步的特征彻底混叠错乱，更会导致**因果掩码完全失效**（因为第 $h$ 维里装的根本不是同一个时间步序列，未来 token 的信息已被直接揉进早期位置）！

这也是 Slide 3 强烈推荐使用 `einops.rearrange(K, "b t (h dh) -> b h t dh", h=heads)` 的根本原因——通过显式命名，编译器级地防止轴顺序错位。
{% enddetails %}

{% details 自测题 2：手工数值验证 Online Softmax 分块合并与全局 Stable Softmax 逐位一致 %}
**问题**：假设某一行注意力得分向量被划分为两个分块：$x^{(1)} = [2.0,\; 4.0]$ 与 $x^{(2)} = [1.0,\; 5.0]$，对应的值标量为 $V^{(1)} = [10,\; 20]^T$ 与 $V^{(2)} = [30,\; 40]^T$。请严格按 FlashAttention 分块 Online Softmax 步骤手算两块合并后的输出 $O$，并验证它与一次性全局 Stable Softmax 的结果完全相等。

**解答**：
**方法 A：一次性全局 Stable Softmax（基准真值）**
全局向量 $x = [2, 4, 1, 5]$，全局最大值 $m = 5$：
$$Z = e^{2-5} + e^{4-5} + e^{1-5} + e^{5-5} = e^{-3} + e^{-1} + e^{-4} + 1.$$
全局注意力加权输出：
$$O_{\text{exact}} = \frac{10 e^{-3} + 20 e^{-1} + 30 e^{-4} + 40 \cdot 1}{e^{-3} + e^{-1} + e^{-4} + 1}.$$

**方法 B：FlashAttention 分块 Online Softmax（两块流式更新）**
- **处理分块 1**：$x^{(1)} = [2, 4],\; V^{(1)} = [10, 20]^T$：
  - $m_1 = \max(2, 4) = 4$；
  - $\ell_1 = e^{2-4} + e^{4-4} = e^{-2} + 1$；
  - 未归一化输出分子 $\tilde{O}_1 = 10 e^{-2} + 20 \cdot 1$。
- **处理分块 2**：$x^{(2)} = [1, 5],\; V^{(2)} = [30, 40]^T$：
  - 局部最大值 $\tilde{m}_2 = \max(1, 5) = 5$；
  - 局部归一化分母 $\tilde{\ell}_2 = e^{1-5} + e^{5-5} = e^{-4} + 1$；
  - 局部未归一化输出 $\tilde{P}_2 V^{(2)} = 30 e^{-4} + 40 \cdot 1$；
  - 合并全局最大值：$m_{\text{new}} = \max(m_1, \tilde{m}_2) = \max(4, 5) = 5$；
  - 重标定分母：
    $$\ell_{\text{new}} = e^{4-5} \ell_1 + e^{5-5} \tilde{\ell}_2 = e^{-1}(e^{-2} + 1) + 1 \cdot (e^{-4} + 1) = e^{-3} + e^{-1} + e^{-4} + 1 = Z.$$
  - 重标定输出分子：
    $$\tilde{O}_{\text{new}} = e^{4-5} \tilde{O}_1 + e^{5-5} (\tilde{P}_2 V^{(2)}) = e^{-1}(10 e^{-2} + 20) + (30 e^{-4} + 40) = 10 e^{-3} + 20 e^{-1} + 30 e^{-4} + 40.$$
- **循环结束，最终归一化**：
  $$O_{\text{flash}} = \frac{\tilde{O}_{\text{new}}}{\ell_{\text{new}}} = \frac{10 e^{-3} + 20 e^{-1} + 30 e^{-4} + 40}{e^{-3} + e^{-1} + e^{-4} + 1} \equiv O_{\text{exact}}.$$
代数上完全恒等，没有任何近似误差！
{% enddetails %}

{% details 自测题 3：批量自回归解码中，Causal Mask 与 Padding Mask 组合为何容易出现 `NaN`？ %}
**问题**：在实际批处理推理（Batched Inference）或变长序列训练中，同一批内的样本长度不同，需要同时叠加 **Causal Mask** 与 **Padding Mask**（把 Padding 位置设为 $-\infty$）。如果采用**左填充（Left Padding，大模型批量解码常用）**，且某条样本序列前两个位置是 `<PAD>`，直接将两个掩码叠加送入 `softmax(scores + causal_mask + pad_mask)` 会发生什么？如何修复？

**解答**：
**故障机理**：
假设第 0、1 列是 `<PAD>`，所以 `pad_mask` 在所有行的第 0、1 列都是 $-\infty$。而 `causal_mask` 在第 0 行的第 $1, 2, \dots, T-1$ 列也全是 $-\infty$！
叠加之后，**第 0 行（`<PAD>` 查询位置）的整行所有元素全为 $-\infty$**：
$$S_{0, :} = [-\infty,\; -\infty,\; \dots,\; -\infty].$$
送入数值稳定 Softmax 实现：
```python
Z = np.exp(Z - Z.max(axis=-1, keepdims=True))
```
由于 `Z.max` 为 $-\infty$，计算 `Z - Z.max` 时出现 **`(-inf) - (-inf) = NaN`**！即使前向中我们并不关心 `<PAD>` 位置的输出，这些 `NaN` 在反向传播计算损失或经由残差连接传播时，一旦被乘以 $0$（`0 * NaN = NaN`），就会迅速污染整个梯度张量导致权重全部变成 `NaN`！

**工业级修复方案（三种常见做法）**：
1. **对角线自保底（Allow Self-Attention on Pad）**：让 `<PAD>` 位置允许关注自己（即确保每行至少有一个非 $-\infty$ 元素），由于后续计算交叉熵损失时会通过 `ignore_index` 屏蔽 `<PAD>`，且非 `<PAD>` token 不会关注 `<PAD>`（因为键维的 `pad_mask` 仍为 $-\infty$），这既无信息泄漏又彻底杜绝整行 $-\infty$。
2. **安全最大值与零掩蔽**：将 `masked_fill` 设为有限极小值（如 `torch.finfo(dtype).min`）并在 Softmax 后对纯 Padding 行显式乘以 `0`（注意用 `torch.where` 掩蔽而非乘法，防止 `0 * NaN`）。
3. **Varlen Packing（FlashAttention `flash_attn_varlen_func`）**：在现代高性能推理引擎（vLLM、SGLang）与训练框架中，彻底去掉 Padding Token，将不同长度的样本沿序列维紧密拼接（Unpadding）并用 `cu_seqlens` 数组记录每个样本边界，既消灭 `NaN` 风险，又消除 Padding 带来的无效计算浪费。
{% enddetails %}
