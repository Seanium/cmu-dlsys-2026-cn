本讲为 CMU 10-414/714（Fall 2026）**第 10 讲：硬件加速**（Hardware Acceleration），由陈天奇（Tianqi Chen）主讲。内容涵盖机器学习框架分层、三大通用硬件加速原语（SIMD 向量化、数据布局与步长、OpenMP 多线程并行），以及以矩阵乘法（GEMM）为案例的现代 CPU 多级存储代价建模、寄存器分块、L1 缓存感知分块、两级联合优化与张量内存加载复用规律。

## 1. 课程封面、大纲与框架分层（Slides 1–4）

### Slide 01 · 课程封面：硬件加速

![Slide 01：10-414/714 深度学习系统——硬件加速课程封面](/assets/slides/lec10/slide-01.jpg)

- **课程编号与名称**：`10-414/714 – Deep Learning Systems: Algorithms and Implementation`（深度学习系统：算法与实现）
- **本讲主题**：**硬件加速**（Hardware Acceleration）
- **学期**：Fall 2026（2026 年秋季）
- **授课教师**：Tianqi Chen（陈天奇，标注 `this time` 表示本讲主讲）与 Tim Dettmers
- **院校**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 本讲大纲

![Slide 02：本讲大纲——通用加速技术与矩阵乘法案例研究](/assets/slides/lec10/slide-02.jpg)

本讲大纲（Outline）包含两个部分：

1. **通用加速技术**（General acceleration techniques）
2. **案例研究：矩阵乘法**（Case study: matrix multiplication）

### Slide 03 · 第一部分导航：通用加速技术

![Slide 03：大纲导航——高亮通用加速技术部分](/assets/slides/lec10/slide-03.jpg)

本页为章节切换导航页（Outline）：

- **高亮项**（黑色）：**通用加速技术**（General acceleration techniques）
- **置灰项**（浅灰）：案例研究：矩阵乘法（Case study: matrix multiplication）

### Slide 04 · 机器学习框架的系统分层

![Slide 04：机器学习框架的四层软件栈与底层异构硬件示意图](/assets/slides/lec10/slide-04.jpg)

**标题**：机器学习框架中的分层结构（Layers in machine learning frameworks）

图示自上而下展示了现代深度学习系统的四个抽象层级：

1. **机器学习模型层**（ML Models）：左侧以蓝色圆形图标标注 `ML Models`；右侧示意图呈现输入样本 $x$（一只奔跑的小狗图像）经蓝色箭头送入多层神经网络结构（以带红色感受野锥体的蓝色特征图金字塔表示），再经蓝色箭头输出模型预测 $h_\theta(x)$。
2. **计算图层**（Computational graph）：绿色横条。负责将高层模型表达为张量算子构成的有向无环图，承担自动微分、计算图变换与调度职责。
3. **张量线性代数库层**（Tensor linear algebra libraries）：橙褐色横条。负责在特定硬件上高效实现核心数值算子（如矩阵乘法、卷积、逐元素运算等），是本讲聚焦的关键层级。
4. **底层异构硬件层**：底部手绘黑色方框中自左至右并列展示五类典型计算设备——Intel Xeon 服务器多核 CPU、NVIDIA 独立 GPU、智能手机（移动端处理器）、嵌入式开发板（Raspberry Pi）以及数据中心专用加速器集群（Google TPU Pod 机柜）。

---

## 2. 通用加速技术：向量化、步长布局与并行化（Slides 5–8）

### Slide 05 · 向量化

![Slide 05：长度 256 数组的 SIMD 向量化加法与 128 位内存对齐约束](/assets/slides/lec10/slide-05.jpg)

**标题**：向量化（Vectorization）

**示例任务**：对两个长度为 $256$ 的数组执行加法（Adding two arrays of length 256）。

通过 4 路单精度浮点 SIMD 向量类型 `float4`（单条指令同时处理 $4$ 个 $32$ 位浮点数，总位宽 $128\text{ bit}$），原本需要 $256$ 次迭代的标量循环缩减为 $64$ 次向量迭代：

```c
void vecadd(float* A, float *B, float* C) {
  for (int i = 0; i < 64; ++i) {
    float4 a = load_float4(A + i*4);
    float4 b = load_float4(B + i*4);
    float4 c = add_float4(a, b);
    store_float4(C + i* 4, c);
  }
}
```

- `load_float4(A + i*4)` / `load_float4(B + i*4)`：每次从连续内存加载 $4$ 个 `float` 到向量寄存器 `a`、`b`。
- `add_float4(a, b)`：单条向量加法指令同时完成 $4$ 组浮点相加。
- `store_float4(C + i* 4, c)`：将向量寄存器 `c` 中的 $4$ 个结果写回 `C` 的连续内存。
- **附加要求**（Additional requirements）：数组 `A`、`B`、`C` 的内存起始地址必须满足 **128 位对齐**（`memory (A, B, C) needs to be aligned to 128 bits`，即 $16$ 字节对齐），以满足硬件对齐向量读写指令的要求并避免跨缓存行访问开销。

### Slide 06 · 数据布局与步长

![Slide 06：矩阵内存布局——行主序、列主序与步长格式映射公式](/assets/slides/lec10/slide-06.jpg)

**标题**：数据布局与步长（Data layout and strides）

**核心问题**（Question）：如何在连续的一维线性内存中存储一个二维矩阵（how to store a matrix in memory）？

幻灯片给出三种索引映射方式，将逻辑二维坐标 `A[i, j]` 映射到一维底层数据缓冲 `Adata`：

| 存储格式 | 逻辑索引到物理一维偏移的映射公式 | 说明 |
| :--- | :--- | :--- |
| **行主序**（Row major） | `A[i, j] => Adata[i * A.shape[1] + j]` | 同一行相邻元素（`j` 递增）物理连续 |
| **列主序**（Column major） | `A[i, j] => Adata[j * A.shape[0] + i]` | 同一列相邻元素（`i` 递增）物理连续 |
| **步长格式**（Strides format） | `A[i, j] => Adata[i * A.strides[0] + j * A.strides[1]]` | 通过显式 `strides` 数组统一抽象行主序、列主序与任意线性视图 |

其中，行主序等价于 `strides = (A.shape[1], 1)`，列主序等价于 `strides = (1, A.shape[0])`。

### Slide 07 · 关于步长格式的讨论

![Slide 07：步长表示法的零拷贝优势与非连续访存劣势](/assets/slides/lec10/slide-07.jpg)

**标题**：关于步长的讨论（Discussion about strides）

**优势**（Advantages）：能够以**零拷贝**（zero copy）的方式执行张量变换与切片操作（can perform transformation/slicing in zero copy way）：

- **切片**（Slice）：仅修改起始偏移量（`begin offset`）与逻辑形状（`shape`），无需复制数据。
- **转置**（Transpose）：仅交换对应维度的步长（`swap the strides`）。
- **广播**（Broadcast）：在被广播的维度上插入一个值为 `0` 的步长（`insert a stride equals 0`），使不同逻辑索引映射到同一物理元素。

**劣势**（Disadvantages）：内存访问不再连续（memory access becomes not continuous）：

- **增加向量化难度**（Makes vectorization harder）：SIMD 向量指令要求加载地址连续且对齐，非单位步长会破坏连续加载条件。
- **线性代数算子常需预先紧致化**（Many linear algebra operations may require compact the array first）：多数高性能线性代数内核在执行前，仍需先调用 `compact` 将非连续视图重排拷贝到连续内存缓冲区中。

### Slide 08 · 并行化

![Slide 08：使用 OpenMP 编译制导实现多线程向量化并行](/assets/slides/lec10/slide-08.jpg)

**标题**：并行化（Parallelization）

在向量化循环的基础上，通过 OpenMP 编译制导语句 `#pragma omp parallel for`（原页中以暗红色高亮显示）将循环迭代分配给多个 CPU 线程并发执行：

```c
void vecadd(float* A, float *B, float* C) {
  #pragma omp parallel for
  for (int i = 0; i < 64; ++i) {
    float4 a = load_float4(A + i*4);
    float4 b = load_float4(B + i*4);
    float4 c = add_float4(a, b);
    store_float4(C * 4, c);
  }
}
```

- **底部说明**：在多个线程上执行该计算（Executes the computation on multiple threads）。
- **代码勘误说明**：原幻灯片第 7 行写作 `store_float4(C * 4, c);`，系排版笔误，承接 Slide 05 语义其正确写回地址应为 `C + i*4`。
- **复合加速效果**：单线程内部借助 `float4` 利用指令级数据并行（SIMD），外层借助 OpenMP 利用多核线程级并行（TLP），两者正交叠加。

---

## 3. 案例研究：矩阵乘法与 CPU 存储层次（Slides 9–12）

### Slide 09 · 第二部分导航：案例研究——矩阵乘法

![Slide 09：大纲导航——高亮矩阵乘法案例研究部分](/assets/slides/lec10/slide-09.jpg)

本页为第二部分章节切换导航页（Outline）：

- **置灰项**（浅灰）：通用加速技术（General acceleration techniques）
- **高亮项**（黑色）：**案例研究：矩阵乘法**（Case study: matrix multiplication）

### Slide 10 · 朴素矩阵乘法

![Slide 10：朴素三重循环矩阵乘法实现与 O(n^3) 复杂度](/assets/slides/lec10/slide-10.jpg)

**标题**：朴素矩阵乘法（Vanilla matrix multiplication）

**计算目标**（左上角红字）：计算 `Compute C = dot(A, B.T)`，即：

$$C = \mathrm{dot}(A, B^T), \qquad C_{i,j} = \sum_{k=0}^{n-1} A_{i,k}\, B_{j,k}$$

此处将右矩阵按转置后的布局存储为 `B[n][n]`，使得内层循环沿 `k` 维度同时顺序访问 `A[i][k]` 与 `B[j][k]`：

```c
float A[n][n], B[n][n], C[n][n];

for (int i = 0; i < n; ++i)
  for (int j = 0; j < n; ++j) {
    C[i][j] = 0;
    for (int k = 0; k < n; ++k) {
      C[i][j] += A[i][k] * B[j][k];
    }
  }
```

- **时间复杂度**（右侧红字）：$O(n^3)$（共执行 $n^3$ 次乘加操作）。

### Slide 11 · 现代 CPU 的存储层次结构

![Slide 11：现代 CPU 多级存储金字塔与各层级访问延迟对比](/assets/slides/lec10/slide-11.jpg)

**标题**：现代 CPU 上的存储层次结构（Memory hierarchy on modern CPUs）

幻灯片左侧以宽度自上而下递增的蓝色矩形块描绘现代 CPU 的多级存储体系（越往下容量越大、距计算核心越远），右侧给出对应层级的访问延迟（**Latency**，数据来源标注为 *Source: Latency numbers every programmer should know*）：

| 存储层级（自顶向下） | 幻灯片标注延迟 | 幻灯片标注相对倍率 |
| :--- | :--- | :--- |
| **CPU 线程**（CPU Thread） | 执行单元所在层 | — |
| **寄存器**（Registers） | 最快（紧邻执行单元） | — |
| **一级缓存**（L1 Cache） | `0.5 ns` | 基准层级 |
| **二级缓存**（L2 Cache） | `7ns` | `14x L1 cache`（L1 缓存的 $14$ 倍） |
| **`...`** | （省略 L3 等中间缓存层级） | — |
| **主存**（DRAM） | `200ns` | `20x L2 cache, 200x L1 cache`（原页量级标注：约 L2 的 $20$ 倍、L1 的 $200$ 倍量级） |

主存延迟远高于片上缓存与寄存器，这意味着矩阵乘法的真实性能瓶颈往往并非算术指令吞吐，而是数据从慢速存储向高速存储的反复搬运。

### Slide 12 · 体系结构感知的代价分析

![Slide 12：显式标注 dram 与 register 的朴素矩阵乘法访存与寄存器代价](/assets/slides/lec10/slide-12.jpg)

**标题**：体系结构感知分析（Architecture aware analysis）

使用显式存储空间限定符 `dram` 和 `register` 改写朴素矩阵乘法，以定量刻画 DRAM 到寄存器的数据搬运次数以及寄存器占用量：

```c
dram float A[n][n], B[n][n], C[n][n];
for (int i = 0; i < n; ++i) {
  for (int j = 0; j < n; ++j) {
    register float c = 0;
    for (int k = 0; k < n; ++k) {
      register float a = A[i][k];
      register float b = B[j][k];
      c += a * b;
    }
    C[i][j] = c;
  }
}
```

**右侧代价分析明细**：

- `A` 从 DRAM 到寄存器的时间代价（A's dram->register time cost）：$n^3$
- `B` 从 DRAM 到寄存器的时间代价（B's dram->register time cost）：$n^3$
- `A` 的寄存器空间代价（A's register memory cost）：$1$
- `B` 的寄存器空间代价（B's register memory cost）：$1$
- `C` 的寄存器空间代价（C's register memory cost）：$1$

**汇总代价公式**：

- **总加载代价**（Load cost）：

$$\text{Load cost} = 2 \cdot \text{dramspeed} \cdot n^3$$

- **总寄存器代价**（Register cost）：$3$

（内层 `k` 循环将累加结果暂存在寄存器变量 `c` 中，循环结束后才写回 `C[i][j]`，总写回量为 $n^2$，相较 $2n^3$ 的读取开销可忽略。）

---

## 4. 寄存器分块矩阵乘法（Slides 13–14）

### Slide 13 · 寄存器分块矩阵乘法

![Slide 13：寄存器分块矩阵乘法代码与 A、B.T、C 几何切分图示](/assets/slides/lec10/slide-13.jpg)

**标题**：寄存器分块矩阵乘法（Register tiled matrix multiplication）

将矩阵按块尺寸 $(v_1, v_2, v_3)$ 进行分块重排（分别沿 $i$、$j$、$k$ 三个维度切分），在寄存器中一次性维护 $v_1 \times v_2$ 的输出累加块 `c`，内层按 $v_1 \times v_3$ 和 $v_2 \times v_3$ 的子块从 DRAM 加载到寄存器并执行小矩阵乘加：

```c
dram float A[n/v1][n/v3][v1][v3];
dram float B[n/v2][n/v3][v2][v3];
dram float C[n/v1][n/v2][v1][v2];

for (int i = 0; i < n/v1; ++i) {
  for (int j = 0; j < n/v2; ++j) {
    register float c[v1][v2] = 0;
    for (int k = 0; k < n/v3; ++k) {
      register float a[v1][v3] = A[i][k];
      register float b[v2][v3] = B[j][k];
      c += dot(a, b.T);
    }
    C[i][j] = c;
  }
}
```

**右侧几何示意图详解**：

- 三个大方框按矩阵乘法位置排布：左侧为 `A`，右上为 `C`，右下为 `B.T`。
- 在 `A` 中以浅绿色标出一条高为 `v1` 的水平行条带，并沿水平归约维切分为多个宽为 `v3` 的子块（图中示意切分为 $4$ 块）。
- 在 `B.T` 中以浅绿色标出一条宽为 `v2` 的垂直列条带，并沿垂直归约维切分为多个高为 `v3` 的子块（图中同样切分为 $4$ 块）。
- 在 `C` 中以虚线标出对应行带与列带的交汇区域，交汇处深绿色方块即为常驻寄存器的输出子块 `c`，尺寸为 $v_1 \times v_2$。
- 图中箭头分别标明了 `v1`（`A` 条带高度与 `C` 子块高度）、`v2`（`B.T` 条带宽度与 `C` 子块宽度）以及 `v3`（`A` 子块宽度与 `B.T` 子块高度）。

### Slide 14 · 寄存器分块的代价分析

![Slide 14：寄存器分块矩阵乘法的 DRAM->寄存器加载代价与寄存器容量代价](/assets/slides/lec10/slide-14.jpg)

**标题**：寄存器分块矩阵乘法（Register tiled matrix multiplication）

左侧为与 Slide 13 相同的寄存器分块代码，右侧给出其完整的访存时间代价与寄存器空间占用：

- `A` 从 DRAM 到寄存器的时间代价（A's dram->register time cost）：$n^3 / v_2$
  - 推导：三重循环共执行 $\frac{n}{v_1} \cdot \frac{n}{v_2} \cdot \frac{n}{v_3}$ 次，每次加载 `a[v1][v3]` 共 $v_1 v_3$ 个元素，总量为 $\frac{n^3}{v_1 v_2 v_3} \cdot (v_1 v_3) = \frac{n^3}{v_2}$。
- `B` 从 DRAM 到寄存器的时间代价（B's dram->register time cost）：$n^3 / v_1$
  - 推导：每次加载 `b[v2][v3]` 共 $v_2 v_3$ 个元素，总量为 $\frac{n^3}{v_1 v_2 v_3} \cdot (v_2 v_3) = \frac{n^3}{v_1}$。
- `A` 的寄存器空间代价（A's register memory cost）：$v_1 \cdot v_3$
- `B` 的寄存器空间代价（B's register memory cost）：$v_2 \cdot v_3$
- `C` 的寄存器空间代价（C's register memory cost）：$v_1 \cdot v_2$

**汇总代价公式**：

- **总加载代价**（load cost）：

$$\text{load cost} = \text{dramspeed} \cdot \left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right)$$

- **总寄存器代价**（Register cost）：

$$\text{Register cost} = v_1 v_3 + v_2 v_3 + v_1 v_2$$

值得注意的是，$v_3$ 在加载代价公式中相互抵消，不会减少 DRAM 读取次数，却会额外增加 $(v_1 + v_2)v_3$ 的寄存器占用；因此为了在有限物理寄存器内尽可能增大 $v_1, v_2$，实际微内核中常取 $v_3 = 1$（即外积累加形式）。

---

## 5. 缓存行感知分块与两级整合（Slides 15–17）

### Slide 15 · 缓存行感知分块

![Slide 15：L1 缓存行感知分块代码、条带切分图示与嵌套寄存器分块提示](/assets/slides/lec10/slide-15.jpg)

**标题**：缓存行感知分块（Cache line aware tiling）

由于物理寄存器数量极有限（难以支持很大的 $v_1, v_2$），进一步在 **L1 Cache** 层级按分块因子 $b_1, b_2$ 对矩阵进行粗粒度分条缓存，减少对慢速 DRAM 的访问：

```c
dram float A[n/b1][b1][n];
dram float B[n/b2][b2][n];
dram float C[n/b1][n/b2][b1][b2];
for (int i = 0; i < n/b1; ++i) {
  l1cache float a[b1][n] = A[i];
  for (int j = 0; j < n/b2; ++j) {
    l1cache b[b2][n] = B[j];

    C[i][j] = dot(a, b.T);
  }
}
```

（注：原幻灯片第 7 行简写为 `l1cache b[b2][n] = B[j];`，省略了 `float` 类型名。）

**图示与底部批注详解**：

- **右侧几何示意图**：`A` 中以浅绿色标出高为 `b1`、宽为整行长度 `n` 的连续行条带；`B.T` 中以浅绿色标出宽为 `b2`、高为整列长度 `n` 的连续列条带；`C` 中虚线交汇处的深绿色方块为大小 $b_1 \times b_2$ 的输出子块 `C[i][j]`。箭头分别标注了尺寸 `b1` 与 `b2`。
- **底部黑色箭头与批注**：箭头直接指向内层的 `C[i][j] = dot(a, b.T);`，文字说明为 **`Sub-procedure, can apply register tiling here`**（子过程，可在此处继续应用寄存器分块）。

### Slide 16 · 缓存分块的代价与约束条件

![Slide 16：L1 缓存分块的 DRAM->L1 访存代价与容量、整除约束](/assets/slides/lec10/slide-16.jpg)

**标题**：缓存行感知分块（Cache line aware tiling）

左侧为与 Slide 15 相同的 L1 缓存分块代码，右侧给出 DRAM 到 L1 缓存的搬运代价及必须满足的系统约束（Constraints）：

**DRAM 到 L1 缓存的加载时间代价**：

- `A` 从 DRAM 到 L1 的时间代价（A's dram->l1 time cost）：$n^2$
  - 推导：外层 `i` 循环执行 $\frac{n}{b_1}$ 次，每次搬运 `a[b1][n]` 共 $b_1 n$ 个元素，总计 $\frac{n}{b_1} \cdot b_1 n = n^2$（整个 `A` 矩阵从 DRAM 仅完整读取一次）。
- `B` 从 DRAM 到 L1 的时间代价（B's dram->l1 time cost）：$n^3 / b_1$
  - 推导：两层循环 `(i, j)` 共执行 $\frac{n}{b_1} \cdot \frac{n}{b_2}$ 次，每次搬运 `b[b2][n]` 共 $b_2 n$ 个元素，总计 $\frac{n}{b_1} \cdot \frac{n}{b_2} \cdot b_2 n = \frac{n^3}{b_1}$。

**约束条件**（Constraints）：

- **L1 缓存容量约束**：`b1 * n + b2 * n < l1 cache size`，即：

$$b_1 n + b_2 n < \text{L1 cache size}$$

  （确保 `a` 与 `b` 两个工作条带能同时驻留在 L1 缓存内，避免容量冲突导致缓存行被反复驱逐。）
- **支持在内层 `dot` 上继续施加寄存器分块的整除约束**（To still apply register blocking on dot）：
  - `b1 % v1 == 0`
  - `b2 % v2 == 0`

### Slide 17 · 整合优化：L1 缓存分块与寄存器分块协同

![Slide 17：两级分块联合实现代码与完整多级访存加载代价公式](/assets/slides/lec10/slide-17.jpg)

**标题**：整合方案（Putting it together）

将外层 L1 缓存分块（块大小 $b_1, b_2$）与内层寄存器分块（块大小 $v_1, v_2$，沿归约维 $k$ 取 $v_3 = 1$ 的外积更新）结合，同时将数据布局预排布为四维分块格式：

```c
dram float A[n/b1][b1/v1][n][v1];
dram float B[n/b2][b2/v2][n][v2];

for (int i = 0; i < n/b1; ++i) {
  l1cache float a[b1/v1][n][v1] = A[i];
  for (int j = 0; j < n/b2; ++j) {
    l1cache b[b2/v2][n][v2] = B[j];
    for (int x = 0; x < b1/v1; ++x)
      for (int y = 0; y < b2/v2; ++y) {
        register float c[v1][v2] = 0;
        for (int k = 0; k < n; ++k) {
          register float ar[v1] = a[x][k][:];
          register float br[v2] = b[y][k][:];
          C += dot(ar, br.T)
        }
      }
  }
}
```

- **数据布局与向量化友好性**：数组布局将 `v1` 与 `v2` 置于最内层维度，确保内层每次读取 `a[x][k][:]` 和 `b[y][k][:]` 访问的都是物理连续内存，可直接映射为高效 SIMD 向量加载。
- **代码笔误说明**：原幻灯片内层写作 `C += dot(ar, br.T)`（且省略了末尾分号与外层写回语句），其语义是将外积累加至寄存器子块 `c[v1][v2]` 中，待 `k` 循环结束后再将 `c` 写回主存输出矩阵 `C`。

**右侧总加载代价**（load cost）：

$$\text{load cost} = \text{l1speed} \cdot \left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right) + \text{dramspeed} \cdot \left(n^2 + \frac{n^3}{b_1}\right)$$

与朴素版本的 $2 \cdot \text{dramspeed} \cdot n^3$ 相比：慢速 DRAM 的访问量被大尺寸缓存块 $b_1$ 削减至 $n^2 + n^3/b_1$；高频的内层读取全部命中速度高出两个数量级的 L1 缓存，且再经寄存器分块分别缩减 $v_2$ 倍与 $v_1$ 倍。

---

## 6. 内存加载复用规律与卷积推广（Slides 18–21）

### Slide 18 · 核心洞见：内存加载复用

![Slide 18：核心洞见——寄存器块 a 与 b 的复用倍数直接决定访存削减比例](/assets/slides/lec10/slide-18.jpg)

**标题**：核心洞见：内存加载复用（Key insight: memory load reuse）

回到寄存器分块矩阵乘法代码（与 Slide 13–14 相同）：

```c
dram float A[n/v1][n/v3][v1][v3];
dram float B[n/v2][n/v3][v2][v3];
dram float C[n/v1][n/v2][v1][v2];

for (int i = 0; i < n/v1; ++i) {
  for (int j = 0; j < n/v2; ++j) {
    register float c[v1][v2] = 0;
    for (int k = 0; k < n/v3; ++k) {
      register float a[v1][v3] = A[i][k];
      register float b[v2][v3] = B[j][k];
      c += dot(a, b.T);
    }
    C[i][j] = c;
  }
}
```

**右侧核心结论**：

- `a get reused v2 times`：每次加载到寄存器的子块 `a` 都会被**复用 $v_2$ 次**，因此 `A` 从 DRAM 到寄存器的时间代价（A's dram->register time cost）从 $n^3$ 降至 $n^3 / v_2$。
- `b get reused v1 times`：每次加载到寄存器的子块 `b` 都会被**复用 $v_1$ 次**，因此 `B` 从 DRAM 到寄存器的时间代价（B's dram->register time cost）从 $n^3$ 降至 $n^3 / v_1$。

分块优化降低访存代价的根本机制，在于每从低速存储加载一次数据后，在高速存储中尽可能多次参与计算，从而按复用倍数线性摊薄访存成本。

### Slide 19 · 通用复用模式

![Slide 19：矩阵乘法声明式归约表达式与索引独立性复用规律](/assets/slides/lec10/slide-19.jpg)

**标题**：通用复用模式（Common reuse patterns）

用声明式张量归约表达式写出矩阵乘法：

```c
float A[n][n];
float B[n][n];
float C[n][n];

C[i][j] = sum(A[i][k] * B[j][k], axis=k)
```

**底部通用规律**：

- 原文：`Access of A is independent of j, tile the j dimension by v enables reuse of A for v times.`
- 译文：**对 `A` 的访问独立于维度 `j`；按因子 `v` 对 `j` 维度进行分块，即可使 `A` 获得 `v` 倍的数据复用**。

同理，`B[j][k]` 的访问索引不依赖输出维度 `i`，因此沿 `i` 维度按因子 $v_1$ 分块可使 `B` 获得 $v_1$ 倍复用。这一“索引独立性 $\Rightarrow$ 分块复用”判据可推广至任意多维张量缩并算子。

### Slide 20 · 课堂讨论：卷积中的潜在复用模式

![Slide 20：二维卷积声明式归约表达式与数据复用模式课堂讨论](/assets/slides/lec10/slide-20.jpg)

**标题**：讨论：卷积中可能存在的复用模式（Discuss: possible reuse pattern in convolution）

幻灯片给出了标准二维卷积（2D Convolution，NCHW 布局）的张量声明与归约定义：

```c
float Input[n][ci][h][w];
float Weight[co][ci][K][K];
float Output[n][co][h][w];

Output[b][co][y][x] =
    sum(Input[b][k][y+ry][x+rx] *
        Weight[co][k][ry][rx], axis=[k, ry, rx])
```

结合 Slide 19 的通用复用规律，可以直接分析出二维卷积中的三类核心数据复用机会：

1. **沿输出通道维 `co` 分块复用 `Input`**：`Input[b][k][y+ry][x+rx]` 的访问索引完全不依赖 `co`；沿 `co` 维按因子 $v_{co}$ 分块，可使同一输入特征元素被复用 $v_{co}$ 次。
2. **沿批维 `b` 与输出空间维 `y`、`x` 分块复用 `Weight`**：`Weight[co][k][ry][rx]` 的访问索引独立于 `b`、`y`、`x` 三个维度；对这些维度分块，可使加载的卷积核权重在多个样本和多个空间位置上被高频复用。
3. **滑动窗口重叠引发的空间耦合复用**：`Input` 的空间下标为 `y+ry` 与 `x+rx`，相邻输出位置 $(y, x)$ 对应的输入感受野在空间上高度重叠；沿 `(y, x)` 进行二维空间分块并加载带边界晕圈（halo）的输入瓦片后，同一输入像素会在多个相邻滑动窗口中被反复复用。

### Slide 21 · 本讲总结与大纲回顾

![Slide 21：本讲结尾大纲回顾——通用加速技术与矩阵乘法案例研究](/assets/slides/lec10/slide-21.jpg)

本页回归全讲大纲（Outline），两项核心内容均恢复为高亮黑色，作为全讲总结：

1. **通用加速技术**（General acceleration techniques）：回顾 SIMD 向量化与 128 位对齐、行/列主序与步长零拷贝变换的利弊权衡，以及 OpenMP 多线程并行。
2. **案例研究：矩阵乘法**（Case study: matrix multiplication）：回顾从朴素 $O(n^3)$ 循环出发，基于现代 CPU 存储层次建立访存代价模型，依次推导寄存器分块、L1 缓存感知分块、两级整合优化，并抽象出适用于矩阵乘法与卷积等各类深度学习算子的内存加载复用通用法则。
