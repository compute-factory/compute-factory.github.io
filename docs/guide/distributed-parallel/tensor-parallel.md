---
title: 张量与序列并行
description: 基于严格符号推导与低维矩阵数值手算，拆解 Transformer 层内列并行与行并行配对机制、序列并行激活显存削减原理、NVLink 带宽门槛及训练与推理的系统差异。
---

# 张量与序列并行

当大语言模型（Large Language Model, LLM）的单层权重或前向激活值超出单卡显存容量，或者集群扩展到数千张 GPU 导致数据并行（Data Parallelism, DP）的单卡局部批大小（Local Batch Size）退化至 $1$ 时，仅靠跨卡复制模型或按层间切分已无法维持高硬件算力利用率。此时必须将切分粒度下沉至单个 Transformer 层内部，把同一个矩阵乘法和同一段序列激活拆散到多张计算卡上协同执行。

理解层内切分的核心，在于先用通用代数符号推导每一次分块矩阵乘法在何处保持通道独立、在何处产生未完成的部分和（Partial Sum）、在何处必须插入集合通信（Collective Communication），再通过具体矩阵数值验算每一步的张量变换。为使全文符号体系严格自洽，首先定义贯穿各节的全局维度符号与工程基准参数：

- **输入与序列维度**：微批大小（Micro-batch Size）记为 $B$，序列长度（Sequence Length）记为 $S$。在二维矩阵乘法视角下，展平后的总词元行数记为 $N = B \cdot S$。
- **模型特征维度**：隐藏层特征维度记为 $H$，前馈网络（MLP）中间扩展维度记为 $D_{\text{ff}}$，词表大小记为 $V$。
- **注意力头维度**：查询注意力头数记为 $N_h$，分组查询注意力（GQA）的键值头数记为 $N_{\text{kv}}$，单头特征维度记为 $d_k$（满足 $H = N_h \cdot d_k$）。
- **并行与硬件参数**：张量并行通信组 $\mathcal{G}_{\text{TP}}$ 内的 GPU 数量（张量并行度）记为 $P_{\text{TP}}$，设备索引记为 $i \in \{1, 2, \dots, P_{\text{TP}}\}$，单个浮点数占用的字节数记为 $b_{\text{dtype}}$（`bf16` 下 $b_{\text{dtype}} = 2\text{ Bytes}$）。

::: tip tips
在进入正式公式推导前，可以先记住张量并行（TP）最直观的印象：它就是把模型单层里的一整块权重矩阵拆散到不同 GPU 上同时计算，从而有效降低每张卡的显存占用；但因为一个矩阵被拆开后各卡算出的只是局部结果，每层内部都必须频繁同步拼合或累加，所以所需的通信量较大。

本章为了讲透层内切分的代数等价性与系统代价，包含了较详细的符号推导、手算矩阵算例以及显存/通信账本核算。如果在阅读过程中遇到矩阵求导、NCCL 集合通信原语、Transformer 子层结构或 KV Cache 等前置概念卡壳的地方，建议随时回去翻看前面对应章节，对照着原理图和数值算例逐步推进。
:::

## 张量并行

数据并行通过切分输入批次 $B$ 分摊激活，完全分片数据并行（Fully Sharded Data Parallel, FSDP）通过通信借还参数分摊静态显存，但两者在执行单个线性层时仍要求单卡集齐完整权重并独立算完整个矩阵乘法。当需要在单层内部由 $P_{\text{TP}}$ 张 GPU 共同分担一次矩阵运算时，如何设计权重的切分方向，才能在不破坏非线性激活函数数学等价性的前提下将跨卡同步次数降至最低？

### 张量并行原理

**张量并行利用分块矩阵乘法将单层权重按列或按行切分至多张 GPU，并通过「先列切分、后行切分」的配对结构消去层内中间通信，使每个子块在前向与反向传播中各自只需执行一次集合通信。**

> **张量并行（Tensor Parallelism, TP）**：又称层内模型并行（Intra-Layer Model Parallelism），由 NVIDIA 在 [Megatron-LM（Shoeybi et al., 2019）](https://arxiv.org/abs/1909.08053) 中确立标准范式。它将单个算子内部的权重矩阵沿列方向（输出特征维）或行方向（输入特征维）均分到 $P_{\text{TP}}$ 张 GPU 上并行执行局部矩阵乘法，再通过集合通信拼接或求和归约。

**1. 基础两层线性网络的符号定义与单卡标准公式**

考察由两层线性变换夹一个逐元素非线性激活函数构成的基础子网络（无偏置项）：

- **输入与输出张量**：输入激活矩阵 $X \in \mathbb{R}^{N \times H}$，第一层线性输出 $U \in \mathbb{R}^{N \times D}$，非线性激活输出 $Y \in \mathbb{R}^{N \times D}$，第二层最终输出 $Z \in \mathbb{R}^{N \times H}$。
- **权重与算子**：第一层升维权重矩阵 $A \in \mathbb{R}^{H \times D}$，第二层降维权重矩阵 $B \in \mathbb{R}^{D \times H}$，逐元素（Element-wise）非线性激活函数 $\sigma(\cdot): \mathbb{R} \to \mathbb{R}$（如 $\text{GeLU}$ 或 $\text{SiLU}$）。

单卡无切分时的标准前向计算按顺序由以下三步组成：

$$
\begin{aligned}
U &= X A \in \mathbb{R}^{N \times D} &&\text{（步骤 1：第一层线性变换）} \\
Y &= \sigma(U) \in \mathbb{R}^{N \times D} &&\text{（步骤 2：逐元素非线性激活）} \\
Z &= Y B \in \mathbb{R}^{N \times H} &&\text{（步骤 3：第二层线性变换）}
\end{aligned}
$$

**2. 列切分与行切分的标准符号分步推导**

要把上述计算拆到 $P_{\text{TP}}$ 张 GPU 上，对权重矩阵存在两种正交的分块方式：

1. **按列切分（Column-wise Sharding，作用于第一层权重 $A$）**：
   将权重 $A \in \mathbb{R}^{H \times D}$ 沿输出列方向均分为 $P_{\text{TP}}$ 个子块，每张卡持有列分片 $A_i \in \mathbb{R}^{H \times (D / P_{\text{TP}})}$，且每张卡均输入完整的 $X \in \mathbb{R}^{N \times H}$：
   $$
   \begin{aligned}
   A &= \begin{bmatrix} A_1 & A_2 & \cdots & A_{P_{\text{TP}}} \end{bmatrix} \in \mathbb{R}^{H \times D} &&\text{（权重按列分块定义）} \\
   U_i &= X A_i \in \mathbb{R}^{N \times (D / P_{\text{TP}})} &&\text{（第 i 张卡独立计算第 i 列块）} \\
   U &= \begin{bmatrix} X A_1 & X A_2 & \cdots & X A_{P_{\text{TP}}} \end{bmatrix} \in \mathbb{R}^{N \times D} &&\text{（全局线性输出等于各卡按列拼接）}
   \end{aligned}
   $$
   由于 $\sigma(\cdot)$ 是逐元素函数，不跨列混合特征，非线性变换可以直接在各卡的列分片 $U_i$ 上独立完成：
   $$
   \begin{aligned}
   Y_i &= \sigma(U_i) \in \mathbb{R}^{N \times (D / P_{\text{TP}})} &&\text{（第 i 张卡本地执行非线性激活）} \\
   Y &= \begin{bmatrix} Y_1 & Y_2 & \cdots & Y_{P_{\text{TP}}} \end{bmatrix} \in \mathbb{R}^{N \times D} &&\text{（全局激活输出仍呈按列分片形态）}
   \end{aligned}
   $$
2. **按行切分（Row-wise Sharding，作用于第二层权重 $B$）**：
   将第二层权重 $B \in \mathbb{R}^{D \times H}$ 沿输入行方向均分为 $P_{\text{TP}}$ 个子块，每张卡持有行分片 $B_i \in \mathbb{R}^{(D / P_{\text{TP}}) \times H}$：
   $$
   B = \begin{bmatrix} B_1 \\ B_2 \\ \vdots \\ B_{P_{\text{TP}}} \end{bmatrix} \in \mathbb{R}^{D \times H}
   $$
   此时，第一层列切分产出的激活分片 $Y_i \in \mathbb{R}^{N \times (D / P_{\text{TP}})}$ 的列宽（$D / P_{\text{TP}}$）与第二层行分片 $B_i \in \mathbb{R}^{(D / P_{\text{TP}}) \times H}$ 的行数（$D / P_{\text{TP}}$）**天然相等**。各卡无需任何通信即可直接在本地相乘，再跨卡求和还原全局输出 $Z$：
   $$
   \begin{aligned}
   Z_i &= Y_i B_i \in \mathbb{R}^{N \times H} &&\text{（第 i 张卡本地算出维度完整的部分和）} \\
   Z &= \begin{bmatrix} Y_1 & \cdots & Y_{P_{\text{TP}}} \end{bmatrix} \begin{bmatrix} B_1 \\ \vdots \\ B_{P_{\text{TP}}} \end{bmatrix} \in \mathbb{R}^{N \times H} &&\text{（分块矩阵内积展开）} \\
   &= \sum_{i=1}^{P_{\text{TP}}} Z_i \in \mathbb{R}^{N \times H} &&\text{（跨卡执行 AllReduce 求和还原 Z）}
   \end{aligned}
   $$

![Megatron-LM 论文中的 MLP 与 Self-Attention 层内张量并行切分架构图](/images/distributed-parallel/tensor-parallel/megatron-lm-tp-official.png)

*图 1：Megatron-LM 中多层感知机（a）与多头自注意力（b）的列并行—行并行配对及共轭通信算子 $f$、$g$ 的插入位置。来源：[PyTorch Tensor Parallel 官方文档](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html) 与 [Megatron-LM 原论文（Shoeybi et al., 2019）](https://arxiv.org/abs/1909.08053)。*

图 1 中的绿色模块 $f$（位于列并行入口之前）与 $g$（位于行并行出口之后）**并不是神经网络本身的网络层**——它们没有任何可训练权重，也不执行任何矩阵或非线性计算，纯粹是为了在自动微分框架（如 PyTorch Autograd）中精确控制跨卡通信时机而插入的**分布式通信包装算子（Communication Wrapper）**。

> **共轭通信算子（Conjugate Communication Operators, $f$ 与 $g$）**：之所以称为「共轭」，是因为 $f$ 与 $g$ 在前向传播和反向传播中的通信行为恰好互为对偶镜像（一方的前向动作正是另一方的反向动作）：
> - **入口通信算子 $f$（列并行之前）**：前向是**恒等映射（零通信）**，因为输入 $X$ 在每张卡上已有完整副本，直接传入各分支即可。反向是 **`AllReduce` 求和**，因为前向的同一份 $X$ 扇出（Fan-out）给了 $P_{\text{TP}}$ 个并行分支，按链式法则，上游对 $X$ 的总梯度等于所有分支传回梯度之和。
> - **出口通信算子 $g$（行并行之后）**：前向是 **`AllReduce` 求和**，因为每张卡只算出了部分和 $Z_i = Y_i B_i$，必须跨卡相加还原 $Z = \sum_{i=1}^{P_{\text{TP}}} Z_i$。反向是**恒等映射（零通信）**，因为求和运算对每个加数 $Z_i$ 的偏导数均为单位阵 $I$（$\frac{\partial Z}{\partial Z_i} = I$），各卡收到的上游梯度本身就是正确的 $\nabla_{Z_i} \mathcal{L}$。

| 通信算子 | 插入位置 | 前向传播（Forward）行为 | 反向传播（Backward）行为 | 底层数学依据 |
| :--- | :--- | :--- | :--- | :--- |
| **$f$** | 列并行层入口前 | 恒等映射（零通信） | `AllReduce` 求和 | 扇出（复制）的伴随算子是求和 |
| **$g$** | 行并行层出口后 | `AllReduce` 求和 | 恒等映射（零通信） | 求和的伴随算子是扇出（复制） |

依据上述定义，将单块前向与反向的完整代数步骤展开如下：

- **前向传播（Forward Pass）五步序列**：
  $$
  \begin{aligned}
  \tilde{X}_i &= f_{\text{fwd}}(X) = X \in \mathbb{R}^{N \times H} &&\text{（步骤 1：算子 f 前向恒等映射，零通信）} \\
  U_i &= \tilde{X}_i A_i \in \mathbb{R}^{N \times (D / P_{\text{TP}})} &&\text{（步骤 2：本地列并行矩阵乘法）} \\
  Y_i &= \sigma(U_i) \in \mathbb{R}^{N \times (D / P_{\text{TP}})} &&\text{（步骤 3：本地逐元素激活，零通信）} \\
  Z_i &= Y_i B_i \in \mathbb{R}^{N \times H} &&\text{（步骤 4：本地行并行矩阵乘法，产出部分和）} \\
  Z &= g_{\text{fwd}}(Z_i) = \sum_{i=1}^{P_{\text{TP}}} Z_i \in \mathbb{R}^{N \times H} &&\text{（步骤 5：算子 g 前向执行 AllReduce 求和）}
  \end{aligned}
  $$
- **反向传播（Backward Pass，已知上游损失对 $Z$ 的梯度 $\nabla_Z \mathcal{L} \in \mathbb{R}^{N \times H}$）六步序列**：
  $$
  \begin{aligned}
  \nabla_{Z_i} \mathcal{L} &= g_{\text{bwd}}(\nabla_Z \mathcal{L}) = \nabla_Z \mathcal{L} \in \mathbb{R}^{N \times H} &&\text{（步骤 1：算子 g 反向恒等映射，零通信）} \\
  \nabla_{B_i} \mathcal{L} &= Y_i^T (\nabla_{Z_i} \mathcal{L}) \in \mathbb{R}^{(D / P_{\text{TP}}) \times H} &&\text{（步骤 2：本地计算行分片权重 B\_i 梯度）} \\
  \nabla_{Y_i} \mathcal{L} &= (\nabla_{Z_i} \mathcal{L}) B_i^T \in \mathbb{R}^{N \times (D / P_{\text{TP}})} &&\text{（步骤 3：本地反传至中间激活分片 Y\_i）} \\
  \nabla_{U_i} \mathcal{L} &= \nabla_{Y_i} \mathcal{L} \odot \sigma'(U_i) \in \mathbb{R}^{N \times (D / P_{\text{TP}})} &&\text{（步骤 4：本地反传穿过逐元素激活函数）} \\
  \nabla_{A_i} \mathcal{L} &= \tilde{X}_i^T (\nabla_{U_i} \mathcal{L}) \in \mathbb{R}^{H \times (D / P_{\text{TP}})} &&\text{（步骤 5：本地计算列分片权重 A\_i 梯度）} \\
  \nabla_X \mathcal{L} &= f_{\text{bwd}}(\nabla_{\tilde{X}_i} \mathcal{L}) = \sum_{i=1}^{P_{\text{TP}}} (\nabla_{U_i} \mathcal{L}) A_i^T \in \mathbb{R}^{N \times H} &&\text{（步骤 6：算子 f 反向执行 AllReduce 求和）}
  \end{aligned}
  $$

通过 <mark>$f$ 与 $g$ 的共轭配对，单个子块在前向传播中仅在步骤 5（出口 $g$）触发 $1$ 次 `AllReduce`，在反向传播中仅在步骤 6（入口 $f$）触发 $1$ 次 `AllReduce`</mark>。将前向关系合并为单行闭式表达即为：

$$
Z = g_{\text{fwd}}\Big(\sigma\big(f_{\text{fwd}}(X)\, A_i\big)\, B_i\Big) \tag{1}
$$

::: details 点击展开：低维简化算例（为什么列切分是按列拼接、行切分是跨卡求和）
为直观展现上述符号公式中每一个矩阵元素的真实运算过程，取 $P_{\text{TP}} = 2$、$N = 1$、$H = 4$、$D = 2$，对单层线性变换 $M = X W$（其中 $X \in \mathbb{R}^{1 \times 4}$，$W \in \mathbb{R}^{4 \times 2}$）做具体数值手算对比：

1. **单卡无切分基准计算**：
   给定输入行向量 $X$ 与权重矩阵 $W$ 的具体数值：
   $$
   X = \begin{bmatrix} 1 & 2 & 3 & 4 \end{bmatrix} \in \mathbb{R}^{1 \times 4}, \qquad
   W = \begin{bmatrix}
   1 & 2 \\
   1 & 0 \\
   0 & 1 \\
   2 & 1
   \end{bmatrix} \in \mathbb{R}^{4 \times 2}
   $$
   按矩阵乘法定义 $M_{1, c} = \sum_{k=1}^{4} X_{1, k} W_{k, c}$，沿长度为 $H = 4$ 的公共内积轴逐项乘加：
   $$
   \begin{aligned}
   M_{\text{full}} &= X W &&\text{（单卡完整矩阵乘法）} \\
   &= \begin{bmatrix} 1\times 1 + 2\times 1 + 3\times 0 + 4\times 2 & 1\times 2 + 2\times 0 + 3\times 1 + 4\times 1 \end{bmatrix} &&\text{（沿 k=1..4 展开 4 项内积）} \\
   &= \begin{bmatrix} 11 & 9 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（单卡精确输出基准）}
   \end{aligned}
   $$
2. **按列切分具体计算过程（内积轴 $H=4$ 完整保留 $\to$ 结果按列拼接）**：
   将 $W \in \mathbb{R}^{4 \times 2}$ 竖直切分为左列 $W_1 \in \mathbb{R}^{4 \times 1}$ 与右列 $W_2 \in \mathbb{R}^{4 \times 1}$，两张卡均输入完整 $X = \begin{bmatrix} 1 & 2 & 3 & 4 \end{bmatrix}$：
   - **步骤 ①（GPU 0 计算第 1 列）**：
     $$
     \begin{aligned}
     M_1 &= X W_1 &&\text{（GPU 0 本地列并行乘法）} \\
     &= \begin{bmatrix} 1 & 2 & 3 & 4 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \\ 0 \\ 2 \end{bmatrix} &&\text{（第 1 列的 4 项内积完整在本地）} \\
     &= \begin{bmatrix} 11 \end{bmatrix} \in \mathbb{R}^{1 \times 1} &&\text{（直接算出第 1 列的最终精确值）}
     \end{aligned}
     $$
   - **步骤 ②（GPU 1 计算第 2 列）**：
     $$
     \begin{aligned}
     M_2 &= X W_2 &&\text{（GPU 1 本地列并行乘法）} \\
     &= \begin{bmatrix} 1 & 2 & 3 & 4 \end{bmatrix} \begin{bmatrix} 2 \\ 0 \\ 1 \\ 1 \end{bmatrix} &&\text{（第 2 列的 4 项内积完整在本地）} \\
     &= \begin{bmatrix} 9 \end{bmatrix} \in \mathbb{R}^{1 \times 1} &&\text{（直接算出第 2 列的最终精确值）}
     \end{aligned}
     $$
   - **步骤 ③（按列拼接）**：由于每列内部的 4 项内积求和已在各自卡上闭环，只需将两卡结果并排拼接：
     $$
     \begin{aligned}
     M &= \begin{bmatrix} M_1 & M_2 \end{bmatrix} &&\text{（跨卡按列拼接 Concatenate）} \\
     &= \begin{bmatrix} 11 & 9 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（与单卡基准完全一致）}
     \end{aligned}
     $$
3. **按行切分具体计算过程（内积轴 $H=4$ 被切断为两半 $\to$ 结果跨卡求和）**：
   将 $W \in \mathbb{R}^{4 \times 2}$ 水平切分为上半块 $W_1 \in \mathbb{R}^{2 \times 2}$ 与下半块 $W_2 \in \mathbb{R}^{2 \times 2}$，同时将输入 $X \in \mathbb{R}^{1 \times 4}$ 按列切分为前半段 $X_1 = \begin{bmatrix} 1 & 2 \end{bmatrix} \in \mathbb{R}^{1 \times 2}$ 与后半段 $X_2 = \begin{bmatrix} 3 & 4 \end{bmatrix} \in \mathbb{R}^{1 \times 2}$：
   - **步骤 ①（GPU 0 累加内积前半段 $k=1, 2$）**：
     $$
     \begin{aligned}
     Z_1 &= X_1 W_1 &&\text{（GPU 0 本地行并行乘法）} \\
     &= \begin{bmatrix} 1 & 2 \end{bmatrix} \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix} &&\text{（仅计算内积轴前 2 项 k=1,2）} \\
     &= \begin{bmatrix} 1\times 1 + 2\times 1 & 1\times 2 + 2\times 0 \end{bmatrix} &&\text{（展开前半段乘加）} \\
     &= \begin{bmatrix} 3 & 2 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（产出形状为 1x2 的前半部分和）}
     \end{aligned}
     $$
   - **步骤 ②（GPU 1 累加内积后半段 $k=3, 4$）**：
     $$
     \begin{aligned}
     Z_2 &= X_2 W_2 &&\text{（GPU 1 本地行并行乘法）} \\
     &= \begin{bmatrix} 3 & 4 \end{bmatrix} \begin{bmatrix} 0 & 1 \\ 2 & 1 \end{bmatrix} &&\text{（仅计算内积轴后 2 项 k=3,4）} \\
     &= \begin{bmatrix} 3\times 0 + 4\times 2 & 3\times 1 + 4\times 1 \end{bmatrix} &&\text{（展开后半段乘加）} \\
     &= \begin{bmatrix} 8 & 7 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（产出形状为 1x2 的后半部分和）}
     \end{aligned}
     $$
   - **步骤 ③（跨卡逐元素求和）**：$Z_1$ 与 $Z_2$ 形状均已达到 $1 \times 2$，但各自只完成了内积的一半求和项，必须跨卡逐元素相加：
     $$
     \begin{aligned}
     Z &= Z_1 + Z_2 &&\text{（跨卡执行 AllReduce 逐元素求和）} \\
     &= \begin{bmatrix} 3 + 8 & 2 + 7 \end{bmatrix} &&\text{（合并被切断的前后半段内积）} \\
     &= \begin{bmatrix} 11 & 9 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（还原完整内积，与单卡基准一致）}
     \end{aligned}
     $$
:::

::: details 点击展开：算法 1（Megatron-LM 单层前向与反向共轭算子调度伪代码）
> **算法 1：单层张量并行子块前向与反向传播**（来源：[Shoeybi et al., 2019](https://arxiv.org/abs/1909.08053)）
> - **输入**：本卡持有的完整主干激活 $X \in \mathbb{R}^{N \times H}$，本卡列分片权重 $A_i \in \mathbb{R}^{H \times (D / P_{\text{TP}})}$，本卡行分片权重 $B_i \in \mathbb{R}^{(D / P_{\text{TP}}) \times H}$，张量并行通信组 $\mathcal{G}_{\text{TP}}$
> - **输出**：前向块输出 $Z \in \mathbb{R}^{N \times H}$，反向输入梯度 $\nabla_X \mathcal{L} \in \mathbb{R}^{N \times H}$ 及本卡权重梯度 $\nabla_{A_i} \mathcal{L}, \nabla_{B_i} \mathcal{L}$
>
> 1. **// 前向传播阶段（Forward Pass）**
> 2. $\tilde{X}_i \leftarrow f_{\text{fwd}}(X) = X$ &emsp;// 算子 $f$ 前向为恒等映射，零通信
> 3. $U_i \leftarrow \tilde{X}_i A_i$ &emsp;// 本地执行列并行 GEMM，输出形状 $[N, D / P_{\text{TP}}]$
> 4. $Y_i \leftarrow \sigma(U_i)$ &emsp;// 本地逐元素非线性激活，输出形状 $[N, D / P_{\text{TP}}]$
> 5. $Z_i \leftarrow Y_i B_i$ &emsp;// 本地执行行并行 GEMM，产出未归约部分和 $[N, H]$
> 6. $Z \leftarrow g_{\text{fwd}}(Z_i) = \text{AllReduce}_{\text{SUM}}(Z_i, \mathcal{G}_{\text{TP}})$ &emsp;// 算子 $g$ 前向跨卡求和，所有卡获得完整 $Z$
> 7. **// 反向传播阶段（Backward Pass，已知上游完整梯度 $\nabla_Z \mathcal{L}$）**
> 8. $\nabla_{Z_i} \mathcal{L} \leftarrow g_{\text{bwd}}(\nabla_Z \mathcal{L}) = \nabla_Z \mathcal{L}$ &emsp;// 算子 $g$ 反向为恒等映射，零通信
> 9. $\nabla_{B_i} \mathcal{L} \leftarrow Y_i^T (\nabla_{Z_i} \mathcal{L})$ &emsp;// 本地计算行并行层权重梯度
> 10. $\nabla_{Y_i} \mathcal{L} \leftarrow (\nabla_{Z_i} \mathcal{L}) B_i^T$ &emsp;// 本地反传至中间分片激活，形状 $[N, D / P_{\text{TP}}]$
> 11. $\nabla_{U_i} \mathcal{L} \leftarrow \nabla_{Y_i} \mathcal{L} \odot \sigma'(U_i)$ &emsp;// 本地反传通过逐元素非线性函数
> 12. $\nabla_{A_i} \mathcal{L} \leftarrow \tilde{X}_i^T (\nabla_{U_i} \mathcal{L})$ &emsp;// 本地计算列并行层权重梯度
> 13. $\nabla_{\tilde{X}_i} \mathcal{L} \leftarrow (\nabla_{U_i} \mathcal{L}) A_i^T$ &emsp;// 本地算出第 $i$ 个分支对输入 $X$ 的部分梯度贡献
> 14. $\nabla_X \mathcal{L} \leftarrow f_{\text{bwd}}(\nabla_{\tilde{X}_i} \mathcal{L}) = \text{AllReduce}_{\text{SUM}}(\nabla_{\tilde{X}_i} \mathcal{L}, \mathcal{G}_{\text{TP}})$ &emsp;// 算子 $f$ 反向跨卡求和
> 15. **return** $Z,\ \nabla_X \mathcal{L},\ \nabla_{A_i} \mathcal{L},\ \nabla_{B_i} \mathcal{L}$
:::

### 典型层内切分方式

Transformer 架构中的前馈网络（SwiGLU MLP）、多头自注意力（MHA / GQA）以及首尾词表层，均可通过上述「列并行 + 行并行」模板映射为多卡分步计算流。

![SwiGLU MLP 与多头自注意力的分步矩阵切分计算图](/images/distributed-parallel/tensor-parallel/tp-layer-shapes.svg)

*图 2：2 卡视角下 SwiGLU MLP 块（a）与多头自注意力块（b）的分步算子计算流及各节点的符号维度。*

#### MLP 块的列并行与行并行

主流开源大模型（如 Llama 系列与 Qwen 系列）的前馈网络均采用 **SwiGLU（Swish-Gated Linear Unit）** 结构。

1. **符号定义**：
   - 输入激活张量：$X \in \mathbb{R}^{N \times H}$（其中 $N = B \cdot S$）
   - 门控投影权重：$W_{\text{gate}} \in \mathbb{R}^{H \times D_{\text{ff}}}$
   - 上投影权重：$W_{\text{up}} \in \mathbb{R}^{H \times D_{\text{ff}}}$
   - 下投影权重：$W_{\text{down}} \in \mathbb{R}^{D_{\text{ff}} \times H}$
   - 中间激活与输出张量：门控预激活 $G \in \mathbb{R}^{N \times D_{\text{ff}}}$，上投影预激活 $U \in \mathbb{R}^{N \times D_{\text{ff}}}$，门控后中间状态 $Y \in \mathbb{R}^{N \times D_{\text{ff}}}$，模块输出 $Z \in \mathbb{R}^{N \times H}$
   - 非线性算子：$\text{SiLU}(x) = x \cdot \text{sigmoid}(x) = \frac{x}{1 + e^{-x}}$，哈达玛积（逐元素相乘）记为 $\odot$

2. **单卡标准公式**：
   $$
   \begin{aligned}
   G &= X W_{\text{gate}} \in \mathbb{R}^{N \times D_{\text{ff}}} &&\text{（门控线性投影）} \\
   U &= X W_{\text{up}} \in \mathbb{R}^{N \times D_{\text{ff}}} &&\text{（特征上投影）} \\
   Y &= \text{SiLU}(G) \odot U \in \mathbb{R}^{N \times D_{\text{ff}}} &&\text{（逐元素门控激活）} \\
   Z &= Y W_{\text{down}} \in \mathbb{R}^{N \times H} &&\text{（特征下投影）}
   \end{aligned}
   $$

3. **张量并行通用符号分步推导（对照图 2a 的步骤 ①–④）**：
   将 $W_{\text{gate}}$ 与 $W_{\text{up}}$ 沿列方向均分为 $P_{\text{TP}}$ 份（每卡持有 $W_{\text{gate}, i}, W_{\text{up}, i} \in \mathbb{R}^{H \times (D_{\text{ff}} / P_{\text{TP}})}$），将 $W_{\text{down}}$ 沿行方向均分为 $P_{\text{TP}}$ 份（每卡持有 $W_{\text{down}, i} \in \mathbb{R}^{(D_{\text{ff}} / P_{\text{TP}}) \times H}$）。第 $i$ 张 GPU 上的前向计算按顺序执行以下五步：
   $$
   \begin{aligned}
   \tilde{X}_i &= f_{\text{fwd}}(X) = X \in \mathbb{R}^{N \times H} &&\text{（准备：入口算子 f 前向恒等输入）} \\
   G_i &= \tilde{X}_i W_{\text{gate}, i} \in \mathbb{R}^{N \times (D_{\text{ff}} / P_{\text{TP}})} &&\text{（步骤 1a：门控分支列并行 GEMM）} \\
   U_i &= \tilde{X}_i W_{\text{up}, i} \in \mathbb{R}^{N \times (D_{\text{ff}} / P_{\text{TP}})} &&\text{（步骤 1b：上投影分支列并行 GEMM）} \\
   Y_i &= \text{SiLU}(G_i) \odot U_i \in \mathbb{R}^{N \times (D_{\text{ff}} / P_{\text{TP}})} &&\text{（步骤 2：本地逐元素门控，零通信）} \\
   Z_i &= Y_i W_{\text{down}, i} \in \mathbb{R}^{N \times H} &&\text{（步骤 3：下投影行并行 GEMM，得部分和）} \\
   Z &= g_{\text{fwd}}(Z_i) = \sum_{i=1}^{P_{\text{TP}}} Z_i \in \mathbb{R}^{N \times H} &&\text{（步骤 4：出口算子 g 执行 AllReduce 求和）}
   \end{aligned}
   $$
   之所以步骤 ② 无需跨卡通信，是因为分块后的 $\text{SiLU}(\cdot)$ 与逐元素乘法 $\odot$ 仅在同一列位置上交互：
   $$
   \begin{aligned}
   Y &= \text{SiLU}\big([G_1, \dots, G_{P_{\text{TP}}}]\big) \odot [U_1, \dots, U_{P_{\text{TP}}}] &&\text{（代入 G 与 U 的列分块形式）} \\
   &= [\text{SiLU}(G_1) \odot U_1, \dots, \text{SiLU}(G_{P_{\text{TP}}}) \odot U_{P_{\text{TP}}}] &&\text{（逐元素算子与哈达玛积均按列独立）} \\
   &= [Y_1, \dots, Y_{P_{\text{TP}}}] &&\text{（恰好对齐行并行输入分片要求）}
   \end{aligned}
   $$

4. **低维简化算例具体计算过程（取 $P_{\text{TP}} = 2, N = 1, H = 2, D_{\text{ff}} = 4$）**：
   为使每步数值可手算核对，在此低维算例中将门控函数简化为 $\phi(x) = x$（即双线性门控 $Y = G \odot U$，逐元素独立性完全相同），给定完整输入与三个权重矩阵：
   $$
   X = \begin{bmatrix} 1 & 2 \end{bmatrix} \in \mathbb{R}^{1 \times 2}
   $$
   $$
   W_{\text{gate}} = \left[\begin{array}{cc:cc}
   1 & 0 & 2 & 1 \\
   0 & 1 & 1 & 0
   \end{array}\right] \in \mathbb{R}^{2 \times 4}, \quad
   W_{\text{up}} = \left[\begin{array}{cc:cc}
   2 & 1 & 1 & 0 \\
   1 & 1 & 0 & 2
   \end{array}\right] \in \mathbb{R}^{2 \times 4}, \quad
   W_{\text{down}} = \left[\begin{array}{cc}
   1 & 0 \\
   1 & 1 \\
   \hdashline
   0 & 1 \\
   2 & 1
   \end{array}\right] \in \mathbb{R}^{4 \times 2}
   $$
   按虚线将权重分配至两张 GPU：GPU 0 持有左半列 $W_{\text{gate}, 1}, W_{\text{up}, 1} \in \mathbb{R}^{2 \times 2}$ 与上半行 $W_{\text{down}, 1} \in \mathbb{R}^{2 \times 2}$。GPU 1 持有右半列 $W_{\text{gate}, 2}, W_{\text{up}, 2} \in \mathbb{R}^{2 \times 2}$ 与下半行 $W_{\text{down}, 2} \in \mathbb{R}^{2 \times 2}$。
   - **步骤 ①（两卡并行计算列分片投影 $G_i$ 与 $U_i$）**：
     $$
     \begin{aligned}
     G_1 &= X W_{\text{gate}, 1} = \begin{bmatrix} 1 & 2 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 0 门控投影）} \\
     U_1 &= X W_{\text{up}, 1} = \begin{bmatrix} 1 & 2 \end{bmatrix} \begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 4 & 3 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 0 上投影）} \\
     G_2 &= X W_{\text{gate}, 2} = \begin{bmatrix} 1 & 2 \end{bmatrix} \begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 4 & 1 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 1 门控投影）} \\
     U_2 &= X W_{\text{up}, 2} = \begin{bmatrix} 1 & 2 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 4 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 1 上投影）}
     \end{aligned}
     $$
   - **步骤 ②（两卡在本地独立完成逐元素门控相乘 $Y_i = G_i \odot U_i$，零通信）**：
     $$
     \begin{aligned}
     Y_1 &= G_1 \odot U_1 = \begin{bmatrix} 1 \times 4 & 2 \times 3 \end{bmatrix} = \begin{bmatrix} 4 & 6 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 0 本地门控输出）} \\
     Y_2 &= G_2 \odot U_2 = \begin{bmatrix} 4 \times 1 & 1 \times 4 \end{bmatrix} = \begin{bmatrix} 4 & 4 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 1 本地门控输出）}
     \end{aligned}
     $$
   - **步骤 ③（两卡分别与各自的行块 $W_{\text{down}, i}$ 相乘，算出部分和 $Z_i$）**：
     $$
     \begin{aligned}
     Z_1 &= Y_1 W_{\text{down}, 1} = \begin{bmatrix} 4 & 6 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 10 & 6 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 0 算出前半部分和）} \\
     Z_2 &= Y_2 W_{\text{down}, 2} = \begin{bmatrix} 4 & 4 \end{bmatrix} \begin{bmatrix} 0 & 1 \\ 2 & 1 \end{bmatrix} = \begin{bmatrix} 8 & 8 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（GPU 1 算出后半部分和）}
     \end{aligned}
     $$
   - **步骤 ④（通过算子 $g$ 执行一次 `AllReduce` 跨卡求和）**：
     $$
     \begin{aligned}
     Z &= Z_1 + Z_2 &&\text{（跨卡执行 AllReduce 求和）} \\
     &= \begin{bmatrix} 10 + 8 & 6 + 8 \end{bmatrix} &&\text{（逐元素累加两卡部分和）} \\
     &= \begin{bmatrix} 18 & 14 \end{bmatrix} \in \mathbb{R}^{1 \times 2} &&\text{（与单卡全量计算 [4,6,4,4]·W\_down 完全一致）}
     \end{aligned}
     $$

#### 自注意力块的按头切分

多头自注意力（Multi-Head Attention, MHA）在注意力头（Attention Head）维度上天然解耦：每个头独立完成点积缩放、$\text{Softmax}$ 归一化与值向量加权，直到末尾输出线性层 $W_O$ 才将各头结果线性组合。

1. **符号定义**：
   - 输入激活张量：$X \in \mathbb{R}^{B \times S \times H}$
   - 头数与头维：全局注意力头数 $N_h$，单头维度 $d_k = H / N_h$，头索引 $h \in \{1, 2, \dots, N_h\}$
   - 单头投影权重：$W_Q^{(h)}, W_K^{(h)}, W_V^{(h)} \in \mathbb{R}^{H \times d_k}$，全头拼接权重 $W_Q, W_K, W_V \in \mathbb{R}^{H \times H}$
   - 输出投影权重：$W_O \in \mathbb{R}^{H \times H}$，按头行分块表示为 $W_O = \big[(W_O^{(1)})^T, \dots, (W_O^{(N_h)})^T\big]^T$，其中 $W_O^{(h)} \in \mathbb{R}^{d_k \times H}$
   - 中间与输出张量：第 $h$ 头查询、键、值 $Q^{(h)}, K^{(h)}, V^{(h)} \in \mathbb{R}^{B \times S \times d_k}$，第 $h$ 头上下文输出 $A^{(h)} \in \mathbb{R}^{B \times S \times d_k}$，全头拼接输出 $O \in \mathbb{R}^{B \times S \times H}$，注意力块最终输出 $Z \in \mathbb{R}^{B \times S \times H}$

2. **单卡标准公式**：
   $$
   \begin{aligned}
   Q^{(h)} &= X W_Q^{(h)} \in \mathbb{R}^{B \times S \times d_k}, \quad K^{(h)} = X W_K^{(h)} \in \mathbb{R}^{B \times S \times d_k}, \quad V^{(h)} = X W_V^{(h)} \in \mathbb{R}^{B \times S \times d_k} &&\text{（单头 QKV 投影）} \\
   A^{(h)} &= \text{Softmax}\!\left(\frac{Q^{(h)} (K^{(h)})^T}{\sqrt{d_k}}\right) V^{(h)} \in \mathbb{R}^{B \times S \times d_k} &&\text{（单头缩放点积注意力）} \\
   O &= \text{Concat}\big(A^{(1)}, A^{(2)}, \dots, A^{(N_h)}\big) \in \mathbb{R}^{B \times S \times H} &&\text{（沿特征维拼接全部 N\_h 个头）} \\
   Z &= O W_O = \sum_{h=1}^{N_h} A^{(h)} W_O^{(h)} \in \mathbb{R}^{B \times S \times H} &&\text{（输出线性投影）}
   \end{aligned}
   $$

3. **张量并行通用符号分步推导（对照图 2b 的步骤 ①–④）**：
   要求全局头数 $N_h$ 能被 $P_{\text{TP}}$ 整除。<mark>每张 GPU 分配到 $N_{\text{loc}} = N_h / P_{\text{TP}}$ 个完整的注意力头，单头内部特征维 $d_k$ 與序列维 $S$ 均不切分</mark>。记第 $i$ 张卡持有的列块权重为 $W_{Q, i}, W_{K, i}, W_{V, i} \in \mathbb{R}^{H \times (H / P_{\text{TP}})}$，行块权重为 $W_{O, i} \in \mathbb{R}^{(H / P_{\text{TP}}) \times H}$。前向传播按顺序执行以下五步：
   $$
   \begin{aligned}
   \tilde{X}_i &= f_{\text{fwd}}(X) = X \in \mathbb{R}^{B \times S \times H} &&\text{（准备：入口算子 f 前向恒等输入）} \\
   Q_i &= \tilde{X}_i W_{Q, i}, \quad K_i = \tilde{X}_i W_{K, i}, \quad V_i = \tilde{X}_i W_{V, i} \in \mathbb{R}^{B \times S \times (H / P_{\text{TP}})} &&\text{（步骤 1：按头列切分 QKV 投影）} \\
   O_i &= \text{Concat}_{h \in \mathcal{H}_i}\!\left[\text{Softmax}\!\left(\frac{Q^{(h)} (K^{(h)})^T}{\sqrt{d_k}}\right) V^{(h)}\right] \in \mathbb{R}^{B \times S \times (H / P_{\text{TP}})} &&\text{（步骤 2：本卡 N\_h/P\_TP 个头独立算注意力）} \\
   Z_i &= O_i W_{O, i} \in \mathbb{R}^{B \times S \times H} &&\text{（步骤 3：行并行输出投影，得部分和）} \\
   Z &= g_{\text{fwd}}(Z_i) = \sum_{i=1}^{P_{\text{TP}}} Z_i \in \mathbb{R}^{B \times S \times H} &&\text{（步骤 4：算子 g 执行 AllReduce 求和）}
   \end{aligned}
   $$

4. **低维简化算例具体计算过程（取 $P_{\text{TP}} = 2, B = 1, S = 2, H = 2, N_h = 2, d_k = 1$）**：
   设序列包含 $S = 2$ 个词元，隐藏维 $H = 2$，共 $N_h = 2$ 个注意力头（单头维度 $d_k = 1$，缩放因子 $\sqrt{d_k} = 1$）。GPU 0 负责第 $1$ 个头（$h=1$），GPU 1 负责第 $2$ 个头（$h=2$）。给定输入矩阵 $X \in \mathbb{R}^{2 \times 2}$ 与切分后的各头权重：
   $$
   X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \in \mathbb{R}^{2 \times 2}
   $$
   $$
   \text{GPU 0 (Head 1): } W_{Q,1} = \begin{bmatrix} 1 \\ 1 \end{bmatrix},\ W_{K,1} = \begin{bmatrix} 1 \\ 1 \end{bmatrix},\ W_{V,1} = \begin{bmatrix} 2 \\ 4 \end{bmatrix} \in \mathbb{R}^{2 \times 1},\quad W_{O,1} = \begin{bmatrix} 1 & 0 \end{bmatrix} \in \mathbb{R}^{1 \times 2}
   $$
   $$
   \text{GPU 1 (Head 2): } W_{Q,2} = \begin{bmatrix} 1 \\ 1 \end{bmatrix},\ W_{K,2} = \begin{bmatrix} 1 \\ 1 \end{bmatrix},\ W_{V,2} = \begin{bmatrix} 6 \\ 2 \end{bmatrix} \in \mathbb{R}^{2 \times 1},\quad W_{O,2} = \begin{bmatrix} 1 & 2 \end{bmatrix} \in \mathbb{R}^{1 \times 2}
   $$
   - **步骤 ①（两卡各自计算负责头的 $Q_i, K_i, V_i \in \mathbb{R}^{2 \times 1}$）**：
     $$
     \begin{aligned}
     Q_1 &= X W_{Q,1} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad K_1 = X W_{K,1} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad V_1 = X W_{V,1} = \begin{bmatrix} 2 \\ 4 \end{bmatrix} &&\text{（GPU 0 算出 Head 1 的 QKV）} \\
     Q_2 &= X W_{Q,2} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad K_2 = X W_{K,2} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad V_2 = X W_{V,2} = \begin{bmatrix} 6 \\ 2 \end{bmatrix} &&\text{（GPU 1 算出 Head 2 的 QKV）}
     \end{aligned}
     $$
   - **步骤 ②（两卡在本地独立计算 $2 \times 2$ 注意力矩阵与上下文向量 $O_i \in \mathbb{R}^{2 \times 1}$，零通信）**：
     由于 $Q_i K_i^T = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$，每行两个元素相等，经 $\text{Softmax}$ 归一化后每行权重均为 $\begin{bmatrix} 0.5 & 0.5 \end{bmatrix}$：
     $$
     \begin{aligned}
     O_1 &= \text{Softmax}(Q_1 K_1^T) V_1 = \begin{bmatrix} 0.5 & 0.5 \\ 0.5 & 0.5 \end{bmatrix} \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \end{bmatrix} \in \mathbb{R}^{2 \times 1} &&\text{（GPU 0 算出 Head 1 输出）} \\
     O_2 &= \text{Softmax}(Q_2 K_2^T) V_2 = \begin{bmatrix} 0.5 & 0.5 \\ 0.5 & 0.5 \end{bmatrix} \begin{bmatrix} 6 \\ 2 \end{bmatrix} = \begin{bmatrix} 4 \\ 4 \end{bmatrix} \in \mathbb{R}^{2 \times 1} &&\text{（GPU 1 算出 Head 2 输出）}
     \end{aligned}
     $$
   - **步骤 ③（两卡分别将 $O_i \in \mathbb{R}^{2 \times 1}$ 与行分片 $W_{O, i} \in \mathbb{R}^{1 \times 2}$ 相乘，产出部分和 $Z_i \in \mathbb{R}^{2 \times 2}$）**：
     $$
     \begin{aligned}
     Z_1 &= O_1 W_{O,1} = \begin{bmatrix} 3 \\ 3 \end{bmatrix} \begin{bmatrix} 1 & 0 \end{bmatrix} = \begin{bmatrix} 3 & 0 \\ 3 & 0 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（GPU 0 产出 Head 1 的投影贡献）} \\
     Z_2 &= O_2 W_{O,2} = \begin{bmatrix} 4 \\ 4 \end{bmatrix} \begin{bmatrix} 1 & 2 \end{bmatrix} = \begin{bmatrix} 4 & 8 \\ 4 & 8 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（GPU 1 产出 Head 2 的投影贡献）}
     \end{aligned}
     $$
   - **步骤 ④（通过算子 $g$ 执行一次 `AllReduce` 求和，汇总全部头的投影贡献）**：
     $$
     \begin{aligned}
     Z &= Z_1 + Z_2 &&\text{（跨卡执行 AllReduce 求和）} \\
     &= \begin{bmatrix} 3 + 4 & 0 + 8 \\ 3 + 4 & 0 + 8 \end{bmatrix} &&\text{（累加两个注意力头的输出投影）} \\
     &= \begin{bmatrix} 7 & 8 \\ 7 & 8 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（与单卡拼接 [O\_1, O\_2] 乘 W\_O 完全一致）}
     \end{aligned}
     $$

> **工程边界（GQA 头数整除与 KV 头复制条件）**：在分组查询注意力（GQA）中，查询头数 $N_h$ 与键值头数 $N_{\text{kv}}$ 满足 $N_h > N_{\text{kv}}$。
> - 当 $P_{\text{TP}} \le N_{\text{kv}}$ 且 $N_{\text{kv}} \bmod P_{\text{TP}} = 0$ 时，每卡持有 $N_h / P_{\text{TP}}$ 个 Q 头与 $N_{\text{kv}} / P_{\text{TP}}$ 个 KV 头。
> - 当 $P_{\text{TP}} > N_{\text{kv}}$ 时，KV 头无法继续细分，工程实现将每个 KV 头在 $P_{\text{TP}} / N_{\text{kv}}$ 张相邻 GPU 上复制存储，此时 KV 权重与 KV Cache 容量不再随 $P_{\text{TP}}$ 继续下降。

#### 词表嵌入与输出层的并行切分

模型首尾的词表嵌入层（Embedding Layer）与语言模型输出头（LM Head）共享相同的词表维度 $V$。

1. **符号定义与单卡标准公式**：
   - 词元索引与独热表示：输入词元 ID 序列 $t \in \{0, 1, \dots, V-1\}^N$，其等价独热（One-Hot）矩阵记为 $I_{\text{hot}} \in \{0, 1\}^{N \times V}$，真实目标标签记为 $y \in \{0, 1, \dots, V-1\}^N$
   - 权重与输出张量：嵌入权重矩阵 $W_{\text{emb}} \in \mathbb{R}^{V \times H}$，最末层隐藏状态 $X_{\text{last}} \in \mathbb{R}^{N \times H}$，输出投影权重 $W_{\text{head}} \in \mathbb{R}^{H \times V}$，未归一化对数几率（Logits）矩阵 $L \in \mathbb{R}^{N \times V}$

   单卡下词表查表、输出 Logits 计算以及第 $n$ 个词元的交叉熵损失（Cross-Entropy Loss）标准公式分别为：
   $$
   \begin{aligned}
   E &= I_{\text{hot}} W_{\text{emb}} \in \mathbb{R}^{N \times H} &&\text{（输入嵌入查表等价矩阵乘法）} \\
   L &= X_{\text{last}} W_{\text{head}} \in \mathbb{R}^{N \times V} &&\text{（输出层投影生成全词表 Logits）} \\
   \mathcal{L}_n &= \ln\!\left(\sum_{v=0}^{V-1} \exp(L_{n, v})\right) - L_{n, y_n} \in \mathbb{R} &&\text{（第 n 个位置的交叉熵损失）}
   \end{aligned}
   $$

2. **张量并行通用符号分步推导**：
   - **输入嵌入层按词表行切分（`RowwiseParallel`）**：将 $W_{\text{emb}} \in \mathbb{R}^{V \times H}$ 沿词表行方向均分为 $P_{\text{TP}}$ 块，第 $i$ 张卡仅持有词表区间 $\mathcal{V}_i = \big[(i-1)\frac{V}{P_{\text{TP}}}, i\frac{V}{P_{\text{TP}}}\big)$ 对应的行块 $W_{\text{emb}, i} \in \mathbb{R}^{(V / P_{\text{TP}}) \times H}$：
     $$
     \begin{aligned}
     E_{i, n} &= \mathbb{I}(t_n \in \mathcal{V}_i) \cdot W_{\text{emb}, i}\!\left[t_n - (i-1)\frac{V}{P_{\text{TP}}}\right] \in \mathbb{R}^{1 \times H} &&\text{（步骤 1：命中本卡词表则查表，否则置零向量）} \\
     E &= \sum_{i=1}^{P_{\text{TP}}} E_i \in \mathbb{R}^{N \times H} &&\text{（步骤 2：跨卡执行 AllReduce 求和还原完整嵌入）}
     \end{aligned}
     $$
   - **输出层按词表列切分与损失并行（`ColwiseParallel` + `Loss Parallel`）**：将 $W_{\text{head}} \in \mathbb{R}^{H \times V}$ 沿词表列方向均分为 $P_{\text{TP}}$ 块，第 $i$ 张卡持有 $W_{\text{head}, i} \in \mathbb{R}^{H \times (V / P_{\text{TP}})}$。通过分步规约直接从分片 Logits 算出全局交叉熵损失，彻底避免在单卡上拼接体积巨大的 $L \in \mathbb{R}^{N \times V}$：
     $$
     \begin{aligned}
     L_i &= X_{\text{last}} W_{\text{head}, i} \in \mathbb{R}^{N \times (V / P_{\text{TP}})} &&\text{（步骤 1：各卡独立算出 1/P\_TP 词表的 Logits）} \\
     m_{i, n} &= \max_{v \in \mathcal{V}_i} L_{i, n, v} \in \mathbb{R} &&\text{（步骤 2：各卡求本地词表区间最大值）} \\
     m_n &= \text{AllReduce}_{\text{MAX}}(m_{i, n}) \in \mathbb{R} &&\text{（步骤 3：跨卡同步单标量全局最大值，防指数溢出）} \\
     s_{i, n} &= \sum_{v \in \mathcal{V}_i} \exp(L_{i, n, v} - m_n) \in \mathbb{R} &&\text{（步骤 4：各卡求平移后的本地指数和）} \\
     s_n &= \text{AllReduce}_{\text{SUM}}(s_{i, n}) \in \mathbb{R} &&\text{（步骤 5：跨卡同步单标量全局指数和）} \\
     \mathcal{L}_n &= m_n + \ln(s_n) - \sum_{i=1}^{P_{\text{TP}}} \mathbb{I}(y_n \in \mathcal{V}_i)\, L_{i, n, y_n} &&\text{（步骤 6：合成精确交叉熵损失）}
     \end{aligned}
     $$

### 纯张量并行的激活冗余边界

**纯张量并行仅切分了共轭算子 $f$ 与 $g$ 内部的线性层权重和中间激活，而位于 $f$ 与 $g$ 外部的层归一化、残差连接与 Dropout 激活仍在所有 TP 设备上完全复制。**

写出单个 Transformer 子层（以 Pre-Norm 结构为例）包含归一化与残差主干的完整前向方程：

$$
\begin{aligned}
N &= \text{RMSNorm}(X) \in \mathbb{R}^{B \times S \times H} &&\text{（阶段 A：层归一化，位于算子 f 之前）} \\
Z &= g_{\text{fwd}}\Big(\text{SubLayer}_{\text{TP}}\big(f_{\text{fwd}}(N)\big)\Big) \in \mathbb{R}^{B \times S \times H} &&\text{（阶段 B：TP 计算区，内部激活已按 1/P\_TP 切分）} \\
X_{\text{out}} &= X + \text{Dropout}(Z) \in \mathbb{R}^{B \times S \times H} &&\text{（阶段 C：Dropout 与残差相加，位于算子 g 之后）}
\end{aligned}
$$

在纯张量并行（Pure TP）模式下，出口算子 $g_{\text{fwd}}$ 执行的是 `AllReduce`，这意味着每一张 GPU 在离开阶段 B 时都拿到了一份完整形状为 $[B, S, H]$ 的输出 $Z$。随后的阶段 C（`Dropout` 与残差连接）以及下一子层的阶段 A（`RMSNorm`）在全部 $P_{\text{TP}}$ 张 GPU 上输入相同、输出相同。<mark>在分布式训练中，阶段 A 与阶段 C 必须为反向求导保留的前向激活张量完全不随 $P_{\text{TP}}$ 的增大而缩减，成为制约长序列训练的显存瓶颈</mark>。

## 序列并行

纯张量并行在算子 $f$ 与 $g$ 外部遗留了形状为 $[B, S, H]$ 的激活复制区，而该区域内的 `RMSNorm`、`LayerNorm`、`Dropout` 与残差加法在序列维度 $S$ 的不同词元位置之间互不耦合。那么，能否按序列维度 $S$ 切分这一区域的激活？如果可以，序列切分的并行度 $P_{\text{SP}}$ 又该如何与 $P_{\text{TP}}$ 配合才能不额外增加通信开销？

### 序列并行原理

**序列并行将张量并行区域之外、各词元位置相互独立的非矩阵乘法运算沿序列维度 $S$ 均分到多张 GPU 上；当令序列并行度 $P_{\text{SP}} = P_{\text{TP}}$ 并复用同一组 TP GPU 时，只需把原有 `AllReduce` 拆成一进一出的两次半程通信，即可在不增加任何额外通信字节的前提下将非矩阵乘法区的激活显存降至 $1 / P_{\text{TP}}$。**

> **序列并行（Sequence Parallelism, SP）**：一种沿序列长度维度 $S$ 切分激活张量的并行策略（最早与选择性激活重计算一同系统阐述于 [Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198)）。设序列并行度为 $P_{\text{SP}}$，原本完整的激活张量 $[B, S, H]$ 被切分为每张 GPU 仅持有的序列分片 $[B, S / P_{\text{SP}}, H]$，从而让 `LayerNorm`/`RMSNorm`、`Dropout` 与残差连接的激活显存降为原来的 $1 / P_{\text{SP}}$。

**为什么通常令 $P_{\text{SP}} = P_{\text{TP}}$（直接复用同一组 GPU），而不单独设一个独立的 $P_{\text{SP}}$？**

初学时很容易产生一个疑问：既然 SP 是切分序列维 $S$，为什么它的显存缩减系数不是独立的 $P_{\text{SP}}$，而是直接写成了 $P_{\text{TP}}$？这源于两种并行在通信拓扑上的协同设计：

1. **若强行使用独立并行度 $P_{\text{SP}} \ne P_{\text{TP}}$（或另一组独立的 GPU）**：TP 计算区内部仍需要在 $P_{\text{TP}}$ 张卡上做 `AllReduce`；而走出 TP 区进入 SP 区时，还必须额外在 $P_{\text{SP}}$ 张卡上执行一轮跨卡重排通信才能把激活切分或拼合，总通信开销不降反增。
2. **若刻意令 $P_{\text{SP}} = P_{\text{TP}}$ 且直接复用这同一组 $P_{\text{TP}}$ 张 GPU**：从底层通信协议来看，作用在 $P_{\text{TP}}$ 张 GPU 上的 1 次 `AllReduce`，物理上本就等价于这同一组 GPU 上的「1 次 `ReduceScatter` + 1 次 `AllGather`」。只要让序列分片数恰好等于 $P_{\text{TP}}$，就可以直接把 TP 行并行末尾的 `AllReduce` 拆开——在离开 TP 区时用 `ReduceScatter` 顺手把求和结果按 $S / P_{\text{TP}}$ 切分给这 $P_{\text{TP}}$ 张卡，在下次进入 TP 区前用 `AllGather` 把这 $P_{\text{TP}}$ 张卡的分片拼回完整 $S$。**一字节额外通信都没有增加，就把非矩阵乘法区的激活显存降到了 $1 / P_{\text{TP}}$**。

因此，与 TP 搭配使用的 SP 本质上是「不新增卡数、不新增通信组」的零成本伴生优化，工程框架中也通常只提供开启开关（如 `--sequence-parallel`）而非独立的并行度参数；此时 $P_{\text{SP}} \equiv P_{\text{TP}}$。

::: warning 概念辨析：与 TP 伴生的序列并行（SP） vs. 独立的上下文并行（Context Parallelism, CP）
1. **伴生序列并行（SP，本章讨论对象）**：强绑定 $P_{\text{SP}} = P_{\text{TP}}$，只切分 TP 区外部的 `LayerNorm`/`RMSNorm`、`Dropout` 与残差主干；进入自注意力和 MLP 之前通过 `AllGather` 恢复完整序列 $S$，用来消除纯 TP 留下的未分片激活冗余。
2. **上下文并行（Context Parallelism, CP）**：是一个**独立于 TP 的并行维度**，拥有自己独立的并行度 $P_{\text{CP}}$ 与通信组（即使 $P_{\text{TP}} = 1$ 也能单独开启）。它将包括自注意力 $Q, K, V$ 与 MLP 在内的全网络所有算子全程按 $S / P_{\text{CP}}$ 切分，专门用于突破 $32\text{K}\text{–}1\text{M}$ 超长上下文序列。
:::

**层归一化（RMSNorm）的符号定义与序列独立性公式**

先写出均方根层归一化（Root Mean Square Layer Normalization, `RMSNorm`）的严格符号定义与单词元计算公式：

- **输入与参数**：输入激活张量 $X \in \mathbb{R}^{B \times S \times H}$，其中第 $b$ 个样本、第 $t \in \{1, \dots, S\}$ 个词元位置的隐藏向量记为 $x_{b, t} \in \mathbb{R}^{H}$，第 $j \in \{1, \dots, H\}$ 个特征分量记为 $x_{b, t, j} \in \mathbb{R}$。可训练缩放参数向量记为 $\gamma \in \mathbb{R}^{H}$，数值稳定常数记为 $\epsilon > 0$。
- **单词元标准归一化公式**：
  $$
  \begin{aligned}
  \text{RMS}(x_{b, t}) &= \sqrt{\frac{1}{H} \sum_{j=1}^{H} x_{b, t, j}^2 + \epsilon} \in \mathbb{R} &&\text{（步骤 1：仅沿单个词元的隐藏维 H 求均方根）} \\
  n_{b, t, j} &= \frac{x_{b, t, j}}{\text{RMS}(x_{b, t})} \cdot \gamma_j \in \mathbb{R} &&\text{（步骤 2：逐特征分量归一化并乘缩放系数）}
  \end{aligned}
  $$

观察步骤 1 的求和下标 $\sum_{j=1}^{H}$：求均方根只遍历隐藏维 $j \in \{1, \dots, H\}$，**完全不跨序列位置 $t$ 求和**。因此将序列维 $S$ 切分为 $P_{\text{TP}}$ 段 $X = \text{Concat}_{\text{seq}}(X_{s, 1}, \dots, X_{s, P_{\text{TP}}})$（其中每段 $X_{s, i} \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H}$ 均保留完整的隐藏维 $H$）时，各卡在本地对 $X_{s, i}$ 独立执行 `RMSNorm` 与在完整 $X$ 上执行严格等价：

$$
\text{RMSNorm}\big(\text{Concat}_{\text{seq}}(X_{s, 1}, \dots, X_{s, P_{\text{TP}}})\big) = \text{Concat}_{\text{seq}}\big(\text{RMSNorm}(X_{s, 1}), \dots, \text{RMSNorm}(X_{s, P_{\text{TP}}})\big)
$$

### 通信等价转换机制

与纯 TP 中的 $f$ 和 $g$ 一样，序列并行中的 $g$ 与 $\bar{g}$ 同样**不是神经网络层**，而是不包含任何可训练参数的纯通信包装算子。为了在「按序列维切分的 SP 区」与「按特征维切分的 TP 区」之间切换张量分布形态，序列并行将纯 TP 的 $f$ 和 $g$ 替换为互为前反向共轭镜像的一对集合通信算子：$g$（前向 `AllGather` / 反向 `ReduceScatter`）与 $\bar{g}$（前向 `ReduceScatter` / 反向 `AllGather`）。

![单层 SP 到 TP 到 SP 区域跃迁与张量切分轴变换图](/images/distributed-parallel/tensor-parallel/tp-sp-lifecycle.svg)

*图 3：2 卡视角下单个 Transformer 子层内「区域 1：SP 区」$\xrightarrow{g}$「区域 2：TP 区」$\xrightarrow{\bar{g}}$「区域 3：SP 区」的七步前向计算流与共轭通信算子。*

#### 前向与反向通用符号分步推导

对照图 3 的编号 ①–⑦，设第 $i$ 张 GPU 持有的主干输入序列分片为 $X_{s, i} \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H}$，列并行权重为 $A_i \in \mathbb{R}^{H \times (D / P_{\text{TP}})}$，行并行权重为 $B_i \in \mathbb{R}^{(D / P_{\text{TP}}) \times H}$。

1. **前向传播（Forward Pass）七步序列**：
   $$
   \begin{aligned}
   N_{s, i} &= \text{RMSNorm}(X_{s, i}) \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H} &&\text{（步骤 1：SP 区本地执行层归一化，零通信）} \\
   N &= g_{\text{fwd}}(N_{s, i}) = \text{AllGather}_{\text{seq}}(N_{s, 1}, \dots, N_{s, P_{\text{TP}}}) \in \mathbb{R}^{B \times S \times H} &&\text{（步骤 2：算子 g 前向沿序列维全收集，恢复完整 S）} \\
   U_i &= N A_i \in \mathbb{R}^{B \times S \times (D / P_{\text{TP}})} &&\text{（步骤 3：TP 区本地执行列并行 GEMM）} \\
   Y_i &= \sigma(U_i) \in \mathbb{R}^{B \times S \times (D / P_{\text{TP}})} &&\text{（步骤 4：TP 区本地执行非线性激活或分头注意力）} \\
   Z_i &= Y_i B_i \in \mathbb{R}^{B \times S \times H} &&\text{（步骤 5：TP 区本地执行行并行 GEMM，得全序列部分和）} \\
   Z_{s, i} &= \bar{g}_{\text{fwd}}(Z_i) = \text{ReduceScatter}_{\text{SUM, seq}}(Z_1, \dots, Z_{P_{\text{TP}}})_i \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H} &&\text{（步骤 6：算子 ḡ 前向跨卡求和并沿序列维切分）} \\
   X'_{s, i} &= X_{s, i} + \text{Dropout}(Z_{s, i}) \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H} &&\text{（步骤 7：SP 区本地执行 Dropout 与残差相加）}
   \end{aligned}
   $$
   其中步骤 ⑥ 的归约散射（`ReduceScatter`）在代数上等价于先对所有卡的部分和求总和 $Z = \sum_{j=1}^{P_{\text{TP}}} Z_j \in \mathbb{R}^{B \times S \times H}$，再将 $Z$ 沿序列维切出第 $i$ 段分片 $Z_{s, i}$ 交给第 $i$ 张 GPU。

2. **反向传播（Backward Pass，已知上游序列分片梯度 $\nabla_{X'_{s, i}} \mathcal{L} \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H}$）七步序列**：
   在反向传播中，由于前向 `ReduceScatter` 的共轭算子是 `AllGather`，前向 `AllGather` 的共轭算子是 `ReduceScatter`，梯度按逆序流转如下：
   $$
   \begin{aligned}
   \nabla_{Z_{s, i}} \mathcal{L} &= \text{Dropout}_{\text{bwd}}(\nabla_{X'_{s, i}} \mathcal{L}) \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H} &&\text{（步骤 1：SP 区本地反传穿过残差 Dropout）} \\
   \nabla_Z \mathcal{L} &= \bar{g}_{\text{bwd}}(\nabla_{Z_{s, i}} \mathcal{L}) = \text{AllGather}_{\text{seq}}(\nabla_{Z_{s, 1}} \mathcal{L}, \dots, \nabla_{Z_{s, P_{\text{TP}}}} \mathcal{L}) \in \mathbb{R}^{B \times S \times H} &&\text{（步骤 2：算子 ḡ 反向沿序列维全收集，拼出完整梯度）} \\
   \nabla_{B_i} \mathcal{L} &= Y_i^T (\nabla_Z \mathcal{L}), \quad \nabla_{Y_i} \mathcal{L} = (\nabla_Z \mathcal{L}) B_i^T \in \mathbb{R}^{B \times S \times (D / P_{\text{TP}})} &&\text{（步骤 3：TP 区本地求 B\_i 梯度并反传至 Y\_i）} \\
   \nabla_{U_i} \mathcal{L} &= \nabla_{Y_i} \mathcal{L} \odot \sigma'(U_i) \in \mathbb{R}^{B \times S \times (D / P_{\text{TP}})} &&\text{（步骤 4：TP 区本地反传穿过非线性函数）} \\
   \nabla_{A_i} \mathcal{L} &= N^T (\nabla_{U_i} \mathcal{L}), \quad \nabla_{N_i} \mathcal{L} = (\nabla_{U_i} \mathcal{L}) A_i^T \in \mathbb{R}^{B \times S \times H} &&\text{（步骤 5：TP 区本地求 A\_i 梯度并算出输入梯度部分和）} \\
   \nabla_{N_{s, i}} \mathcal{L} &= g_{\text{bwd}}(\nabla_{N_i} \mathcal{L}) = \text{ReduceScatter}_{\text{SUM, seq}}(\nabla_{N_1} \mathcal{L}, \dots, \nabla_{N_{P_{\text{TP}}}} \mathcal{L})_i \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H} &&\text{（步骤 6：算子 g 反向跨卡求和并切出本卡序列分片梯度）} \\
   \nabla_{X_{s, i}} \mathcal{L} &= \nabla_{X'_{s, i}} \mathcal{L} + \text{RMSNorm}_{\text{bwd}}(\nabla_{N_{s, i}} \mathcal{L}) \in \mathbb{R}^{B \times (S / P_{\text{TP}}) \times H} &&\text{（步骤 7：SP 区本地反传穿过 RMSNorm 并汇合残差梯度）}
   \end{aligned}
   $$
   由于在环形（Ring）集合通信中，1 次 `AllReduce` 的物理传输过程本就由 1 次 `ReduceScatter` 加 1 次 `AllGather` 组成，因此 <mark>将纯 TP 的单次 `AllReduce` 拆解为 SP 入口的 `AllGather` 与 SP 出口的 `ReduceScatter`，前后向总通信字节数与纯 TP 严格相等</mark>。

#### 低维简化算例：追踪 SP $\to$ TP $\to$ SP 的具体矩阵数值流转

取 $P_{\text{TP}} = 2$、$B = 1$、序列长度 $S = 4$（共 4 个词元，切分后每张卡仅负责 $S / P_{\text{TP}} = 2$ 个词元）、隐藏维 $H = 2$、中间维 $D = 2$。为便于手算，设归一化层与非线性层均为恒等映射（即 $N_{s, i} = X_{s, i}$，$Y_i = U_i$，且无 Dropout）。给定完整 4 词元输入矩阵 $X \in \mathbb{R}^{4 \times 2}$、列并行权重 $A = [A_1 \mid A_2] \in \mathbb{R}^{2 \times 2}$ 与行并行权重 $B = [B_1^T \mid B_2^T]^T \in \mathbb{R}^{2 \times 2}$：

$$
X = \begin{bmatrix} X_{s, 1} \\ \hdashline X_{s, 2} \end{bmatrix} = \left[\begin{array}{cc}
1 & 2 \\
3 & 0 \\
\hdashline
2 & 1 \\
0 & 4
\end{array}\right] \in \mathbb{R}^{4 \times 2}, \qquad
A = \left[\begin{array}{c:c}
1 & 2 \\
1 & 0
\end{array}\right] \in \mathbb{R}^{2 \times 2}, \qquad
B = \left[\begin{array}{cc}
1 & 0 \\
\hdashline
1 & 1
\end{array}\right] \in \mathbb{R}^{2 \times 2}
$$

下面按图 3 的步骤顺序，一步一行写出 GPU 0 与 GPU 1 上的具体矩阵数值：

- **步骤 ①（区域 1 SP 区：各卡仅驻留 $S / 2 = 2$ 行词元分片，本地完成归一化）**：
  $$
  \begin{aligned}
  N_{s, 1} &= X_{s, 1} = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（驻留 GPU 0 的前 2 个词元）} \\
  N_{s, 2} &= X_{s, 2} = \begin{bmatrix} 2 & 1 \\ 0 & 4 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（驻留 GPU 1 的后 2 个词元）}
  \end{aligned}
  $$
- **步骤 ②（跃迁算子 $g$：执行前向 `AllGather` 沿序列行方向拼接，两卡均获得完整 4 行序列 $N \in \mathbb{R}^{4 \times 2}$）**：
  $$
  \begin{aligned}
  N &= \text{AllGather}_{\text{seq}}(N_{s, 1}, N_{s, 2}) = \begin{bmatrix} N_{s, 1} \\ N_{s, 2} \end{bmatrix} &&\text{（沿序列维拼接两卡分片）} \\
  &= \begin{bmatrix} 1 & 2 \\ 3 & 0 \\ 2 & 1 \\ 0 & 4 \end{bmatrix} \in \mathbb{R}^{4 \times 2} &&\text{（两卡均获得完整 4x2 激活）}
  \end{aligned}
  $$
- **步骤 ③–④（区域 2 TP 区：两卡分别用完整序列 $N \in \mathbb{R}^{4 \times 2}$ 乘以各自的列分片 $A_i \in \mathbb{R}^{2 \times 1}$，得到特征分片 $Y_i \in \mathbb{R}^{4 \times 1}$）**：
  $$
  \begin{aligned}
  Y_1 &= N A_1 = \begin{bmatrix} 1 & 2 \\ 3 & 0 \\ 2 & 1 \\ 0 & 4 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \\ 3 \\ 4 \end{bmatrix} \in \mathbb{R}^{4 \times 1} &&\text{（GPU 0 算出全部 4 个词元的第 1 维特征）} \\
  Y_2 &= N A_2 = \begin{bmatrix} 1 & 2 \\ 3 & 0 \\ 2 & 1 \\ 0 & 4 \end{bmatrix} \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 6 \\ 4 \\ 0 \end{bmatrix} \in \mathbb{R}^{4 \times 1} &&\text{（GPU 1 算出全部 4 个词元的第 2 维特征）}
  \end{aligned}
  $$
- **步骤 ⑤（区域 2 TP 区：两卡分别将 $Y_i \in \mathbb{R}^{4 \times 1}$ 与行分片 $B_i \in \mathbb{R}^{1 \times 2}$ 相乘，产出全序列部分和 $Z_i \in \mathbb{R}^{4 \times 2}$）**：
  $$
  \begin{aligned}
  Z_1 &= Y_1 B_1 = \begin{bmatrix} 3 \\ 3 \\ 3 \\ 4 \end{bmatrix} \begin{bmatrix} 1 & 0 \end{bmatrix} = \left[\begin{array}{cc}
  3 & 0 \\
  3 & 0 \\
  \hdashline
  3 & 0 \\
  4 & 0
  \end{array}\right] \in \mathbb{R}^{4 \times 2} &&\text{（GPU 0 产出的 4 词元部分和）} \\
  Z_2 &= Y_2 B_2 = \begin{bmatrix} 2 \\ 6 \\ 4 \\ 0 \end{bmatrix} \begin{bmatrix} 1 & 1 \end{bmatrix} = \left[\begin{array}{cc}
  2 & 2 \\
  6 & 6 \\
  \hdashline
  4 & 4 \\
  0 & 0
  \end{array}\right] \in \mathbb{R}^{4 \times 2} &&\text{（GPU 1 产出的 4 词元部分和）}
  \end{aligned}
  $$
- **步骤 ⑥（跃迁算子 $\bar{g}$：执行前向 `ReduceScatter`，将 $Z_1 + Z_2$ 的上半块前 2 个词元归约至 GPU 0，下半块后 2 个词元归约至 GPU 1）**：
  $$
  \begin{aligned}
  Z_{s, 1} &= \begin{bmatrix} 3 & 0 \\ 3 & 0 \end{bmatrix} + \begin{bmatrix} 2 & 2 \\ 6 & 6 \end{bmatrix} = \begin{bmatrix} 5 & 2 \\ 9 & 6 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（GPU 0 仅接收词元 1,2 的归约总和）} \\
  Z_{s, 2} &= \begin{bmatrix} 3 & 0 \\ 4 & 0 \end{bmatrix} + \begin{bmatrix} 4 & 4 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 7 & 4 \\ 4 & 0 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（GPU 1 仅接收词元 3,4 的归约总和）}
  \end{aligned}
  $$
- **步骤 ⑦（区域 3 SP 区：两卡各自在本地将 $2 \times 2$ 序列分片与残差分片 $X_{s, i}$ 相加，零通信进入下一子层）**：
  $$
  \begin{aligned}
  X'_{s, 1} &= X_{s, 1} + Z_{s, 1} = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix} + \begin{bmatrix} 5 & 2 \\ 9 & 6 \end{bmatrix} = \begin{bmatrix} 6 & 4 \\ 12 & 6 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（GPU 0 残差输出分片）} \\
  X'_{s, 2} &= X_{s, 2} + Z_{s, 2} = \begin{bmatrix} 2 & 1 \\ 0 & 4 \end{bmatrix} + \begin{bmatrix} 7 & 4 \\ 4 & 0 \end{bmatrix} = \begin{bmatrix} 9 & 5 \\ 4 & 4 \end{bmatrix} \in \mathbb{R}^{2 \times 2} &&\text{（GPU 1 残差输出分片）}
  \end{aligned}
  $$

### 序列并行的显存收益与适用边界

**开启序列并行后，单层 Transformer 的全部前向激活显存均与张量并行度 $P_{\text{TP}}$ 成严格反比，彻底消除了纯张量并行中固定残留的 $10 B S H$ 字节未分片激活项。**

**1. 单层激活显存账本的通用符号分步推导**

依据 [Korthikanti et al.（2022）](https://arxiv.org/abs/2205.05198) 对标准 16-bit 混合精度训练（每个浮点数占 $2\text{ Bytes}$，每个 `Dropout` 布尔掩码占 $1\text{ Byte}$，标准 MLP 中间维取 $D_{\text{ff}} = 4 H$）的激活显存建模，逐项推导单层 Transformer 为反向求导必须驻留的前向激活字节数。

![单层 Transformer 网络结构与反向求导需保存的前向激活位置标注](/images/distributed-parallel/tensor-parallel/layer-activation-map.svg)

*图 4：单个 Transformer 层由子层 1 自注意力块（a）与子层 2 MLP 块（b）串联构成；主链下方标注了每个位置必须保存的前向激活张量及其所属区域（暖琥珀色为纯 TP 未切分的非 TP 区，蓝色与绿色为 TP 已切分计算区，虚线灰框表示不保存线性输出）。*

对照图 4 标注的网络结构逐层清点前向激活，先明确一条反向传播规则：**线性层 $Y = X W$ 在反向计算权重梯度 $\nabla_W \mathcal{L} = X^T (\nabla_Y \mathcal{L})$ 时，只需要保留「自己的输入 $X$」，永远不需要保存「自己的输出 $Y$」**——除非紧接在它后面的算子（如非线性激活 $\sigma$ 或层归一化）需要读取 $Y$ 作为输入来求导。

1. **自注意力块内部（图 4a 蓝/绿 TP 计算区）需保存的前向激活 $M_{\text{Attn}}^{\text{TP}}$**：
   - 投影生成的 $Q_i, K_i, V_i \in \mathbb{R}^{B \times S \times (H / P_{\text{TP}})}$：共 $3$ 个张量，占 $3 \times 2 \frac{B S H}{P_{\text{TP}}} = \frac{6}{P_{\text{TP}}} B S H$ 字节。
   - 注意力上下文聚合输出 $O_i \in \mathbb{R}^{B \times S \times (H / P_{\text{TP}})}$（即输出线性层 $W_{O,i}$ 的输入，供反向算 $\nabla_{W_{O,i}} \mathcal{L} = O_i^T \nabla_Z \mathcal{L}$ 使用）：占 $\frac{2}{P_{\text{TP}}} B S H$ 字节。至于 $W_{O,i}$ 的输出 $Z_{\text{attn}}$，紧接着进入残差 `Dropout` 和加法，反向求导无需读取 $Z_{\text{attn}}$ 的前向值，故不保存。
   - 注意力分数矩阵 $Q_i K_i^T$、$\text{Softmax}$ 输出（各占 $\frac{2}{P_{\text{TP}}} B N_h S^2$ 字节）与注意力 `Dropout` 掩码（占 $\frac{1}{P_{\text{TP}}} B N_h S^2$ 字节）：合计占 $\frac{5 B N_h S^2}{P_{\text{TP}}} = \frac{5 N_h S}{H \cdot P_{\text{TP}}} B S H$ 字节。
   $$
   M_{\text{Attn}}^{\text{TP}} = \frac{B S H}{P_{\text{TP}}}\left(8 + 5\,\frac{N_h S}{H}\right)\ \text{Bytes}
   $$
2. **MLP 块内部（图 4b 蓝/绿 TP 计算区，以标准两层 $4H$ 线性层计）需保存的前向激活 $M_{\text{MLP}}^{\text{TP}}$**：
   - 第一层列并行升维输出 $U_i \in \mathbb{R}^{B \times S \times (4 H / P_{\text{TP}})}$（即紧随其后的非线性函数 $\sigma(U_i)$ 的输入，供计算导数 $\sigma'(U_i)$ 使用）：占 $2 \times \frac{4 B S H}{P_{\text{TP}}} = \frac{8}{P_{\text{TP}}} B S H$ 字节。
   - 非线性激活输出 $Y_i \in \mathbb{R}^{B \times S \times (4 H / P_{\text{TP}})}$（即第二层降维线性层 $B_i$ 的输入，供反向算 $\nabla_{B_i}\mathcal{L} = Y_i^T \nabla_Z\mathcal{L}$ 使用）：占 $\frac{8}{P_{\text{TP}}} B S H$ 字节。同理，第二层降维线性层的输出 $Z_{\text{mlp}}$ 进入残差 `Dropout` 和加法，反向无需保存 $Z_{\text{mlp}}$ 的数值（其输入 $Y_i$ 已被保存）。
   $$
   M_{\text{MLP}}^{\text{TP}} = \frac{16}{P_{\text{TP}}}\,B S H\ \text{Bytes}
   $$
3. **非矩阵乘法区（图 4a 与图 4b 暖琥珀色部分）需保存的前向激活 $M_{\text{non-TP}}$**：
   单个 Transformer 层在结构上先后串接了**自注意力子块**与 **MLP 子块**，每个子块各自带 1 个层归一化与 1 个残差 `Dropout`：
   - 两个层归一化层的各自输入张量（`Attn Norm` 的输入 $X_{\text{in}}$ 与 `FFN Norm` 的输入 $X_{\text{mid}}$，供两处归一化反向求导）：在纯 TP 下形状均为 $[B, S, H]$，共占 $2 \times 2 B S H = 4 B S H$ 字节。
   - 两个层归一化层的各自输出张量：一处是 `Attn Norm` 的输出 $N_{\text{attn}}$（它同时作为 $W_Q, W_K, W_V$ 三个矩阵的输入，因此只需存 $1$ 份 $2 B S H$），另一处是 `FFN Norm` 的输出 $N_{\text{mlp}}$（它作为 MLP 第一层升维矩阵的输入，占 $2 B S H$）。在纯 TP 下两者均位于算子 $f$ 入口处，形状保持 $[B, S, H]$，合计占 $2 B S H + 2 B S H = 4 B S H$ 字节。
   - 两个残差连接处的 `Dropout` 布尔掩码（分别位于注意力残差与 MLP 残差处）：在纯 TP 下形状均为 $[B, S, H]$，共占 $2 \times 1 B S H = 2 B S H$ 字节。
   在纯 TP 下，以上三项完全未被切分（总和为 $4 + 4 + 2 = 10 B S H$）。而在开启 SP 后（按序列并行度 $P_{\text{SP}}$ 切分，且伴生 SP 令 $P_{\text{SP}} = P_{\text{TP}}$，前向通过 `AllGather` 恢复完整 $N$ 并在计算后释放、反向需要时再重新 `AllGather`），这三项全部按序列维切分为 $[B, S / P_{\text{TP}}, H]$：
   $$
   \begin{aligned}
   M_{\text{non-TP}}^{\text{Pure TP}} &= 10\,B S H\ \text{Bytes} &&\text{（纯 TP 未切分非矩阵乘法区）} \\
   M_{\text{non-TP}}^{\text{TP+SP}} &= \frac{10}{P_{\text{SP}}}\,B S H\ \text{Bytes} &&\text{（开启 SP 按序列并行度 P\_SP 切分）} \\
   &= \frac{10}{P_{\text{TP}}}\,B S H\ \text{Bytes} &&\text{（令 P\_SP = P\_TP 复用 TP 组）}
   \end{aligned}
   $$
4. **单层总激活显存闭式对比公式**：
   将上述三部分相加（其中 $8 + 16 = 24$，$24 + 10 = 34$），即得纯 TP 与 TP + SP 的单层总激活显存公式：

$$
M_{\text{act}}^{\text{TP}} = B S H \left(10 + \frac{24}{P_{\text{TP}}} + 5\,\frac{N_h S}{H \cdot P_{\text{TP}}}\right), \qquad M_{\text{act}}^{\text{TP+SP}} = \frac{B S H}{P_{\text{TP}}} \left(34 + 5\,\frac{N_h S}{H}\right) \tag{2}
$$

若进一步启用**选择性激活重计算（Selective Activation Recomputation）** 或 **FlashAttention**（前向不保存体积为 $\frac{5 N_h S}{H \cdot P_{\text{TP}}} B S H$ 的注意力分数矩阵，而在反向传播核函数内在线重算），公式 (2) 中的二次项消去，两者的激活显存直接简化为：

$$
M_{\text{act}}^{\text{TP+Flash}} = B S H \left(10 + \frac{24}{P_{\text{TP}}}\right), \qquad M_{\text{act}}^{\text{TP+SP+Flash}} = \frac{34}{P_{\text{TP}}}\,B S H
$$

**2. 具体参数代入核算（$B=2, S=4096, H=4096, N_h=32, P_{\text{TP}}=4$）**

将基准参数代入上述符号公式，先算出基础乘数单元 $B S H$：

$$
\begin{aligned}
B S H &= 2 \times 4096 \times 4096 &&\text{（代入 B=2, S=4096, H=4096）} \\
&= 33554432 = 32\text{ Mi}\text{ 元素} &&\text{（按 1 Mi = 1048576 换算）}
\end{aligned}
$$

由此一步算出纯 TP 与 TP + SP（均开启 FlashAttention）的单层激活显存：

$$
\begin{aligned}
M_{\text{act}}^{\text{TP+Flash}} &= \left(10 + \frac{24}{4}\right) \times 32\text{ MiB} = 16 \times 32\text{ MiB} = 512.0\text{ MiB} &&\text{（纯 TP 单层激活显存）} \\
M_{\text{act}}^{\text{TP+SP+Flash}} &= \frac{34}{4} \times 32\text{ MiB} = 8.5 \times 32\text{ MiB} = 272.0\text{ MiB} &&\text{（TP+SP 单层激活显存）}
\end{aligned}
$$

| 并行与激活策略 | 单层激活显存符号公式（Bytes） | 基准算例单层激活（$P_{\text{TP}}=4$） | 32 层总激活显存（每卡） | 相对纯 TP 显存降幅 |
| :--- | :--- | ---: | ---: | ---: |
| 单卡无切分基线（$P_{\text{TP}}=1$，无 FlashAttention） | $B S H (34 + 5 N_h S / H)$ | $6512.0\text{ MiB}$ | $203.50\text{ GiB}$ | — |
| 纯张量并行（Pure TP，无 FlashAttention） | $B S H (10 + 24/P_{\text{TP}} + 5 N_h S / (H P_{\text{TP}}))$ | $1792.0\text{ MiB}$ | $56.00\text{ GiB}$ | 基准（$1.00\times$） |
| **TP + 序列并行（TP + SP，无 FlashAttention）** | $B S H (34 + 5 N_h S / H) / P_{\text{TP}}$ | $1628.0\text{ MiB}$ | $50.88\text{ GiB}$ | 节省 $5.12\text{ GiB}$ |
| 纯张量并行 + 选择性重计算 / FlashAttention | $B S H (10 + 24/P_{\text{TP}})$ | $512.0\text{ MiB}$ | $16.00\text{ GiB}$ | 基准（$1.00\times$） |
| **TP + SP + 选择性重计算 / FlashAttention** | $34 B S H / P_{\text{TP}}$ | **$272.0\text{ MiB}$** | **$8.50\text{ GiB}$** | **直降 $46.9\%$（省 $7.50\text{ GiB}$）** |

<mark>在开启 FlashAttention 的现代训练标配下，当 $P_{\text{TP}} = 4$ 时，序列并行将单卡激活显存削减 $46.9\%$；当 $P_{\text{TP}} = 8$ 时，单层系数从 $10 + 24/8 = 13$ 降至 $34/8 = 4.25$，激活显存降幅达 $67.3\%$</mark>。

## 通信成本与硬件拓扑约束

无论是纯 TP 每层前向的 $2$ 次 `AllReduce`，还是 TP + SP 每层前向的 $2$ 次 `AllGather` 加 $2$ 次 `ReduceScatter`，集合通信都直接串联在每一层的前向与反向计算主干上。为什么数据并行（DDP/FSDP）和流水线并行（PP）可以跨机柜通过普通 RDMA 网络稳定扩展，而张量并行却必须限制在单机节点内部的 NVLink 域中？

### 层内集合通信量核算

**单层 Transformer 在张量并行下的前向每卡总线通信字节数为 $4 b_{\text{dtype}} B S H \frac{P_{\text{TP}} - 1}{P_{\text{TP}}}$，反向通信量与前向严格相等，且全部位于层内数据依赖的关键路径上。**

**1. 符号定义与 Ring 集合通信字节数分步推导**

定义通信核算所需的符号：
- **单张激活张量字节体积**：$\Phi = B \cdot S \cdot H \cdot b_{\text{dtype}}$（单位：Bytes，`bf16` 下 $b_{\text{dtype}} = 2$，即 $\Phi = 2 B S H$）。
- **单卡单次原语总线通信量**：在含 $P_{\text{TP}}$ 张 GPU 的环形（Ring）拓扑中，张量 $\Phi$ 被均分为 $P_{\text{TP}}$ 个分块（每块体积 $\Phi / P_{\text{TP}}$）。单次 `AllGather`、`ReduceScatter` 与 `AllReduce` 的每卡发送（及接收）字节数分别记为 $V_{\text{AG}}$、$V_{\text{RS}}$ 与 $V_{\text{AR}}$。
- **单层总通信量**：单层前向传播每卡总通信字节数记为 $V_{\text{fwd}}$，单层反向传播记为 $V_{\text{bwd}}$，单步训练（前向 + 反向）单层总通信字节数记为 $V_{\text{step}}$。

按 Ring 算法的分步转发次数，严格推导如下：

$$
\begin{aligned}
V_{\text{RS}} &= (P_{\text{TP}} - 1) \cdot \frac{\Phi}{P_{\text{TP}}} = \frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\Phi &&\text{（步骤 1：ReduceScatter 经 P\_TP-1 步环形累加）} \\
V_{\text{AG}} &= (P_{\text{TP}} - 1) \cdot \frac{\Phi}{P_{\text{TP}}} = \frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\Phi &&\text{（步骤 2：AllGather 经 P\_TP-1 步环形广播）} \\
V_{\text{AR}} &= V_{\text{RS}} + V_{\text{AG}} = 2\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\Phi &&\text{（步骤 3：单次 AllReduce 等于 RS 加 AG）}
\end{aligned}
$$

由于单个 Transformer 层包含 **1 个自注意力块 + 1 个 MLP 块**，每个子块前向触发 1 次 `AllReduce`（或 1 次 `AllGather` + 1 次 `ReduceScatter`），反向同样触发 1 次对称通信，因此单层前向与单步训练的通信字节数为：

$$
\begin{aligned}
V_{\text{fwd}} &= 2\,V_{\text{AR}} = 4\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\Phi &&\text{（步骤 4：单层前向含 2 个子块通信）} \\
V_{\text{bwd}} &= 2\,V_{\text{AR}} = 4\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\Phi &&\text{（步骤 5：单层反向含 2 个子块通信）} \\
V_{\text{step}} &= V_{\text{fwd}} + V_{\text{bwd}} = 8\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\Phi &&\text{（步骤 6：单层单步训练前反向通信总和）}
\end{aligned}
$$

代入 `bf16` 精度（$\Phi = 2 B S H\ \text{Bytes}$），得到单层通信量的标准闭式公式：

$$
V_{\text{fwd}} = 8\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,B S H\ \text{Bytes}, \qquad V_{\text{step}} = 16\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,B S H\ \text{Bytes} \tag{3}
$$

**2. 具体参数代入核算（$B=2, S=4096, H=4096, P_{\text{TP}}=4, b_{\text{dtype}}=2$）**

将基准参数按步骤代入公式 (3)：

$$
\begin{aligned}
\Phi &= 2 \times 4096 \times 4096 \times 2\text{ Bytes} = 64\text{ MiB} &&\text{（单张 [B,S,H] 激活张量体积）} \\
V_{\text{fwd}} &= 4 \times \frac{4 - 1}{4} \times 64\text{ MiB} = 192\text{ MiB} &&\text{（单层前向每卡总线通信量）} \\
V_{\text{step}} &= 2 \times 192\text{ MiB} = 384\text{ MiB} &&\text{（单层单步训练每卡总线通信量）} \\
V_{\text{model, 32L}} &= 32 \times 384\text{ MiB} = 12288\text{ MiB} = 12.0\text{ GiB} &&\text{（32 层模型单步训练每卡总通信量）}
\end{aligned}
$$

仅仅执行一个 $B=2, S=4096$ 的微批次迭代，每张 GPU 就要在层内关键路径上收发 <mark>$12.0\text{ GiB}$ 的激活与梯度数据</mark>。

### 计算通信比与带宽门槛

决定硬件算力利用率（MFU）的不是绝对通信量，而是单层矩阵乘法计算耗时 $T_{\text{comp}}$ 与集合通信耗时 $T_{\text{comm}}$ 的比值。

#### 临界计算通信比与带宽公式分步推导

以计算量占比最大的 SwiGLU MLP 块（含 $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ 三个形状为 $H \times D_{\text{ff}}$ 的矩阵乘法）为例，定义性能建模符号：
- **单卡有效矩阵算力**：$\mathcal{C}_{\text{GPU}}$（单位：$\text{FLOPs/s}$）
- **单卡有效通信总线带宽**：$\mathcal{B}_{\text{link}}$（单位：$\text{Bytes/s}$）
- **MLP 块单卡前向浮点运算量**：$F_{\text{MLP}}$（单位：$\text{FLOPs}$）
- **MLP 块单卡前向通信字节数**：$V_{\text{MLP}}$（单位：$\text{Bytes}$，`bf16` 下 $b_{\text{dtype}} = 2$）
- **算法计算通信比**：$\gamma_{\text{TP}} = F_{\text{MLP}} / V_{\text{MLP}}$（单位：$\text{FLOPs/Byte}$）

按顺序分步推导通信耗时与计算耗时的比值 $T_{\text{comm}} / T_{\text{comp}}$：

$$
\begin{aligned}
F_{\text{MLP}} &= \frac{3 \times 2 B S H D_{\text{ff}}}{P_{\text{TP}}} = \frac{6 B S H D_{\text{ff}}}{P_{\text{TP}}} &&\text{（步骤 1：3 个 GEMM 总 FLOPs 由 P\_TP 张卡均摊）} \\
V_{\text{MLP}} &= 2\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,(2 B S H) = \frac{4(P_{\text{TP}} - 1) B S H}{P_{\text{TP}}} &&\text{（步骤 2：MLP 块前向 1 次 AllReduce 通信字节）} \\
\gamma_{\text{TP}} &= \frac{F_{\text{MLP}}}{V_{\text{MLP}}} = \frac{3\,D_{\text{ff}}}{2\,(P_{\text{TP}} - 1)} &&\text{（步骤 3：约去 B, S, H 与分母 P\_TP 得计算通信比）} \\
T_{\text{comp}} &= \frac{F_{\text{MLP}}}{\mathcal{C}_{\text{GPU}}}, \qquad T_{\text{comm}} = \frac{V_{\text{MLP}}}{\mathcal{B}_{\text{link}}} &&\text{（步骤 4：分别写出计算耗时与传输耗时）} \\
\frac{T_{\text{comm}}}{T_{\text{comp}}} &= \frac{\mathcal{C}_{\text{GPU}}}{\mathcal{B}_{\text{link}} \cdot \gamma_{\text{TP}}} = \frac{2\,(P_{\text{TP}} - 1)\,\mathcal{C}_{\text{GPU}}}{3\,D_{\text{ff}}\,\mathcal{B}_{\text{link}}} &&\text{（步骤 5：导出通信与计算耗时比）}
\end{aligned}
$$

将算法计算通信比单独记为核心指标公式：

$$
\gamma_{\text{TP}} = \frac{3\,D_{\text{ff}}}{2\,(P_{\text{TP}} - 1)} \quad \text{（单位：FLOPs / Byte）} \tag{4}
$$

若给定可容忍的最大未重叠通信耗时占比上限 $\eta = T_{\text{comm}} / T_{\text{comp}}$（例如要求通信开销不超过计算时间的 $\eta = 20\%$），由步骤 5 可直接反解出硬件所需的**最低有效通信带宽门槛 $\mathcal{B}_{\text{min}}$**：

$$
\begin{aligned}
\mathcal{B}_{\text{min}} &= \frac{\mathcal{C}_{\text{GPU}}}{\eta \cdot \gamma_{\text{TP}}} &&\text{（由 T\_comm / T\_comp <= eta 反解）} \\
&= \frac{2\,(P_{\text{TP}} - 1)\,\mathcal{C}_{\text{GPU}}}{3\,\eta\,D_{\text{ff}}} &&\text{（代入 gamma\_TP 展开式）}
\end{aligned}
$$

#### 具体数值算例与机内 NVLink / 跨机网络对比

取基准模型 $D_{\text{ff}} = 16384$，设单卡 `bf16` 矩阵乘法实际有效算力 $\mathcal{C}_{\text{GPU}} = 600\text{ TFLOPS} = 6 \times 10^{14}\text{ FLOPs/s}$，容忍上限 $\eta = 0.20$，分别计算 $P_{\text{TP}} = 4$ 与 $P_{\text{TP}} = 8$ 时的计算通信比和最低带宽要求：

1. **当 $P_{\text{TP}} = 4$ 时**：
   $$
   \begin{aligned}
   \gamma_{\text{TP}}(4) &= \frac{3 \times 16384}{2 \times (4 - 1)} = 8192\ \text{FLOPs/Byte} &&\text{（4 卡 TP 的算法计算通信比）} \\
   \mathcal{B}_{\text{min}}(4) &= \frac{600 \times 10^{12}}{0.20 \times 8192} &&\text{（代入 C\_GPU=600 TFLOPS, eta=0.20）} \\
   &\approx 366.2\ \text{GB/s} &&\text{（4 卡控制在 20\% 通信占比所需带宽）}
   \end{aligned}
   $$
2. **当 $P_{\text{TP}} = 8$ 时**：
   $$
   \begin{aligned}
   \gamma_{\text{TP}}(8) &= \frac{3 \times 16384}{2 \times (8 - 1)} &&\text{（代入 D\_ff=16384, P\_TP=8）} \\
   &\approx 3510.9\ \text{FLOPs/Byte} &&\text{（8 卡 TP 计算通信比下降超一半）} \\
   \mathcal{B}_{\text{min}}(8) &= \frac{600 \times 10^{12}}{0.20 \times 3510.9} &&\text{（反解 8 卡所需最低有效带宽）} \\
   &\approx 854.5\ \text{GB/s} &&\text{（8 卡控制在 20\% 通信占比所需带宽）}
   \end{aligned}
   $$

将整层 Transformer（包含 Attention 与 MLP 的全部计算量和 $V_{\text{fwd}}$）代入不同硬件互连介质的实际有效带宽 $\mathcal{B}_{\text{link}}$，得到如下对比表：

| 互连拓扑层级 | 典型单卡有效通信带宽 $\mathcal{B}_{\text{link}}$ | $P_{\text{TP}}=4$ 单层前向通信耗时（$V_{\text{fwd}}=192\text{ MiB}$） | $P_{\text{TP}}=4$ 通信与计算耗时比 $T_{\text{comm}}/T_{\text{comp}}$ | $P_{\text{TP}}=8$ 通信与计算耗时比 $T_{\text{comm}}/T_{\text{comp}}$ | 工程可用性判断 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 机内新一代 NVLink / NVSwitch 全互连 | $350\text{ GB/s}$ | $0.58\text{ ms}$ | $16.4\%$ | $38.2\%$ | **主力推荐区间**（$P_{\text{TP}} \le 8$） |
| 机内上一代 NVLink 全互连 | $200\text{ GB/s}$ | $1.01\text{ ms}$ | $28.6\%$ | $66.8\%$ | $P_{\text{TP}}=4$ 高效，$P_{\text{TP}}=8$ 需开启分块通信重叠 |
| 机内 PCIe 5.0 x16（无 NVLink 桥接） | $45\text{ GB/s}$ | $4.48\text{ ms}$ | $127.0\%$ | $296.4\%$ | 通信耗时反超计算，仅限小批量推理应急 |
| 跨机 InfiniBand / RoCE RDMA（单口 400Gb/s） | $40\text{ GB/s}$ | $5.03\text{ ms}$ | $142.9\%$ | $333.4\%$ | **严禁跨机裸跑 TP**，通信阻塞超计算 $1.4\text{–}3.3$ 倍 |
| 跨机普通以太网 / 100GbE RoCE | $10\text{ GB/s}$ | $20.13\text{ ms}$ | $571.5\%$ | $1333.5\%$ | 完全不可用，GPU 逾八成时间处于空转等待 |

由此确立多维混合并行的拓扑铁律：<mark>张量并行与序列并行永远绑定在单机节点内部的 NVLink 高速互连域（$P_{\text{TP}} \le 8$），跨机节点之间则交给通信频次更低或可流水掩盖的流水线并行（PP）与数据并行（FSDP/DDP）</mark>。

## 训练与推理的张量并行差异

前文剖析了训练场景下包含前向激活保存、序列并行切分与反向梯度同步的闭环。而在生产级大模型推理引擎（如 [vLLM](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)、SGLang、TensorRT-LLM）中，张量并行同样是默认的多卡扩展手段。当去掉了反向传播与权重更新之后，推理阶段的张量并行在计算方程、显存账本和延迟瓶颈上与训练阶段有何本质差异？

### 执行路径与状态留存差异

**训练张量并行的核心矛盾是「削减前向驻留激活显存」与「吞吐数十 MiB 级大张量通信带宽」，而推理张量并行的核心矛盾是「按头分摊持久化 KV Cache 容量、聚合多卡显存带宽以降低单步解码延迟」与「克服微秒级小包同步延迟」。**

![训练阶段与推理阶段张量并行的计算与显存流转对比图](/images/distributed-parallel/tensor-parallel/train-vs-infer-tp.svg)

*图 5：训练单层前反向闭环与激活驻留（a）对比推理单层只读权重与分片 KV Cache 前向计算流（b）。*

**训练与推理单卡显存账本的符号定义与公式对比**

定义显存核算符号：
- **模型总参数量**：记为 $\Psi$（例如 7B/8B 模型 $\Psi \approx 8 \times 10^9$），模型总层数记为 $L_{\text{layers}}$。
- **推理上下文状态**：推理并发请求批大小记为 $B_{\text{req}}$，当前已缓存的上下文序列总长度记为 $S_{\text{ctx}}$，当前步新输入的词元长度记为 $S_{\text{step}}$（预填充阶段 $S_{\text{step}} = S_{\text{prompt}}$，解码阶段 $S_{\text{step}} = 1$）。

对照图 5a 与图 5b，写出单张 GPU 在训练（采用 `bf16` 参数与梯度 + `fp32` 主权重、一阶动量与二阶方差的混合精度 Adam 优化器，每参数静态占 $2+2+4+4+4 = 16\text{ Bytes}$）与推理（仅加载 `bf16` 只读权重，每参数占 $2\text{ Bytes}$）下的显存构成方程：

1. **训练阶段单卡显存方程 $M_{\text{train}}$（需同时驻留全部 $L_{\text{layers}}$ 层的前向激活以供反向求导）**：
   $$
   \begin{aligned}
   M_{\text{static}}^{\text{train}} &= \frac{16\,\Psi}{P_{\text{TP}}}\ \text{Bytes} &&\text{（参数、梯度与 Adam 状态按 1/P\_TP 切分）} \\
   M_{\text{act, total}}^{\text{train}} &= L_{\text{layers}} \cdot \frac{34\,B S H}{P_{\text{TP}}}\ \text{Bytes} &&\text{（开启 SP+Flash 后全模型前向驻留激活）} \\
   M_{\text{train}} &= \frac{16\,\Psi + 34\,L_{\text{layers}} B S H}{P_{\text{TP}}}\ \text{Bytes} &&\text{（训练单卡总显存需求）}
   \end{aligned}
   $$
2. **推理阶段单卡显存方程 $M_{\text{infer}}$（无梯度与优化器状态，第 $l$ 层中间激活算完立即覆写给第 $l+1$ 层，仅需 1 层工作区缓冲 $M_{\text{work}}$，但需持久驻留全部层的历史 KV Cache）**：
   $$
   \begin{aligned}
   M_{\text{static}}^{\text{infer}} &= \frac{2\,\Psi}{P_{\text{TP}}}\ \text{Bytes} &&\text{（只读 bf16 权重按 1/P\_TP 切分）} \\
   M_{\text{KV}}^{\text{infer}} &= L_{\text{layers}} \cdot 2 \cdot b_{\text{dtype}} \cdot B_{\text{req}} \cdot \frac{N_{\text{kv}}}{P_{\text{TP}}} \cdot S_{\text{ctx}} \cdot d_k\ \text{Bytes} &&\text{（每卡仅存储 N\_kv/P\_TP 个头的 K 与 V 缓存）} \\
   M_{\text{work}}^{\text{infer}} &= c_{\text{buf}} \cdot b_{\text{dtype}} \cdot B_{\text{req}} \cdot S_{\text{step}} \cdot H\ \text{Bytes} &&\text{（单层原地复用的临时前向激活缓冲区）} \\
   M_{\text{infer}} &= \frac{2\,\Psi}{P_{\text{TP}}} + \frac{4\,L_{\text{layers}} B_{\text{req}} N_{\text{kv}} S_{\text{ctx}} d_k}{P_{\text{TP}}} + M_{\text{work}}^{\text{infer}}\ \text{Bytes} &&\text{（推理单卡总显存需求，以 bf16 计）}
   \end{aligned}
   $$

### 推理阶段的两类并行工况

自回归推理包含计算特征截然相反的两个阶段：**预填充阶段（Prefill，$S_{\text{step}} = S_{\text{prompt}} \gg 1$）** 与 **逐词元解码阶段（Decode，$S_{\text{step}} = 1$）**。下面用分步延迟方程严格量化张量并行在这两个阶段的不同收益与瓶颈。

#### 预填充与解码阶段的单步延迟公式分步推导

定义推理延迟建模符号：
- **单卡 HBM 显存读取带宽**：记为 $\mathcal{B}_{\text{HBM}}$（单位：$\text{Bytes/s}$，如主流计算卡约为 $2000\text{–}3350\text{ GB/s}$）。
- **集合通信固定同步延迟与带宽（$\alpha\text{-}\beta$ 模型）**：每次调用 `AllReduce` 的内核启动、握手与屏障同步固定延迟记为 $\alpha_{\text{sync}}$（单位：$\text{s}$，通常为 $3\text{–}10\ \mu\text{s}$），链路传输带宽记为 $\mathcal{B}_{\text{link}}$。单次传输字节数为 $\Phi_{\text{step}}$ 的 `AllReduce` 耗时为：
  $$
  T_{\text{AR}}(\Phi_{\text{step}}) = \alpha_{\text{sync}} + 2\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\frac{\Phi_{\text{step}}}{\mathcal{B}_{\text{link}}}
  $$

1. **预填充阶段（Prefill，$S_{\text{step}} = S_{\text{prompt}}$，计算受限 Compute-Bound）**：
   在预填充阶段，$B_{\text{req}} \cdot S_{\text{prompt}}$ 很大，矩阵乘法耗时由浮点算力 $\mathcal{C}_{\text{GPU}}$ 主导，全模型首词延迟（Time To First Token, $\text{TTFT}$）随 $P_{\text{TP}}$ 的缩放方程为：
   $$
   \begin{aligned}
   T_{\text{comp}}^{\text{prefill}}(P_{\text{TP}}) &= \frac{2\,\Psi \cdot B_{\text{req}} S_{\text{prompt}}}{P_{\text{TP}} \cdot \mathcal{C}_{\text{GPU}}} &&\text{（步骤 1：全模型 GEMM 计算耗时按 1/P\_TP 缩短）} \\
   T_{\text{comm}}^{\text{prefill}}(P_{\text{TP}}) &= 2\,L_{\text{layers}} \left(\alpha_{\text{sync}} + 2\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\frac{2 B_{\text{req}} S_{\text{prompt}} H}{\mathcal{B}_{\text{link}}}\right) &&\text{（步骤 2：全模型 2·L\_layers 次 AllReduce 耗时）} \\
   \text{TTFT}(P_{\text{TP}}) &= T_{\text{comp}}^{\text{prefill}}(P_{\text{TP}}) + T_{\text{comm}}^{\text{prefill}}(P_{\text{TP}}) &&\text{（步骤 3：预填充首词总延迟）}
   \end{aligned}
   $$
   由于预填充阶段激活无需跨层保留（仅占单层临时缓冲 $M_{\text{work}}^{\text{infer}}$），常规短序列推理默认不开启序列并行（SP），以保留单次融合 `AllReduce + RMSNorm` 内核；仅当 $B_{\text{req}} \cdot S_{\text{prompt}}$ 达到数万至数十万词元导致 $M_{\text{work}}^{\text{infer}}$ 挤压 KV Cache 空间时，才按需开启 SP 削减单层临时激活峰值。

2. **解码阶段（Decode，$S_{\text{step}} = 1$，显存带宽受限 Memory-Bandwidth-Bound + 同步延迟受限 Latency-Bound）**：
   在解码阶段，每个请求每步仅输入 $S_{\text{step}} = 1$ 个词元。在小批量并发下，计算单元的耗时完全被「从 HBM 读取模型权重 $2\Psi / P_{\text{TP}}$ 与历史 KV Cache $M_{\text{KV}}^{\text{infer}}$」的访存时间支配。全模型单步输出延迟（Time Per Output Token, $\text{TPOT}$）的分步方程为：
   $$
   \begin{aligned}
   T_{\text{mem}}^{\text{decode}}(P_{\text{TP}}) &= \frac{2\,\Psi + 4\,L_{\text{layers}} B_{\text{req}} N_{\text{kv}} S_{\text{ctx}} d_k}{P_{\text{TP}} \cdot \mathcal{B}_{\text{HBM}}} &&\text{（步骤 1：P\_TP 张卡并行读取 HBM，访存耗时降为 1/P\_TP）} \\
   \Phi_{\text{decode}} &= 2 \cdot B_{\text{req}} \cdot 1 \cdot H\ \text{Bytes} &&\text{（步骤 2：Decode 单次 AllReduce 传输载荷极小）} \\
   T_{\text{comm}}^{\text{decode}}(P_{\text{TP}}) &= 2\,L_{\text{layers}} \left(\alpha_{\text{sync}} + 2\,\frac{P_{\text{TP}} - 1}{P_{\text{TP}}}\,\frac{\Phi_{\text{decode}}}{\mathcal{B}_{\text{link}}}\right) &&\text{（步骤 3：全模型 2·L\_layers 次小包 AllReduce 耗时）} \\
   \text{TPOT}(P_{\text{TP}}) &= T_{\text{mem}}^{\text{decode}}(P_{\text{TP}}) + T_{\text{comm}}^{\text{decode}}(P_{\text{TP}}) &&\text{（步骤 4：解码单步生成总延迟）}
   \end{aligned}
   $$

#### 低维具体数值算例：核算 Decode 阶段的 HBM 带宽聚合收益与同步延迟天花板

将一组真实的 8B 级模型参数代入上述 Decode 方程，定量观察为什么推理 TP 能加速解码，以及为什么 $P_{\text{TP}}$ 过大时会撞上延迟墙：
- **模型与硬件参数**：参数量 $\Psi = 8 \times 10^9$（`bf16` 权重总体积 $2\Psi = 16\text{ GB}$），层数 $L_{\text{layers}} = 32$，隐藏维 $H = 4096$，并发批大小 $B_{\text{req}} = 4$，为简化突出权重访存先略去 KV Cache 项。设单卡 HBM 有效带宽 $\mathcal{B}_{\text{HBM}} = 2000\text{ GB/s}$，机内互连有效带宽 $\mathcal{B}_{\text{link}} = 300\text{ GB/s}$，单次 `AllReduce` 固定同步延迟 $\alpha_{\text{sync}} = 8\ \mu\text{s} = 0.008\text{ ms}$。

按步骤 1–4 依次算出单卡（$P_{\text{TP}}=1$）、4 卡（$P_{\text{TP}}=4$）与 8 卡（$P_{\text{TP}}=8$）的各项耗时：

1. **单次 Decode `AllReduce` 的有效载荷 $\Phi_{\text{decode}}$ 与纯带宽传输时间**：
   $$
   \begin{aligned}
   \Phi_{\text{decode}} &= 2 \times 4 \times 1 \times 4096 = 32768\text{ Bytes} = 32.0\text{ KiB} &&\text{（单次同步仅传输 32 KiB 极小包）} \\
   T_{\text{bw, single}} &= 2 \times \frac{3}{4} \times \frac{32768\text{ B}}{300 \times 10^9\text{ B/s}} &&\text{（4 卡下纯数据上链传输耗时）} \\
   &\approx 0.16\ \mu\text{s} &&\text{（远小于 8 us 的固定同步延迟 alpha\_sync）}
   \end{aligned}
   $$
2. **全模型 32 层（共 $2 L_{\text{layers}} = 64$ 次 `AllReduce`）的通信总耗时 $T_{\text{comm}}^{\text{decode}}$**：
   $$
   \begin{aligned}
   T_{\text{comm}}^{\text{decode}} &= 64 \times (8\ \mu\text{s} + 0.16\ \mu\text{s}) &&\text{（64 次调用累加固定同步延迟）} \\
   &\approx 522.2\ \mu\text{s} \approx 0.52\text{ ms} &&\text{（98\% 通信时间消耗在固定握手延迟上）}
   \end{aligned}
   $$
3. **对比 $P_{\text{TP}} = 1, 4, 8$ 的 HBM 访存耗时 $T_{\text{mem}}^{\text{decode}}$ 与总解码延迟 $\text{TPOT}$**：
   $$
   \begin{aligned}
   \text{TPOT}(P_{\text{TP}}=1) &= \frac{16\text{ GB}}{1 \times 2000\text{ GB/s}} + 0 = 8.00\text{ ms} &&\text{（单卡无通信，纯 HBM 读权重需 8 ms）} \\
   \text{TPOT}(P_{\text{TP}}=4) &= \frac{16\text{ GB}}{4 \times 2000\text{ GB/s}} + 0.52\text{ ms} = 2.00 + 0.52 = 2.52\text{ ms} &&\text{（4 卡聚合 8000 GB/s 带宽，提速 3.17 倍）} \\
   \text{TPOT}(P_{\text{TP}}=8) &= \frac{16\text{ GB}}{8 \times 2000\text{ GB/s}} + 0.52\text{ ms} = 1.00 + 0.52 = 1.52\text{ ms} &&\text{（8 卡下固定通信延迟已占总耗时 34.2\%）}
   \end{aligned}
   $$

上述算式清楚表明：<mark>在推理 Decode 阶段，张量并行通过聚合 $P_{\text{TP}} \times \mathcal{B}_{\text{HBM}}$ 的显存带宽将权重读取耗时降至 $1 / P_{\text{TP}}$，但每步 $2 L_{\text{layers}} \alpha_{\text{sync}}$ 的微秒级固定同步延迟构成了不可压缩的硬下界</mark>。为此，vLLM 与 TensorRT-LLM 在推理 Decode 阶段专门引入了绕过标准 NCCL 环协议的 **Custom P2P AllReduce**（将 $\alpha_{\text{sync}}$ 压至 $1.5\text{–}3\ \mu\text{s}$）与 **CUDA Graphs 全图捕获**。

### 训练与推理张量并行全景对照

**训练与推理虽共享同一套「列并行 + 行并行」的权重切分代数，但训练围绕大张量带宽与全层激活显存配置 `TP + SP`，推理则围绕 HBM 访存带宽聚合与微秒级同步延迟配置 `TP + Custom AllReduce + KV Cache 分片`。**

| 对比维度 | 分布式训练中的张量并行（Training TP） | 在线推理服务中的张量并行（Inference TP） |
| :--- | :--- | :--- |
| **单卡显存主导项** | $\frac{16\Psi}{P_{\text{TP}}}$（参数+梯度+优化器）+ $L_{\text{layers}} \frac{34 B S H}{P_{\text{TP}}}$（全层前向驻留激活） | $\frac{2\Psi}{P_{\text{TP}}}$（只读权重）+ $L_{\text{layers}} \frac{4 B_{\text{req}} N_{\text{kv}} S_{\text{ctx}} d_k}{P_{\text{TP}}}$（分片 KV Cache） |
| **序列并行（SP）策略** | **必选默认开启**（将 `AllReduce` 拆为 `AllGather` + `ReduceScatter` 消除 $10 B S H$ 激活项） | **常规默认关闭**（保留单次融合 `AllReduce` 减少启动延迟，仅在超长 Prefill 削峰时按需开启） |
| **单层单步集合通信** | 前向 $2$ 次 + 反向 $2$ 次（共 $4$ 次 `AllGather` 与 $4$ 次 `ReduceScatter`） | 仅前向 $2$ 次 `AllReduce`（无反向传播通信） |
| **单次通信载荷 $\Phi$** | 大数据包（$2 B S H$ 常达 $32\text{–}256\text{ MiB}$） | Prefill 为大包，**Decode 为极小包（$2 B_{\text{req}} \cdot 1 \cdot H$，常为数十 $\text{KiB}$）** |
| **通信性能主导项** | **链路带宽项** $2\frac{P_{\text{TP}}-1}{P_{\text{TP}}}\frac{\Phi}{\mathcal{B}_{\text{link}}}$（Bandwidth-Bound） | Decode 阶段为**固定同步延迟项** $2 L_{\text{layers}} \alpha_{\text{sync}}$（Latency-Bound） |
| **核心工程优化手段** | 分块 GEMM 与 `AllGather`/`ReduceScatter` 流水交错重叠 + 选择性激活重计算 | Custom P2P One-shot/Two-shot `AllReduce` + CUDA Graphs 全图重放 |

上述对照表直接给出了性能排障的定量抓手：当训练扩展效率不佳时，应核查序列并行 `SP` 是否启用、计算通信比 $\gamma_{\text{TP}}$ 是否匹配机内链路带宽。当推理 Decode 延迟偏高时，则应核查 GPU 间 P2P 映射与 Custom `AllReduce` 是否生效，避免过高 $P_{\text{TP}}$ 让 $2 L_{\text{layers}} \alpha_{\text{sync}}$ 反超 HBM 带宽收益。


## 小结

从分块矩阵乘法的符号推导到多卡系统的显存、带宽与延迟方程，张量并行与序列并行构成了大模型层内切分的严密代数与工程体系：

1. **内积轴完整性决定了「列切分拼接、行切分求和」以及「先列后行消去中间通信」**：在 $Y = \sigma(X A) B$ 中，第一层按列切分 $A = [A_1, \dots, A_{P_{\text{TP}}}]$ 保留了完整的长度为 $H$ 的内积求和轴，使逐元素激活函数（SwiGLU）或分头注意力（MHA/GQA）能够在各卡的列/头分片上零通信独立完成。第二层按行切分 $B = [B_1^T, \dots, B_{P_{\text{TP}}}^T]^T$ 直接消费第一层的列分片并产出部分和 $Z_i = Y_i B_i$，配合入口算子 $f$（前向恒等 / 反向 `AllReduce`）与出口算子 $g$（前向 `AllReduce` / 反向恒等），将每个子块的前反向通信压缩至各 $1$ 次。
2. **序列并行通过将 `AllReduce` 拆解为 `AllGather + ReduceScatter` 消除了 $10 B S H$ 未分片激活项**：利用 `RMSNorm` 沿隐藏维 $H$ 归约、在序列维 $S$ 上相互独立的代数性质，序列并行（SP）在 TP 区外维持 $[B, S / P_{\text{TP}}, H]$ 序列分片，在 TP 区入口执行 `AllGather`、出口执行 `ReduceScatter`，以零额外通信字节将单层激活显存从 $B S H(10 + 24/P_{\text{TP}})$ 压降至 $\frac{34}{P_{\text{TP}}} B S H$。
3. **计算通信比 $\gamma_{\text{TP}} = \frac{3 D_{\text{ff}}}{2(P_{\text{TP}}-1)}$ 划定了「TP 不出机」的硬件边界**：单层单步训练需在层内关键路径上传输 $16 \frac{P_{\text{TP}}-1}{P_{\text{TP}}} B S H$ 字节数据，且所需最低有效带宽 $\mathcal{B}_{\text{min}} \propto (P_{\text{TP}}-1)\mathcal{C}_{\text{GPU}} / D_{\text{ff}}$ 高达数百 $\text{GB/s}$，决定了 TP 必须部署在单机 NVLink 域内。
4. **训练与推理的瓶颈分化为「大包带宽 + 激活驻留」与「小包延迟 + HBM 带宽聚合」**：训练阶段绑定 `TP + SP` 削减全层驻留激活；推理阶段无反向激活留存，核心利用 TP 将只读权重与 KV Cache 均摊至 $1 / P_{\text{TP}}$ 并聚合 $P_{\text{TP}} \times \mathcal{B}_{\text{HBM}}$ 显存带宽加速 Decode，同时依赖 Custom `AllReduce` 与 CUDA Graphs 压低 $2 L_{\text{layers}} \alpha_{\text{sync}}$ 的微秒级同步延迟下界。

当模型层数继续加深或集群规模跨越单机 NVLink 边界时，继续放大 $P_{\text{TP}}$ 将导致 $\gamma_{\text{TP}}$ 急剧衰减。下一章将从「层内切分」转向「层间切分」，推导流水线并行（Pipeline Parallelism, PP）如何通过微批次调度在跨机网络上扩展模型深度。

## 延伸阅读

1. **Megatron-LM 张量并行奠基论文**：Mohammad Shoeybi et al., [*Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (arXiv:1909.08053)](https://arxiv.org/abs/1909.08053) —— 提出 Transformer 层内 MLP 与 Self-Attention 的列并行—行并行配对及共轭算子 $f$、$g$。
2. **序列并行与选择性激活重计算原论文**：Vijay Korthikanti et al., [*Reducing Activation Recomputation in Large Transformer Models* (arXiv:2205.05198)](https://arxiv.org/abs/2205.05198) —— 完整推导单层 Transformer 的 $34 B S H + 5 B N_h S^2$ 激活显存账本与 `AllGather` / `ReduceScatter` 序列并行机制。
3. **PyTorch 原生张量并行与序列并行官方教程**：[*Large Scale Transformer model training with Tensor Parallel (TP)*](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html) —— 讲解 `DeviceMesh`、`DTensor`、`ColwiseParallel`、`RowwiseParallel`、`SequenceParallel` 与 `loss_parallel` 的实现规范。
4. **NVIDIA Megatron Core 并行策略开发者指南**：[*Megatron Core Developer Guide — Parallelism Strategies*](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) —— 生产级分布式训练框架中 TP、SP、CP 与 EP 的组合边界与配置手册。
5. **Google DeepMind 大模型扩展手册**：[*How to Scale Your Model — Training & Parallelism*](https://jax-ml.github.io/scaling-book/training/) —— 从 Roofline 模型与通信原语开销出发，定量推导张量并行、序列并行与 FSDP 的临界计算通信比。
6. **Hugging Face 超大规模训练实战手册**：[*The Ultra-Scale Playbook: Training LLMs on GPU Clusters*](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md) —— 结合可视化图表与实测显存曲线，对比纯 TP、TP+SP 以及多维混合并行的通信重叠策略。
7. **vLLM 多卡分布式推理官方文档**：[*vLLM Parallelism and Scaling Guide*](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) —— 阐述在线推理服务中张量并行如何切分 KV Cache、聚合 HBM 带宽以及配置 Custom AllReduce。
