---
title: 流水线并行
description: 从层间切分与点对点激活通信出发，顺着微批次时间线拆解 GPipe、1F1B、交错式 1F1B、Zero Bubble 与 DualPipe 的气泡及显存权衡，并掌握首尾异构层负载均衡与跨节点并行选型边界。
---

# 流水线并行

当单个大模型的参数量超出单台服务器内所有 GPU 的显存总和时，分布式训练必须跨越服务器节点边界去借调更多 GPU 的显存与算力。在节点内部，GPU 之间通常通过高带宽的专用互连（如 NVLink）直连；一旦跨越服务器节点，通信只能走带宽低一个数量级的机间网络（如 InfiniBand 或 RoCE）。如果把每一层矩阵内部切开（即**张量并行**，Tensor Parallelism, TP），每层前向与反向都需要多次跨卡集合同步，跨机通信停顿会严重拖垮算力；而**流水线并行**（Pipeline Parallelism, PP）按模型深度将连续的神经网络层分配给不同设备，相邻设备之间只在层块交界处传递一次隐藏状态张量，使跨节点部署成为可能。

学习流水线并行的核心，是理清「**空闲等待时间（气泡）**」「**激活值峰值显存**」与「**跨设备边界通信量**」三者之间的权衡。为了把所有调度算法和公式放在同一把标尺下对账，全文固定采用同一个贯穿示例：**一个 32 层（$L = 32$）的稠密 Transformer 模型**，隐藏层维度 $h = 4096$，词表大小 $V = 128256$，单条训练样本的序列长度 $s = 4096$，训练采用 `BF16` 精度（每个数值占 $2\text{ Bytes}$），整个模型纵向切分放置在 **$p = 4$ 张 GPU** 上。

## 层间切分与流水线并行气泡

把 32 层模型拆开放到 4 张 GPU 上虽然把每张卡的权重显存降到了原来的四分之一，但神经网络的计算必须严格从第 1 层依次算到第 32 层。流水线并行的底层结构是怎样的、相邻设备之间如何交接数据，以及如果不拆分输入批次直接运行，为什么会让集群大部分算力白白空转？

### 流水线并行原理

**流水线并行属于按模型深度切分的模型并行：每张 GPU 仅持有连续的一段网络层，相邻设备之间只在切分边界用点对点通信传递隐藏状态，并靠拆分输入批次让所有卡并发接力。**

在分布式训练中，当单个模型太大、单张 GPU 装不下完整模型时，系统会采用**模型并行**来切分模型本身，而**流水线并行**正是模型并行在「层间深度」维度上的演进形态：

> **模型并行（Model Parallelism, MP）**：与按样本切分的数据并行（Data Parallelism, DP）相对，指将同一个模型本身的参数与计算拆开放到多张 GPU 上执行的所有并行技术总称（包括在单层矩阵乘内部切分的**张量并行**，以及按网络层深度切分的**层间模型并行**）。
>
> **流水线并行（Pipeline Parallelism, PP）**：模型并行的一种实现方式（来源：[Huang et al., GPipe, 2019](https://arxiv.org/abs/1811.06965)）。它按模型深度将连续网络层划分为 $p$ 个**阶段**（Pipeline Stage，记为 $S_0, S_1, \dots, S_{p-1}$）分别放到 $p$ 张 GPU（或节点组）上，相邻阶段仅通过**点对点通信（Point-to-Point Communication, P2P）**（成对调用 `send` / `recv`）传输边界激活 $A_i$ 与激活梯度 $dA_i$，同时把输入批次拆成多份小批次依次注入，让全部 $p$ 个阶段同时工作。

在标准语言模型中，首阶段 $S_0$ 除包含前若干层 Transformer 块外，还持有将词元编号映射为向量的**词嵌入层**（Token Embedding，权重形状 $[V, h]$）；末阶段 $S_{p-1}$ 除包含最后几层外，还持有最终的**归一化层**（Norm）、将隐藏向量投影为词表得分的**输出头**（LM Head）以及计算训练误差的**交叉熵损失算子**（Cross-Entropy Loss）。

在贯穿示例（$L = 32, p = 4, s = 4096, h = 4096$，`BF16` 精度）中，将 32 层均匀切分到 4 张 GPU 后，每张 GPU 只存放 8 层 Transformer 块的参数。若单次送入前向计算的样本数为 $b = 1$，则相邻阶段交界处传递的前向激活 $A_i$ 形状为 $[b, s, h] = [1, 4096, 4096]$，单次点对点通信的字节量 $V_{\text{P2P}}$ 为：

$$V_{\text{P2P}} = b \cdot s \cdot h \cdot \text{sizeof}(\text{BF16}) \tag{1}$$

代入 $b = 1, s = 4096, h = 4096$ 与 `BF16` 单元素宽度 $2\text{ Bytes}$，可得单次前向激活传输量 $V_{\text{P2P}} = 32\text{ MiB}$；算上反向传播回传的同尺寸激活梯度 $dA_i$，单次输入在单个阶段边界上的双向往返总通信量仅为 <mark>$64\text{ MiB}$</mark>。

![流水线并行原理：按模型深度纵向切分阶段与相邻卡点对点通信](/images/distributed-parallel/pipeline-parallel/pp-layer-split-and-p2p.svg)

*图 1：32 层 Transformer 纵向切分至 $p = 4$ 个阶段（`Stage 0 ~ Stage 3`）的静态结构、边界点对点激活传输与三大核心机制。*

对照图 1 上半部分的层间结构与下半部分的三张机制卡片，流水线并行的基本数据流如下：

1. **首尾与中间阶段分工**：`Stage 0 (GPU 0)` 接收形状为 $[b, s]$ 的词元编号，完成词嵌入层与第 1–8 层计算后，输出激活 $A_0$ 并暂存本地前向结果；`Stage 1`（第 9–16 层）与 `Stage 2`（第 17–24 层）各自接力完成 8 层注意力与前馈网络计算；末阶段 `Stage 3 (GPU 3)` 算完第 25–32 层、归一化层、输出头与交叉熵损失后启动反向传播。
2. **仅在阶段边界做点对点收发**：相邻 GPU 之间只通过 `send` / `recv` 收发 $32\text{ MiB}$ 的前向激活 $A_i$（实线箭头）和反向激活梯度 $dA_i$（虚线箭头），层内不做任何跨卡同步。因此每张卡把静态权重显存降为 $\frac{1}{p}$，且对跨节点网络带宽的要求远低于层内切分。
3. **形成并发流水的前提**：按层切分只是搭建了硬件分工；要让 4 张 GPU 真正并发运转而不是彼此干等，还必须把每次训练的输入批次拆成更小的子批次依次送入 `Stage 0`——如果直接把一整批数据顺次走完，就会退化成下面要剖析的「朴素模型并行」空等困局。

### 串行依赖与 Pipeline Bubble 成因

**如果只按层切分模型而不拆分输入批次（即朴素模型并行），前后向严格的数据依赖会让任意时刻只有 1 张 GPU 在算，其余 $p - 1$ 张 GPU 全部处于空闲等待。**

在卡间等待数据交接期间，计算单元空转的无效时间槽称为**流水线并行气泡（Pipeline Bubble）**。设每张 GPU 处理一次输入的前向计算耗时为 $t_f$（图中记为蓝色块 `F`），反向计算耗时为 $t_b$（图中记为琥珀色块 `B`）。由于反向传播除了计算传回上游的激活梯度，还要计算本阶段各层权重的梯度，矩阵乘计算量约为前向的两倍，通常有 $t_b \approx 2 t_f$。

![朴素模型并行案例：整批串行执行导致 75% 算力处于空闲等待气泡](/images/distributed-parallel/pipeline-parallel/pp-naive-serial-bubble.svg)

*图 2：朴素模型并行案例的时间线（纵轴为 4 张 GPU 各自负责的 8 层，横轴为从左向右推进的时间 $0 \sim 12 t_f$）。任意时刻仅有 1 张卡在计算，每张卡均有 $75\%$ 的时间处于空闲等待气泡。*

对照图 2 的时间线与底部三张诊断卡片，气泡在朴素模型并行中由两段双向串行依赖共同锁死：
1. **前向传播期（$0 \sim 4 t_f$，1 张算、3 张等）**：下游阶段 `GPU 1 ~ GPU 3` 必须等上游把边界激活 $A_i$ 算完并传过来才能启动前向，导致前 4 个时间单位内永远只有 1 张卡在工作。
2. **反向传播期（$4 \sim 12 t_f$，回传等待与显存滞留）**：`GPU 3` 在 $4 t_f$ 算完前向后立即启动耗时 $2 t_f$ 的反向，随后顺着橙色箭头逆序将梯度 $dA_i$ 逐级回传给 `GPU 2`、`GPU 1` 和 `GPU 0`。上游卡在等梯度回传期间不但算力完全闲置，而且前向保存的中间激活值也一直无法释放。

定量核算图 2 右下方的算力账本：在 $p = 4$ 的朴素模型并行中，每张 GPU 每轮真正用于计算的有效时间仅为 $T_{\text{comp}} = t_f + t_b = 3 t_f$，而等待其余 $p - 1 = 3$ 个阶段的空闲气泡时间高达 $T_{\text{bubble}} = (p - 1)(t_f + t_b) = 9 t_f$。此时空闲气泡占总步长时间 $T_{\text{step}} = p(t_f + t_b) = 12 t_f$ 的比例达到 <mark>$\frac{p - 1}{p} = 75.0\%$</mark>——4 张 GPU 顺次接力，总吞吐只相当于 1 张 GPU。

### 微批次切分与气泡比例核算

**把一个训练批次拆分为 $m$ 个微批次顺次送入首阶段，可让全部 $p$ 个阶段同时处理不同的微批次，将朴素模型并行升级为真正的流水线并行，并把气泡比摊薄为 $\frac{p - 1}{m}$。**

既然 `GPU 0` 算完前向并把激活交给 `GPU 1` 后就已经空闲下来，它完全不必等到整批反向回来，而是可以立刻处理下一小份输入数据。把朴素模型并行升级为**流水线并行**，依赖两项核心机制：

> **微批次（Micro-batch）与微批次数（$m$）**：在一次参数更新步内，将原本送入模型的本地批次（Mini-batch，样本数为 $B_{\text{local}}$）沿样本维度均匀拆分为 $m$ 个更小的子批次，每个微批次仅包含 $b = B_{\text{local}} / m$ 条样本。例如在贯穿示例中，若本地批次 $B_{\text{local}} = 8$、拆分为 $m = 8$ 个微批次，则每个微批次的样本数恰为前文核算的 $b = 1$。
>
> **梯度累积（Gradient Accumulation）**：各阶段每完成一个微批次的反向传播，不立即修改模型参数，而是把算出的权重梯度累加到本地梯度缓冲区中；直到全部 $m$ 个微批次都走完前反向传播后，所有阶段统一执行一次**优化器更新步（Optimizer Step，`optimizer.step()`）**。这保证了拆分微批次后的梯度求和结果与整批单步训练完全一致，不改变模型的收敛精度。

当微批次数从 $1$ 扩展到 $m$ 时，只要第 1 个微批次走出 `Stage 0` 进入 `Stage 1`，`Stage 0` 就立刻开始算第 2 个微批次，依此类推让全部 $p$ 张卡进入并发接力状态。此时单个阶段的有效计算时间扩大为 $T_{\text{comp}} = m(t_f + t_b)$，而首尾启动填充（Fill）与末尾排空（Drain）产生的固定气泡时间仍为 $T_{\text{bubble}} = (p - 1)(t_f + t_b)$。工程上常用两套互补指标衡量气泡开销：
1. **气泡比（Bubble Ratio，$r_{\text{bubble}}$）**：气泡空闲时间与理想有效计算时间之比（来源：[Narayanan et al., Megatron-LM, 2021](https://arxiv.org/abs/2104.04473)），即 $r_{\text{bubble}} = \frac{p - 1}{m}$；
2. **气泡时间占比（Bubble Fraction，$\eta_{\text{bubble}}$）**：气泡空闲时间占整个训练步总耗时 $T_{\text{step}} = T_{\text{comp}} + T_{\text{bubble}}$ 的百分比：

$$\eta_{\text{bubble}} = \frac{T_{\text{bubble}}}{T_{\text{comp}} + T_{\text{bubble}}} = \frac{p - 1}{m + p - 1} \tag{2}$$

代入贯穿示例（$p = 4, m = 8$），可得气泡比 $r_{\text{bubble}} = \frac{3}{8} = 37.5\%$，气泡时间占比 $\eta_{\text{bubble}} = \frac{3}{8 + 3} = \frac{3}{11} \approx 27.3\%$，相比朴素模型并行的 $75.0\%$ 空闲率大幅下降。若进一步把微批次数提高到 $m = 32$，气泡时间占比可压低至 <mark>$\frac{3}{32 + 3} \approx 8.6\%$</mark>。

::: details 点击展开：微批次气泡比、气泡时间占比与理论最大有效算力利用率推导
设流水线并行共有 $p$ 个均质阶段，每个训练步包含 $m$ 个微批次，单微批次在单阶段的前向耗时为 $t_f$，反向耗时为 $t_b$，且暂忽略跨阶段点对点传输耗时。

1. **核算单阶段有效计算耗时 $T_{\text{comp}}$**：
   每个阶段需要对全部 $m$ 个微批次各执行一次前向与一次反向传播：
   $$
   \begin{aligned}
   T_{\text{comp}} &= m \cdot t_f + m \cdot t_b &&\text{（累加 m 个微批次）} \\
   &= m(t_f + t_b) &&\text{（提取公因式）}
   \end{aligned}
   $$
2. **核算首尾填充与排空产生的气泡耗时 $T_{\text{bubble}}$**：
   以末阶段 $S_{p-1}$ 为参考系：在前向启动期，$S_{p-1}$ 必须等待前 $p - 1$ 个阶段依次完成微批次 $M_1$ 的前向计算，产生前向填充空闲 $(p - 1)t_f$。在反向收尾期，$S_{p-1}$ 完成最后一个微批次 $M_m$ 的反向后，还需等待上游 $p - 1$ 个阶段依次完成 $M_m$ 的反向回传才能对齐更新步，产生反向排空空闲 $(p - 1)t_b$：
   $$
   \begin{aligned}
   T_{\text{bubble}} &= (p - 1)t_f + (p - 1)t_b &&\text{（汇总首尾等待槽）} \\
   &= (p - 1)(t_f + t_b) &&\text{（合并同类项）}
   \end{aligned}
   $$
3. **推导气泡比 $r_{\text{bubble}}$ 与气泡时间占比 $\eta_{\text{bubble}}$**：
   将 $T_{\text{bubble}}$ 与 $T_{\text{comp}}$ 相除得到气泡比：
   $$
   \begin{aligned}
   r_{\text{bubble}} &= \frac{T_{\text{bubble}}}{T_{\text{comp}}} &&\text{（按气泡比定义）} \\
   &= \frac{(p - 1)(t_f + t_b)}{m(t_f + t_b)} &&\text{（代入前两步结果）} \\
   &= \frac{p - 1}{m} &&\text{（约去单微批耗时）}
   \end{aligned}
   $$
   将 $T_{\text{bubble}}$ 除以单步总耗时 $T_{\text{step}} = T_{\text{comp}} + T_{\text{bubble}}$ 得到气泡占总时间的比例：
   $$
   \begin{aligned}
   \eta_{\text{bubble}} &= \frac{T_{\text{bubble}}}{T_{\text{comp}} + T_{\text{bubble}}} &&\text{（按总时间占比定义）} \\
   &= \frac{r_{\text{bubble}}}{1 + r_{\text{bubble}}} &&\text{（上下同除有效时间）} \\
   &= \frac{p - 1}{m + p - 1} &&\text{（化简分式）}
   \end{aligned}
   $$
4. **代入贯穿示例（$p = 4$）核算有效时间利用率 $1 - \eta_{\text{bubble}}$**：
   当 $m = 8$ 时：
   $$
   \begin{aligned}
   1 - \eta_{\text{bubble}} &= \frac{8}{8 + 4 - 1} &&\text{（代入 p=4, m=8）} \\
   &= \frac{8}{11} &&\text{（精确分数）} \\
   &\approx 72.7\% &&\text{（保留一位小数）}
   \end{aligned}
   $$
   当 $m = 32$ 时：
   $$
   \begin{aligned}
   1 - \eta_{\text{bubble}} &= \frac{32}{32 + 4 - 1} &&\text{（代入 p=4, m=32）} \\
   &= \frac{32}{35} &&\text{（精确分数）} \\
   &\approx 91.4\% &&\text{（保留一位小数）}
   \end{aligned}
   $$
:::

## 经典流水线调度机制

既然增大微批次数 $m$ 就能直接摊薄气泡占比，为什么不能直接把 $m$ 设成 $64$ 或 $128$？原因在于每个已执行前向但尚未执行反向的微批次，都必须在显存中保留其全套中间层激活值——如何在不放大气泡的前提下，把每个阶段的峰值激活显存锁死在与 $m$ 无关的常数上界？

### 流水线调度与激活显存原理

**流水线调度器通过编排各阶段上微批次前向（$F$）与反向（$B$）任务的交替次序，直接决定了单个阶段同时驻留的在途微批次激活份数。**

在自动微分（Autograd）机制下，线性层 $Y = X W$ 的反向传播在计算权重梯度 $\nabla_W = X^{\top} \nabla_Y$ 时，必须读取前向阶段保存的输入激活张量 $X$。因此，从某个微批次 $M_k$ 在阶段 $S_i$ 完成前向计算 $F_{i, k}$ 的那一刻起，直到该微批次在同一阶段完成反向计算 $B_{i, k}$ 为止，$M_k$ 在阶段 $S_i$ 所属各层产生的中间激活值都必须驻留在高带宽显存（HBM）中，称为**在途激活（In-flight Activations）**。

> **流水线调度（Pipeline Schedule）**：决定每个阶段在每个时间槽（Time Slot）内优先执行新微批次的前向传播还是旧微批次的反向传播的执行计划。其核心优化目标是在保持气泡时间 $T_{\text{bubble}}$ 最小化的同时，尽早触发已就绪微批次的反向计算以回收激活显存。

![GPipe 与 1F1B 调度时间线对比](/images/distributed-parallel/pipeline-parallel/pp-gpipe-vs-1f1b-timeline.svg)

*图 3：4 张 GPU（纵轴 `GPU 0 ~ GPU 3` 各自持有模型连续 8 层，即阶段 $S_0 \sim S_3$）在横轴时间推进下，处理 $m = 8$ 个微批次时的 GPipe 与 1F1B 调度时间线及单卡峰值驻留激活份数对照。*

阅读图 3 时，注意区分两个维度以免混淆：**纵轴的 `GPU 0 (S0)` $\sim$ `GPU 3 (S3)` 是空间维度上的 4 张不同显卡（分别持有模型第 1–8、9–16、17–24、25–32 层）**；**横轴从左向右则是物理时间推进**（单个微批次前向块 `F_k` 占 $t_f$，反向块 `B_k` 占 $2t_f$）。因此同一垂直列上同时出现的彩色块，代表 4 张 GPU 在同一时刻并行执行不同的微批次。

### 典型单阶段流水线调度方式

围绕「何时启动反向传播」这一分水岭，每张 GPU 仅持有一段连续层块的单阶段流水线调度演进出了两种代表性方案：**GPipe**（全前向全反向）与 **1F1B（一前向一反向）**。

#### GPipe（全前向全反向调度）

GPipe（[Huang et al., 2019](https://arxiv.org/abs/1811.06965)）采用的调度策略又称**全前向全反向（All-Forward-All-Backward, AFAB）**。对照图 3 上半部分的**方案 A**：
- **执行次序**：4 张 GPU 必须先把全部 $m = 8$ 个微批次的前向传播（蓝色块 `F1` $\sim$ `F8`）顺次推进完毕；直到第 $11 t_f$ 时刻最后一个微批次 `F8` 在末卡 `GPU 3` 完成前向后，反向传播（琥珀色块 `B1` $\sim$ `B8`）才从 `GPU 3` 启动并逐级传回 `GPU 0`。
- **激活显存代价**：以 `GPU 0` 为例，它在第 $0 \sim 8 t_f$ 算完 `F1` $\sim$ `F8` 后，中间必须空等 $9 t_f$ 才能在第 $17 t_f$ 迎来第一个反向 `B1`，在此期间 `F1` 至 `F8` 全部 $m = 8$ 个微批次的中间激活值都必须同时堆叠在 `GPU 0` 显存中。如右侧粉色统计框所示，`GPU 0` 至 `GPU 3` 的单卡峰值驻留激活份数均为 <mark>$m = 8$ 份（4 张卡合计驻留 $p \cdot m = 32$ 份）</mark>。一旦为了压低气泡而增大 $m$，激活显存就会随 $m$ 线性膨胀并迅速触发显存溢出（Out-of-Memory, OOM），迫使 GPipe 必须重度依赖激活重计算（Activation Checkpointing），用额外 $33\%$ 的算力开销去换取显存空间。

#### 1F1B（一前向一反向稳态调度）

为了彻底斩断峰值激活显存与微批次数 $m$ 的线性绑定，PipeDream-Flush 与 Megatron-LM 引入了同步版**一前向一反向调度（One-Forward-One-Backward, 1F1B）**（来源：[Narayanan et al., 2021](https://arxiv.org/abs/2104.04473)）。对照图 3 下半部分的**方案 B**，每张 GPU（阶段 $S_i$，$i \in \{0, 1, \dots, p-1\}$）的执行时间线依次经历三个**执行期（Phase）**（各 GPU 切换时期的时间随流水线并行深度错开）：

1. **① 预热期（Warmup Phase）**：第 $i$ 张 GPU 在启动后先连续执行 <mark>$p - i$ 次前向传播</mark>把管道填满。因为训练刚开始时，下游还没有算出损失并回传梯度，`GPU 0` 手里没有可执行的反向任务，无法从第一步就「一前向一反向」；如果只算 1 个前向 `F1` 就死等 `B1` 回来，又会退化成单微批次串行。因此 `GPU 0` 先连算 `F1` $\sim$ `F4` 共 $4$ 个前向把下游喂饱后便主动暂停，而末卡 `GPU 3` 算完 `F1` 共 $1$ 个前向即可直接触底算出误差，在 $4 t_f$ 时刻立即针对 `F1` 启动反向 `B1`。
2. **② 稳态 1F1B 期（Steady-State Phase）**：一旦首个微批次的反向梯度传回到第 $i$ 张 GPU，该卡立即进入「**算 1 次旧微批次反向 $B_k$ $\to$ 立即释放该微批次的激活显存 $\to$ 算 1 次新微批次前向 $F_{k+p-i}$**」的严格交替循环。因为每新产生 1 份前向激活，就恰好有 1 份旧激活被反向消费并释放，`GPU i` 上驻留的在途激活份数被死死锁在预热结束时的水位 $p - i$ 上。
3. **③ 排空期（Cooldown / Drain Phase）**：当第 $i$ 张 GPU 把全部 $m = 8$ 个微批次的前向都算完后，它依次收尾剩余的 $p - i$ 次反向传播（如 `GPU 0` 在 $25 \sim 33 t_f$ 依次完成 `B6, B7, B8`），将驻留激活彻底清零，随后所有 GPU 同步执行一次优化器权重更新。

::: details 点击展开：算法 1（1F1B 单阶段流水线调度状态机伪代码）
> **算法 1：1F1B（One-Forward-One-Backward）同步流水线调度**（来源：[Narayanan et al., Megatron-LM, 2021](https://arxiv.org/abs/2104.04473)）
> - **输入**：当前阶段编号 $i \in \{0, 1, \dots, p-1\}$，总阶段数 $p$，微批次总数 $m$（满足 $m \ge p$），本地模型子图 $\mathcal{M}_i$
> - **输出**：完成全部 $m$ 个微批次累积后的本地参数梯度 $\nabla_{\theta_i} \mathcal{L}$
>
> 1. 初始化在途激活队列 $\mathcal{Q}_{\text{act}} \leftarrow \emptyset$，本地权重梯度缓冲区 $\nabla_{\theta_i} \mathcal{L} \leftarrow 0$
> 2. 计算当前阶段预热步数 $n_{\text{warmup}} \leftarrow \min(p - i - 1, m)$（注：此处计入稳态首步前的前向次数，使峰值在途数为 $p - i$）
> 3. $n_{\text{steady}} \leftarrow m - n_{\text{warmup}}$
> 4. **for** $k = 1$ **to** $n_{\text{warmup}}$ **do** &emsp;$\triangleright$ **时期 1：预热期（Warmup）**
> 5. &emsp;若 $i > 0$，从上游阶段 $S_{i-1}$ 接收微批次 $k$ 的边界输入激活 $X_k$
> 6. &emsp;执行前向计算 $Y_k \leftarrow \mathcal{M}_i.\text{forward}(X_k)$，将中间激活压入 $\mathcal{Q}_{\text{act}}.\text{push}(k)$
> 7. &emsp;若 $i < p - 1$，向下游阶段 $S_{i+1}$ 异步发送边界输出激活 $Y_k$
> 8. **end for**
> 9. **for** $s = 1$ **to** $n_{\text{steady}}$ **do** &emsp;$\triangleright$ **时期 2：稳态 1F1B 期（Steady State）**
> 10. &emsp;当前待执行前向微批次编号 $k_f \leftarrow n_{\text{warmup}} + s$，待执行反向微批次编号 $k_b \leftarrow s$
> 11. &emsp;若 $i > 0$，接收 $X_{k_f}$；执行前向 $Y_{k_f} \leftarrow \mathcal{M}_i.\text{forward}(X_{k_f})$ 并存入 $\mathcal{Q}_{\text{act}}.\text{push}(k_f)$
> 12. &emsp;若 $i < p - 1$，向下游发送 $Y_{k_f}$，并从下游接收微批次 $k_b$ 的边界激活梯度 $dY_{k_b}$
> 13. &emsp;从队列弹出最早激活 $\mathcal{Q}_{\text{act}}.\text{pop}(k_b)$，执行反向 $(dX_{k_b}, dW_{k_b}) \leftarrow \mathcal{M}_i.\text{backward}(dY_{k_b})$
> 14. &emsp;立即释放微批次 $k_b$ 的前向激活显存，并将 $dW_{k_b}$ 累加至 $\nabla_{\theta_i} \mathcal{L}$
> 15. &emsp;若 $i > 0$，向上游阶段 $S_{i-1}$ 发送输入激活梯度 $dX_{k_b}$
> 16. **end for**
> 17. **for** $c = 1$ **to** $n_{\text{warmup}}$ **do** &emsp;$\triangleright$ **时期 3：排空期（Cooldown）**
> 18. &emsp;$k_b \leftarrow n_{\text{steady}} + c$
> 19. &emsp;若 $i < p - 1$，从下游接收边界激活梯度 $dY_{k_b}$
> 20. &emsp;弹出 $\mathcal{Q}_{\text{act}}.\text{pop}(k_b)$，执行反向计算并释放激活显存，累加权重梯度至 $\nabla_{\theta_i} \mathcal{L}$
> 21. &emsp;若 $i > 0$，向上游发送 $dX_{k_b}$
> 22. **end for**
> 23. **return** $\nabla_{\theta_i} \mathcal{L}$
:::

### 1F1B 调度的显存与吞吐边界

**1F1B 调度本身并不直接缩短单微批次下的气泡时间，而是通过把峰值激活显存上界从 $\mathcal{O}(m)$ 降至 $\mathcal{O}(p)$，为大幅提高微批次数 $m$ 腾出显存空间。**

对比图 3 中 GPipe 与 1F1B 的横轴时间跨度：两套方案的总耗时同样是 $33 t_f$（每个微批次计算耗时 $3 t_f$），每张 GPU 同样有效计算 $24 t_f$、空闲等待 $9 t_f$（气泡时间占比均为 $\frac{9}{33} = \frac{3}{11} \approx 27.3\%$）。但右侧青绿色显存统计框揭示了决定性的差异：在 1F1B 下，第 $i$ 张 GPU（阶段 $S_i$）同时驻留的峰值激活份数从 $m$ 降为 $p - i$（`GPU 0` 为 $4$ 份、`GPU 1` 为 $3$ 份、`GPU 2` 为 $2$ 份、`GPU 3` 仅 $1$ 份，4 张卡合计仅 $10$ 份）。

| 调度策略 | 单阶段气泡时间 $T_{\text{bubble}}$ | 气泡时间占比 $\eta_{\text{bubble}}$ | Stage $i$ 峰值驻留激活微批数 | 首阶段峰值激活份数（$p=4, m=32$） | 全集群累计驻留激活份数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **朴素模型并行（$m=1$）** | $(p - 1)(t_f + t_b)$ | $\frac{p - 1}{p}$ | $1$ | $1$ 份（气泡占比 $75.0\%$） | $p$ |
| **GPipe（AFAB）** | $(p - 1)(t_f + t_b)$ | $\frac{p - 1}{m + p - 1}$ | $m$ | $32$ 份（气泡占比 $8.6\%$） | $p \cdot m$ |
| **1F1B（稳态交替）** | $(p - 1)(t_f + t_b)$ | $\frac{p - 1}{m + p - 1}$ | $p - i$（上限为 $p$） | **$4$ 份**（气泡占比 $8.6\%$） | $\frac{p(p + 1)}{2}$ |

这张对比表改变了分布式训练的参数配置逻辑：<mark>在 1F1B 调度下，增大微批次数 $m$ 完全不会增加任何阶段的峰值激活显存</mark>（当 $p = 4, m = 32$ 时，1F1B 的首阶段峰值激活显存仅为 GPipe 的 $\frac{4}{32} = 12.5\%$）。因此，只要全局批次大小（Global Batch Size）允许拆分出足够多的微批次（通常要求 $m \ge 4p$），1F1B 就能在不触发 OOM 的前提下将流水线并行气泡压缩到 $10\%$ 以内。同时，由于 `Stage 0` 需要驻留 $p$ 份激活而 `Stage 3` 只需驻留 $1$ 份激活，1F1B 产生了**首重尾轻的激活显存梯度**，这也为后续在末阶段放置高显存占用的大词表输出头提供了天然的显存余量。

::: details 点击展开：使用 PyTorch `torch.distributed.pipelining` 构建 1F1B 流水线调度代码示例
PyTorch 原生分布式库提供了 `torch.distributed.pipelining` 模块（源自 PiPPy 项目，来源：[PyTorch Pipelining 官方文档](https://docs.pytorch.org/docs/stable/distributed.pipelining.html)），支持将标准 `nn.Module` 切分为阶段并绑定 `ScheduleGPipe` 或 `Schedule1F1B`。以下代码演示 4 阶段（$p = 4$）、8 微批次（$m = 8$）的 1F1B 训练步写法：

```python
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

# 1. 定义单阶段子模块（对应贯穿示例中的 8 层分块）
class StageSubModule(nn.Module):
    def __init__(self, hidden_dim: int = 4096, num_layers: int = 8):
        super().__init__()
        # 使用线性层列表模拟当前阶段的连续网络层
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.nn.functional.silu(layer(x))
        return x

def run_1f1b_step():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()  # 对应流水线并行阶段数 p = 4
    device = torch.device(f"cuda:{rank}")

    # 2. 实例化当前 rank 专属的阶段子模型并封装为 PipelineStage
    num_microbatches = 8                # 微批次数 m = 8
    sub_mod = StageSubModule(hidden_dim=4096, num_layers=8).to(device, dtype=torch.bfloat16)
    stage = PipelineStage(
        sub_mod,
        stage_index=rank,
        num_stages=world_size,
        device=device,
    )

    # 3. 绑定 1F1B 调度器与均方误差损失函数（自动沿 batch 维切分 m 个微批次）
    loss_fn = nn.MSELoss(reduction="mean")
    schedule = Schedule1F1B(stage, n_microbatches=num_microbatches, loss_fn=loss_fn)

    # 4. 构造全局批次输入 [B_local=8, s=4096, h=4096]，每个微批次 b=1
    x_batch = torch.randn(8, 4096, 4096, device=device, dtype=torch.bfloat16)
    target = torch.randn(8, 4096, 4096, device=device, dtype=torch.bfloat16)

    # 5. 执行一轮完整的 Warmup -> 1F1B Steady State -> Cooldown 流水线调度步
    if rank == 0:
        schedule.step(x_batch)
    elif rank == world_size - 1:
        losses = []
        schedule.step(target=target, losses=losses)
        print(f"[Stage {rank}] Completed m={len(losses)} microbatches, step mean loss: {torch.stack(losses).mean().item():.4f}")
    else:
        schedule.step()

    dist.destroy_process_group()
```

在 4 张 GPU 节点上通过 `torchrun --nproc_per_node=4` 启动该脚本后，末阶段输出如下：

```text
[Stage 3] Completed m=8 microbatches, step mean loss: 1.0012
```

**输出与机制解读**：
1. `Schedule1F1B` 内部自动将第 0 维大小为 `8` 的 `x_batch` 拆解为 `n_microbatches=8` 个形状为 `[1, 4096, 4096]` 的微批次张量，对应单次边界点对点传输量 `32 MiB`。
2. 中间阶段（`rank 1` 与 `rank 2`）调用无参 `schedule.step()` 即可由调度器自动驱动 `irecv`（异步接收上游激活）、前向计算、`isend`（异步发送下游激活）以及反向梯度的对称收发。
:::

## 进阶低气泡流水线调度

在标准 1F1B 调度下，微批次数 $m$ 可以放大以压低气泡；但在大规模集群预训练中，由于多路数据并行副本（Data Parallelism Degree, $N_{\text{DP}}$）已经分走了大量样本，留给单个流水线并行副本的微批次数 $m$ 往往受到全局批次大小上限的严格制约（例如 $m$ 只能取 $8$ 或 $16$，而阶段数 $p$ 达到 $8$ 或 $16$）。当 $m$ 无法继续增大时，还能从哪些维度打破 $\frac{p - 1}{m}$ 的气泡比例下限？

### 气泡压缩与算子解耦原理

**当微批次数 $m$ 固定时，进一步压缩气泡只能依靠两条正交路径：一是把单阶段层块切碎以缩短单次预热步耗时，二是将反向传播拆解为关键路径与非关键路径算子以回填气泡槽位。**

审视气泡耗时公式 $T_{\text{bubble}} = (p - 1)(t_f + t_b)$，在不改变阶段数 $p$ 与微批次数 $m$ 的前提下，要让 $T_{\text{bubble}}$ 变小，只有两个切入点：
1. **缩小时间粒度（切碎层块）**：如果让每张 GPU 不再只持有一整块连续的 $L / p$ 层，而是切成 $v$ 个更薄的层块（每块仅含 $\frac{L}{p \cdot v}$ 层），那么单个微批次穿过单个层块的时间就会缩小为 $\frac{t_f + t_b}{v}$，预热期和排空期的气泡总时长随之缩小至原来的 <mark>$\frac{1}{v}$</mark>。
2. **拆解反向算子（回填气泡）**：传统调度把一次反向传播 $B$ 当作不可分割的原子块（耗时 $t_b \approx 2 t_f$）。事实上，上游阶段 $S_{i-1}$ 只需要当前阶段算出「对输入激活的梯度 $\nabla_X$」即可启动反向，而当前阶段「对本层权重的梯度 $\nabla_W$」根本不在跨阶段依赖链上——将 $\nabla_W$ 剥离出来延后执行，就能直接拿它填满原本空转的气泡时间槽。

![虚拟阶段交错与反向算子 B/W 解耦机制对比图](/images/distributed-parallel/pipeline-parallel/pp-interleaved-and-zerobubble.svg)

*图 4：突破 $\frac{p - 1}{m}$ 气泡下限的两条技术路线：左栏为交错式 1F1B（$v = 2$ 虚拟阶段循环流转），右栏为零气泡调度（Zero Bubble 反向算子 $B/W$ 解耦与气泡回填）。*

### 典型低气泡流水线调度技术

顺着上述两条原理路径，工业界训练框架发展出了三项核心低气泡调度技术：**交错式 1F1B（Interleaved 1F1B）**、**零气泡调度**（Zero Bubble）与 **双向流水线调度（DualPipe）**。

#### 交错式 1F1B（Interleaved 1F1B）

Megatron-LM 提出的**交错式 1F1B 调度**（Interleaved 1F1B Schedule）引入了**虚拟流水线并行阶段**（Virtual Pipeline Stage，或称模型分块 Model Chunk）的概念（来源：[Narayanan et al., 2021](https://arxiv.org/abs/2104.04473)；[Megatron Core Developer Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)）。

对照图 4 左栏（$L = 32, p = 4, v = 2$）：每张物理 GPU 不再持有连续的 8 层，而是持有 $v = 2$ 个互不相邻的 4 层分块（共切出 $p \cdot v = 8$ 个虚拟阶段 `Chunk 0` $\sim$ `Chunk 7`）：
- `GPU 0` 持有 `Chunk 0`（第 1–4 层）与 `Chunk 4`（第 17–20 层）；
- `GPU 1` 持有 `Chunk 1`（第 5–8 层）与 `Chunk 5`（第 21–24 层）；
- `GPU 2` 持有 `Chunk 2`（第 9–12 层）与 `Chunk 6`（第 25–28 层）；
- `GPU 3` 持有 `Chunk 3`（第 13–16 层）与 `Chunk 7`（第 29–32 层）。

在前向传播时，每个微批次先沿 `Chunk 0 → 1 → 2 → 3` 流过 4 张 GPU 完成前 16 层计算，再由 `GPU 3` 将激活回环发回 `GPU 0` 的 `Chunk 4`，继续沿 `Chunk 4 → 5 → 6 → 7` 走完第二圈（后 16 层）。由于每个虚拟阶段只有 $\frac{1}{v}$ 的层数，单次计算耗时降为 $\frac{t_f}{v}$ 与 $\frac{t_b}{v}$，预热与排空气泡时间缩减为 $T_{\text{bubble}}^{\text{interleaved}} = \frac{(p - 1)(t_f + t_b)}{v}$，对应的气泡比与气泡时间占比公式更新为：

$$\eta_{\text{bubble}}^{\text{interleaved}} = \frac{p - 1}{v \cdot m + p - 1} \tag{3}$$

在贯穿示例（$p = 4, m = 8$）中，开启 $v = 2$ 的交错式调度后，气泡比 $r_{\text{bubble}}$ 从 $\frac{3}{8} = 37.5\%$ 直接减半至 <mark>$\frac{3}{2 \times 8} = 18.75\%$</mark>，气泡占总步长时间的比例从 $27.3\%$ 降至 $15.8\%$。（注：Megatron-LM 标准交错式 1F1B 要求微批次数 $m$ 必须是物理阶段数 $p$ 的整数倍；后续 Llama 3.1 训练进一步融合了深度优先与广度优先优先级配置，支持在不改动阶段切分的前提下动态调整批次大小，来源：[Dubey et al., Llama 3, 2024](https://arxiv.org/abs/2407.21783)。）

#### 零气泡调度（Zero Bubble）

交错式 1F1B 虽然把气泡压小了 $v$ 倍，却带来了 $v$ 倍的跨机点对点通信量。**零气泡流水线调度（Zero Bubble Pipeline Parallelism）**（[Qi et al., ICLR 2024](https://arxiv.org/abs/2401.10241)）则在不增加任何跨阶段通信次数的前提下，通过算子级解耦直接消灭计算气泡。

对照图 4 右栏，以线性层前向运算 $Y = X W$ 为例（其中输入激活 $X \in \mathbb{R}^{(b \cdot s) \times h_{\text{in}}}$，权重 $W \in \mathbb{R}^{h_{\text{in}} \times h_{\text{out}}}$，下游传回的输出梯度为 $dY = \frac{\partial \mathcal{L}}{\partial Y}$），其反向传播在底层本就由两个独立的通用矩阵乘（GEMM）算子组成：
1. **输入激活梯度算子 $B$（Backward for Inputs）**：计算 $dX = dY \cdot W^{\top}$（耗时约等于 $t_f$）。由于上游阶段 $S_{i-1}$ 必须收到 $dX$ 才能启动其自身的反向传播，**算子 $B$ 处在跨阶段依赖的关键路径上**，一旦收到下游梯度 $dY$ 必须立即执行并触发 P2P 发送。
2. **本卡权重梯度算子 $W$（Backward for Weights）**：计算 $dW = X^{\top} \cdot dY$（耗时同样约等于 $t_f$）。由于 $dW$ 只用于累加到本卡的参数梯度缓冲区中，不向任何其他阶段发送，**算子 $W$ 完全不在跨阶段关键路径上**，只需在本轮末尾执行 `optimizer.step()` 之前算完即可。

::: details 点击展开：手算小算例（为什么每层反向都要算 dX 和 dW 两个梯度）
构造一个跨两张 GPU 的两层标量网络：输入 $x = 3$，第一层在 `GPU 0`（权重 $W_0 = 2$），第二层在 `GPU 1`（权重 $W_1 = 4$），目标值 $y^* = 20$，损失函数 $\mathcal{L} = \frac{1}{2}(Y - y^*)^2$。

1. **前向传播（`GPU 0` $\to$ `GPU 1`）**：
   `GPU 0` 计算第一层输出 $A_0$：
   $$
   \begin{aligned}
   A_0 &= x \cdot W_0 &&\text{（第 1 层前向乘法）} \\
   &= 3 \times 2 &&\text{（代入 x=3, W0=2）} \\
   &= 6 &&\text{（发送给 GPU 1）}
   \end{aligned}
   $$
   `GPU 1` 收到输入 $X_1 = A_0 = 6$ 后计算第二层输出 $Y$ 与损失梯度 $dY$：
   $$
   \begin{aligned}
   Y &= X_1 \cdot W_1 &&\text{（第 2 层前向乘法）} \\
   &= 6 \times 4 &&\text{（代入 X1=6, W1=4）} \\
   &= 24 &&\text{（预测输出值）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   dY &= \frac{\partial \mathcal{L}}{\partial Y} &&\text{（输出梯度定义）} \\
   &= Y - y^* &&\text{（平方损失求导）} \\
   &= 4 &&\text{（代入 Y=24, y*=20）}
   \end{aligned}
   $$
2. **为什么 `GPU 1` 反向时必须算两个梯度**：
   因为乘式 $Y = X_1 \cdot W_1$ 有**两个自变量**：一个是从 `GPU 0` 传过来的激活 $X_1$，另一个是 `GPU 1` 自己要更新的权重 $W_1$。按多元链式法则，两路偏导数各自承担不同职责：
   - **算子 $B$（对输入 $X_1$ 求导，给 `GPU 0` 接力用）**：
     $$
     \begin{aligned}
     dX_1 &= dY \cdot W_1 &&\text{（对 X1 求偏导）} \\
     &= 4 \times 4 &&\text{（代入 dY=4, W1=4）} \\
     &= 16 &&\text{（必须发回 GPU 0）}
     \end{aligned}
     $$
     只有收到 $dX_1 = 16$，`GPU 0` 才能进而算出第一层权重梯度 $dW_0 = 48$（由 $x \cdot dX_1$ 得）；若 `GPU 1` 迟迟不发 $dX_1$，`GPU 0` 就会一直空等。
   - **算子 $W$（对本卡权重 $W_1$ 求导，留在本卡更新用）**：
     $$
     \begin{aligned}
     dW_1 &= X_1 \cdot dY &&\text{（对 W1 求偏导）} \\
     &= 6 \times 4 &&\text{（代入 X1=6, dY=4）} \\
     &= 24 &&\text{（留在本卡缓冲区）}
     \end{aligned}
     $$
     `GPU 0` 计算 $dW_0 = 48$ 的过程**完全用不到 $dW_1 = 24$**；因此 `GPU 1` 可以先把算完的 $dX_1 = 16$ 立刻发回 `GPU 0`，而把乘法 $6 \times 4 = 24$ 延后到后续空闲气泡时间槽里再算。
3. **推广到一般矩阵形状（为什么公式里带有转置 $\top$）**：
   当输入激活为矩阵 $X \in \mathbb{R}^{N \times h_{\text{in}}}$、权重为 $W \in \mathbb{R}^{h_{\text{in}} \times h_{\text{out}}}$ 时，输出梯度 $dY$ 与 $Y$ 同形（$[N, h_{\text{out}}]$）。为了使梯度矩阵与原张量形状严格对齐，两步偏导数各自对应一次矩乘转置：$dX = dY \cdot W^{\top}$ 的形状为 $[N, h_{\text{out}}] \times [h_{\text{out}}, h_{\text{in}}] = [N, h_{\text{in}}]$（对齐 $X$），$dW = X^{\top} \cdot dY$ 的形状为 $[h_{\text{in}}, N] \times [N, h_{\text{out}}] = [h_{\text{in}}, h_{\text{out}}]$（对齐 $W$）。
:::

观察图 4 右下方的「气泡回填对比」：
- 在传统 1F1B 中，`B1` 与 `W1` 被绑死在同一个反向槽位里，`Stage 0` 必须干等 `Stage 1` 把 `B1 + W1` 全部算完才能收到梯度，在预热与稳态切换处留下宽大的红色斜线气泡；
- 在 Zero Bubble 调度下，每个阶段一算完 $B_k$ 就立刻把 $dX_k$ 发给上游阶段，让上游阶段提前 $t_W$ 的时间启动反向；而当前阶段把拆出来的 $W_k$ 放入待执行池，每当流水线调度出现等待气泡槽位时，立即弹出一个 $W_k$（图 4 中的青色块 `W1(填)`、`W2(填)`、`W3(填)`）把空闲槽位填满。在算子耗时均匀（$t_F \approx t_B \approx t_W$）的条件下，Zero Bubble（如 `ZB-H2` 调度）能够在理论上将计算气泡彻底清零。

::: details 点击展开：算法 2（Zero Bubble 基于 B/W 拆分的启发式调度伪代码）
> **算法 2：Zero Bubble 细粒度 $F / B / W$ 气泡回填调度**（来源：[Qi et al., Zero Bubble Pipeline Parallelism, 2024](https://arxiv.org/abs/2401.10241)）
> - **输入**：当前阶段编号 $i \in \{0, \dots, p-1\}$，微批次数 $m$，允许的最大在途激活峰值上限 $M_{\max}$
> - **输出**：本轮全部 $m$ 个微批次累积完成的权重梯度 $\nabla_{\theta_i} \mathcal{L}$
>
> 1. 初始化已完前向计数 $c_F \leftarrow 0$，已完输入梯度计数 $c_B \leftarrow 0$，已完权重梯度计数 $c_W \leftarrow 0$
> 2. 初始化待执行权重梯度队列 $\mathcal{Q}_W \leftarrow \emptyset$，在途激活计数 $n_{\text{act}} \leftarrow 0$
> 3. **while** $c_W < m$ **do**
> 4. &emsp;**if** 下游阶段发来的微批次 $k = c_B + 1$ 的激活梯度 $dY_k$ 已到达 **then**
> 5. &emsp;&emsp;执行关键路径算子 $B_k$：$dX_k \leftarrow dY_k \cdot W_i^{\top}$，若 $i > 0$ 立即异步发送 $dX_k$ 至上游 $S_{i-1}$
> 6. &emsp;&emsp;将微批次 $k$ 的 $(X_k, dY_k)$ 引用推入待计算队列 $\mathcal{Q}_W.\text{push}(k)$，更新 $c_B \leftarrow c_B + 1$
> 7. &emsp;**else if** $c_F < m$ **and** $n_{\text{act}} < M_{\max}$ **and** 上游微批次 $k = c_F + 1$ 的输入 $X_k$ 已就绪 **then**
> 8. &emsp;&emsp;执行前向算子 $F_k$：$Y_k \leftarrow \mathcal{M}_i.\text{forward}(X_k)$，若 $i < p - 1$ 立即异步发送 $Y_k$ 至下游 $S_{i+1}$
> 9. &emsp;&emsp;更新 $c_F \leftarrow c_F + 1$，在途激活数 $n_{\text{act}} \leftarrow n_{\text{act}} + 1$
> 10. &emsp;**else if** $\mathcal{Q}_W \neq \emptyset$ **then** &emsp;$\triangleright$ **核心机制：利用等待气泡槽位回填延迟的算子 $W$**
> 11. &emsp;&emsp;从队列弹出最早待算微批次 $k \leftarrow \mathcal{Q}_W.\text{pop}()$
> 12. &emsp;&emsp;执行权重梯度算子 $W_k$：$dW_k \leftarrow X_k^{\top} \cdot dY_k$，累加至 $\nabla_{\theta_i} \mathcal{L}$
> 13. &emsp;&emsp;释放微批次 $k$ 驻留的前向激活 $X_k$ 与梯度 $dY_k$，更新 $n_{\text{act}} \leftarrow n_{\text{act}} - 1$，$c_W \leftarrow c_W + 1$
> 14. &emsp;**end if**
> 15. **end while**
> 16. **return** $\nabla_{\theta_i} \mathcal{L}$
:::

#### 双向流水线调度（DualPipe）

在大规模混合专家模型（Mixture-of-Experts, MoE）训练中，除了流水线并行气泡外，专家并行（Expert Parallelism, EP）跨节点路由产生的 `All-to-All` 通信也会暴露在关键路径上。DeepSeek-V3 提出的 **DualPipe（双向流水线并行调度）**（来源：[DeepSeek-V3 Technical Report, 2024](https://arxiv.org/abs/2412.19437)）在 Zero Bubble 的 $B/W$ 细粒度拆分基础上，进一步引入了**对称双向微批次流与前反向计算-通信重叠**。

![DeepSeek-V3 中的 DualPipe 双向流水线并行调度时间线](/images/distributed-parallel/pipeline-parallel/deepseek-v3-dualpipe-schedule.png)

*图 5：DeepSeek-V3 中的 DualPipe 双向流水线并行调度时间线（8 个流水线阶段、双向共 20 个微批次，展示前向、输入梯度反向 B、权重梯度反向 W 以及前反向重叠执行槽位）。来源：[DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437)。*

对照图 5 的官方调度时间线，可以清晰读出 DualPipe 的三项核心设计：
1. **双向对称喂入（Bidirectional Feeding）**：每对相向的设备同时持有正向与反向镜像的模型层分块（参数副本多存一份，但在大规模 DP/ZeRO-1 集群中单卡权重占比极小）。一半微批次从 `Device 0 → Device 7` 自上而下流动，另一半微批次同时从 `Device 7 → Device 0` 自下而上流动，使原本首尾不对称的预热与排空气泡在两个方向上互补咬合，将流水线并行气泡缩减至 $\left(\frac{p}{2} - 1\right)$ 级别。
2. **前向与反向双流重叠（Overlapped Forward & Backward，图 5 中的橙绿拼色块）**：在稳态阶段，调度器将「正向流微批次的前向块（橙色）」与「反向流微批次的反向块（绿色）」打包进同一个组合时间槽并发执行——当一个流在执行注意力或 MLP 矩阵计算时，正好完整掩盖另一个流的跨节点专家并行 `All-to-All` 通信与阶段边界 `P2P` 通信。
3. **天蓝色 $W$ 块收尾回填（Backward for Weights）**：与 Zero Bubble 一致，图 5 中浅绿色块代表关键路径上的输入梯度算子 $B$，天蓝色块代表解耦出来的权重梯度算子 $W$；调度器将 $W$ 块精确安插在启动过渡区与尾部排空区的空隙中，实现了接近零气泡与接近零通信暴露的稳态吞吐。

### 低气泡调度的通信与显存边界

**任何气泡压缩技术都遵循系统开销转移定律：交错式 1F1B 用 $v$ 倍跨机通信量换取气泡减半，而 Zero Bubble 与 DualPipe 则用额外的在途激活或镜像权重显存换取气泡消除。**

将四种主流流水线调度方案放在同一组参数（阶段数 $p$、单向微批次数 $m$、虚拟阶段数 $v$）下横向对比，可以清晰划出各自的工程代价边界：

| 调度策略 | 气泡比 $r_{\text{bubble}}$（相对计算时间） | 跨阶段 P2P 通信总量倍率 | 首阶段峰值驻留激活份数 | 额外权重显存开销 | 核心适用边界 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GPipe（AFAB）** | $\frac{p - 1}{m}$ | $1\times$ | $m$ | 无 | 仅适合极小 $m$ 或开启全量重计算的简单基线 |
| **1F1B（标准单阶段）** | $\frac{p - 1}{m}$ | $1\times$ | $p$ | 无 | <mark>通用生产默认项</mark>（当 $m \ge 4p$ 时气泡与通信最均衡） |
| **Interleaved 1F1B** | $\frac{p - 1}{v \cdot m}$ | **$v\times$** | $p + \frac{p - 1}{v}$（约增 $1.25\times$） | 无 | $m$ 受全局批次限制较小（如 $m \approx p \sim 2p$）且跨机带宽充裕 |
| **Zero Bubble（ZB-H2）** | $\approx 0$（理想均质下） | $1\times$ | $p + 1 \sim 2p$（取决于 $W$ 延迟步数） | 无 | 跨机带宽受限、无法承受 $v\times$ 通信放大，且显存有余量保留 $X$ |
| **DualPipe（双向重叠）** | $\frac{p/2 - 1}{m}$（配合 $B/W$ 趋近 $0$） | $1\times$（双向并发全双工） | $p + 1$ | **需存 $2\times$ 参数副本** | 大规模跨节点 MoE 训练（需同时掩盖 PP 气泡与 EP `All-to-All`） |

从表中可以提炼出两条关键的工程红线：
1. **交错式 1F1B 的网络延迟边界**：虚拟阶段数 $v$ 绝不是越大越好。每当 $v$ 翻倍，微批次在阶段间循环的圈数就翻倍，单步内的 P2P `send`/`recv` 调用次数变为 $v$ 倍。如果跨节点网络延迟较高或开启了小微批次，过大的 $v$（如 $v \ge 4$）会导致频繁的小包通信暴露在计算之外，反而抵消气泡缩减的收益。
2. **Zero Bubble 的激活生命周期延长代价**：在标准 1F1B 中，反向传播一旦算完，$X_k$ 立刻释放；而在 Zero Bubble 中，算子 $B_k$ 虽然只读权重 $W$ 即可算出 $dX_k$，但被延迟的算子 $W_k$ 在稍后执行 $dW_k = X_k^{\top} dY_k$ 时仍然需要读取前向激活 $X_k$ 与上游梯度 $dY_k$。因此，**将 $W_k$ 推迟几个时间槽，就意味着 $X_k$ 与 $dY_k$ 必须在显存里多驻留几个时间槽**。此外，Zero Bubble 还要求绕过 PyTorch 默认的整层自动微分钩子，单独定制线性层的 $B$ 与 $W$ 反向内核。

## 阶段负载均衡与工程边界

前文所有气泡公式都隐含了一个理想假设：每个阶段执行单个微批次的前向耗时 $t_f$ 完全相等。然而在真实的 Transformer 语言模型中，如果机械地把 32 层按 `8 + 8 + 8 + 8` 均分给 4 个阶段，首尾阶段的附加模块会立即打破这一均质假设——为什么层数均分反而会在稳态阶段制造出新的同步等待气泡？

### 阶段木桶效应与负载均衡原理

**流水线并行的稳态吞吐受制于耗时最长的瓶颈阶段（Straggler Stage），任意一个阶段的额外计算耗时都会在每个微批次步被放大并迫使其余 $p - 1$ 个阶段同步空转。**

在 1F1B 稳态阶段，微批次以固定节拍在相邻阶段间交接。设第 $i$ 个阶段处理单个微批次的前反向总耗时为 $t_i = t_{f, i} + t_{b, i}$，全部流水线并行阶段中最慢阶段的耗时为 $t_{\max} = \max_{0 \le i < p} t_i$，平均阶段耗时为 $\bar{t} = \frac{1}{p}\sum_{i=0}^{p-1} t_i$。当 $m$ 较大时，最慢阶段决定了整个流水线调度的步进节拍，其余阶段每处理完一个微批次，都必须额外停顿 $(t_{\max} - t_i)$ 等待最慢阶段交出激活或梯度。由此引发的**负载不均附加等待占比**为：

$$\eta_{\text{imbalance}} \approx \frac{t_{\max} - \bar{t}}{t_{\max}} \tag{4}$$

在 Transformer 架构中，破坏阶段均衡的元凶集中在首阶段 $S_0$ 与末阶段 $S_{p-1}$：
- **首阶段 $S_0$ 额外承担词嵌入层（Token Embedding）**：虽然前向仅是一次查表（Gather），但在反向传播时需要将长度为 $s$ 的梯度聚合回形状为 $[V, h]$ 的巨型词表权重矩阵；
- **末阶段 $S_{p-1}$ 额外承担输出投影头（LM Head）与词表交叉熵损失（Cross-Entropy Loss）**：当词表容量 $V$ 很大时（如 Llama-3 的 $V = 128256$ 或 Qwen2.5 的 $V = 152064$），末阶段必须对每个词元执行一次 $[b \cdot s, h] \times [h, V]$ 的超大矩阵乘以算出 Logits，并在其上执行 Softmax 与交叉熵求导。

在贯穿示例（$L = 32, h = 4096, V = 128256, s = 4096, b = 1$，以 Llama-3-8B 同款 SwiGLU 中间维 $d_{\text{ff}} = 14336$、分组查询注意力 GQA 32 查询头 / 8 键值头核算）中：
- **1 个标准 Transformer 层的参数量**约为 $218.1\text{ M}$（`BF16` 权重占 $416.0\text{ MiB}$），单微批次前向计算量约为 $1.79\text{ TFLOPs}$；
- **末阶段的输出头（LM Head）参数量**单独就高达 $h \times V = 4096 \times 128256 \approx 525.3\text{ M}$（`BF16` 权重占 $1002.0\text{ MiB}$，相当于 <mark>$2.41$ 个标准 Transformer 层的参数量</mark>），单微批次前向 GEMM 计算量达 $4.30\text{ TFLOPs}$（相当于 **$2.41$ 个 Transformer 层的计算量**），且为了计算交叉熵损失，物化 `FP32` 精度的 Logits 张量 $[1, 4096, 128256]$ 及其梯度会瞬间额外吞噬 <mark>$2.0\text{ GiB} \sim 4.0\text{ GiB}$</mark> 的峰值显存！

如果按 `8 + 8 + 8 + 8` 均匀分摊 32 层，`Stage 3` 的实际计算负载相当于 $8 + 2.41 = 10.41$ 个等效层，比中间阶段 `Stage 1/2`（8 个等效层）慢了约 $30\%$。代入式 (4)，仅末阶段过载这一项就会在整个稳态期间凭空制造出 $\frac{10.41 - 8.60}{10.41} \approx 17.4\%$ 的木桶等待气泡，并极易在 `Stage 3` 率先触发显存溢出。

::: details 点击展开：贯穿示例（32 层模型，$V = 128256$）各模块参数量、FLOPs 与显存分项核算推导
固定贯穿示例超参数：$L = 32$，$h = 4096$，GQA 查询头数 $n_q = 32$，键值头数 $n_{kv} = 8$，头维度 $d_h = 128$，SwiGLU 前馈中间维 $d_{\text{ff}} = 14336$，词表大小 $V = 128256$，单微批次词元数 $N_{\text{tok}} = b \cdot s = 4096$（其中 $b = 1, s = 4096$）。

1. **核算单个标准 Transformer 层的参数量 $P_{\text{layer}}$**：
   单层包含注意力投影（$W_Q, W_K, W_V, W_O$）与 SwiGLU 三矩阵（$W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$）：
   $$
   \begin{aligned}
   P_{\text{attn}} &= h \cdot (n_q d_h) + 2 \cdot h \cdot (n_{kv} d_h) + (n_q d_h) \cdot h &&\text{（Q/K/V/O 投影参数）} \\
   &= 4096 \times 4096 + 2 \times 4096 \times 1024 + 4096 \times 4096 &&\text{（代入维度数值）} \\
   &= 41,943,040 &&\text{（合计 41.94M 参数）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   P_{\text{mlp}} &= 3 \cdot h \cdot d_{\text{ff}} &&\text{（SwiGLU 三矩阵参数）} \\
   &= 3 \times 4096 \times 14336 &&\text{（代入 h 与 d\_ff）} \\
   &= 176,160,768 &&\text{（合计 176.16M 参数）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   P_{\text{layer}} &= P_{\text{attn}} + P_{\text{mlp}} &&\text{（单层总参数量）} \\
   &= 218,103,808 &&\text{（约 218.10M 参数）}
   \end{aligned}
   $$
2. **核算词嵌入层 / 输出头（LM Head）的参数量 $P_{\text{vocab}}$ 与等效层数**：
   $$
   \begin{aligned}
   P_{\text{vocab}} &= V \cdot h &&\text{（词表投影矩阵规模）} \\
   &= 128256 \times 4096 &&\text{（代入词表与隐藏维）} \\
   &= 525,336,576 &&\text{（约 525.34M 参数）}
   \end{aligned}
   $$
   求输出头相当于多少个标准 Transformer 层：
   $$
   \begin{aligned}
   R_{\text{equiv}} &= \frac{P_{\text{vocab}}}{P_{\text{layer}}} &&\text{（输出头与单层参数比）} \\
   &= \frac{525,336,576}{218,103,808} &&\text{（代入精确参数量）} \\
   &\approx 2.41 &&\text{（等效于 2.41 个标准层）}
   \end{aligned}
   $$
3. **核算末阶段交叉熵损失的 Logits 张量瞬时显存 $M_{\text{logits}}$**：
   为保证 Softmax 数值稳定性，输出头生成的 Logits 通常转为 `FP32`（每元素 $4\text{ Bytes}$）计算交叉熵，前向输出与反向梯度各占一份 $[b, s, V]$ 缓冲区（若未启用融合交叉熵算子如 Fused Vocab Parallel CrossEntropy）：
   $$
   \begin{aligned}
   M_{\text{logits}} &= 2 \cdot b \cdot s \cdot V \cdot 4\text{ Bytes} &&\text{（前向 Logits + 反向梯度）} \\
   &= 2 \times 1 \times 4096 \times 128256 \times 4\text{ Bytes} &&\text{（代入 b=1, s=4096）} \\
   &= 4,202,692,608\text{ Bytes} &&\text{（精确字节数）} \\
   &\approx 3.91\text{ GiB} &&\text{（按 1024³ 换算）}
   \end{aligned}
   $$
:::

### 首尾阶段异构层分配机制

为了消除首尾阶段的计算与显存尖峰，生产级训练系统主要从**非均匀层数切分**与**共享权重跨阶段同步**两方面做针对性治理。

#### 词嵌入层与输出头层数扣减

最直接且零侵入的工程手段是**非均匀层分配（Non-uniform Layer Partitioning）**：不再按 $\frac{L}{p}$ 机械均分，而是把首阶段（尤其是承担 LM Head 与 Loss 计算的末阶段）视作已经预占了 $1 \sim 2$ 个等效层，从其分配的 Transformer 层数中扣减出来补给中间阶段。

以贯穿示例的 32 层模型切分到 $p = 4$ 个阶段为例：
- **均匀切分（反面基线）**：层数分配为 `[8, 8, 8, 8]`，此时四个阶段的等效计算层负载约为 `[8.2, 8.0, 8.0, 10.41]`，`Stage 3` 成为严重拖慢全局的木桶短板；
- **非均匀扣减切分（工程推荐）**：将 `Stage 3` 的 Transformer 层数扣减 2 层补给中间阶段，调整为 **`[8, 9, 9, 6]`**（或同时照顾首阶段调整为 **`[7, 9, 9, 7]`**）。在 `[8, 9, 9, 6]` 分配下，四个阶段的等效计算负载收敛为 `[8.2, 9.0, 9.0, 8.41]`，最慢阶段耗时从 $10.41$ 等效层降至 $9.0$ 等效层，单步稳态吞吐直接提升约 <mark>$13.5\%$</mark>。在 Megatron-LM 中，这一策略通过 `--decoder-first-pipeline-num-layers` 与 `--decoder-last-pipeline-num-layers`（或自定义 `--pipeline-model-parallel-layout`）显式配置；同时配合**词表并行交叉熵**（Vocab-Parallel Cross-Entropy）或**融合线性交叉熵（Fused Linear Cross-Entropy，如 Liger-Kernel / CutCrossEntropy）**，在不物化完整 $[b, s, V]$ Logits 张量的情况下分块计算损失，彻底抹平末阶段的 $3.91\text{ GiB}$ 显存尖峰。

#### 共享词表权重跨阶段同步

在部分架构（如 GPT-2、T5、Gemma 及部分轻量模型）中，模型采用**词表权重绑定**（Tied Word Embeddings / Weight Tying）设计：首层的词嵌入矩阵 $W_{\text{emb}} \in \mathbb{R}^{V \times h}$ 与末层的输出头投影矩阵 $W_{\text{head}}$ 在数学上是同一个参数矩阵 $W_{\text{vocab}}$。

在**单张 GPU** 上训练时，这两个模块只需把指针指向同一块显存地址即可：前向被读取两次，反向时 PyTorch 自动微分会把「输出头回传的梯度 $\nabla W_{\text{head}}$」与「词嵌入层回传的梯度 $\nabla W_{\text{emb}}$」直接累加进同一块 `.grad` 显存里，不存在跨卡通信。

但模型被流水线并行切开后，首阶段 $S_0$ 与末阶段 $S_{p-1}$ 位于不同的物理 GPU 上，显存彼此隔离，无法再共用同一块显存指针（若只在 $S_0$ 存一份、让 $S_{p-1}$ 每个微批次都跨卡来拉取这 $1002\text{ MiB}$ 的词表权重，通信开销过大）。因此工程上只能在 $S_0$ 与 $S_{p-1}$ 各自保留一份 $W_{\text{vocab}}$ 副本：
1. **梯度各自残缺**：一轮反向传播结束后，$S_0$ 本地只算出了输入查表贡献的梯度 $\nabla W_{\text{emb}}$（它看不到输出头产生的梯度），而 $S_{p-1}$ 本地只算出了输出投影贡献的梯度 $\nabla W_{\text{head}}$（它也看不到输入查表产生的梯度）。
2. **不合并就会参数分叉且无法分段更新**：如果两张卡各自直接用残缺的一半梯度去更新本地参数，第一步更新结束后，$S_0$ 和 $S_{p-1}$ 手里的词表矩阵就会变成两个完全不同的权重，违背「共享同一套词表参数」的模型定义；同时，由于现代训练普遍使用的 `AdamW` 优化器（含梯度平方项 $g_t^2$ 与动量归一化）以及全局梯度裁剪（Global Gradient Clipping）都是**非线性**的，也不能让 $S_{p-1}$ 先用半份梯度更新一次、再由 $S_0$ 补更新另一半。
3. **步末额外通信合并**：因此，在全部 $m$ 个微批次完成反向后、执行 `optimizer.step()` 之前，系统必须在仅包含 $\{S_0, S_{p-1}\}$ 的二元通信子组（Embedding Process Group）上额外执行一次 `AllReduce` 求和，把两端的半份梯度合成完整梯度并分发回首尾两张卡：
   $$\nabla W_{\text{vocab}} = \nabla W_{\text{emb}} + \nabla W_{\text{head}}$$
   从而保证首尾两份副本用完全一致的合成梯度同步更新，始终保持数值相等。

### 流水线并行的系统选型边界

**流水线并行在训练侧是跨节点分摊模型状态、规避层内高频通信的主力维度，但在推理侧仅提升多请求并发吞吐、无法降低单请求首字延迟（TTFT）与逐词解码延迟（TPOT）。**

在构建多维混合并行（3D / 5D Parallelism）方案时，经常需要在**流水线并行（PP）**、**张量并行**（TP）与**全分片数据并行**（ZeRO-3 / FSDP）之间做边界抉择，并区分训练与推理两类场景的诉求差异：

| 对比维度 | 流水线并行（PP） | 张量并行（TP） | 全分片数据并行（ZeRO-3 / FSDP） |
| :--- | :--- | :--- | :--- |
| **切分对象与粒度** | 按层深纵向切分，每卡持有完整的连续层块 | 在单层矩阵乘内部按列/行切分，每卡持有一层的一部分 | 每卡持有所有层的 $\frac{1}{N}$ 参数分片，计算前按层聚合还原 |
| **跨设备通信内容** | 仅在阶段切分面点对点传输**边界激活与激活梯度** | 每层内部高频 `AllReduce` / `AllGather` **层内激活** | 每层前向/反向通过 `AllGather` / `ReduceScatter` 传输**模型权重与梯度** |
| **贯穿示例单步单卡通信量** | **$0.50\text{ GiB}$**（$m=8$ 个微批次往返，单边界仅 $64\text{ MiB} \times 8$） | **$56.0\text{ GiB}$**（$m=8$，32 层每层 4 次 Ring AllReduce，TP=8） | **$39.3\text{ GiB}$**（32 层参数 $13.1\text{ GiB}$，每步 $3\times$ 参数量集合通信） |
| **硬件拓扑映射层级** | **跨服务器节点（Inter-node）**，可容忍 InfiniBand / RoCE 带宽 | **严格限制在节点内（Intra-node）** 高速 NVLink / NVSwitch 域 | 节点内或中小规模跨节点（大模型跨多机需配合 Hybrid Sharding） |
| **对推理延迟的影响** | **不降低单请求延迟**（单请求仍需串行流过所有层），仅通过多请求交错提升总吞吐 | **直接降低单请求延迟**（多卡协同并发计算同一层，缩短单层耗时与访存） | 不适用于低延迟在线推理（逐层聚拢权重通信开销过大） |

顺着这张全局对账表，可以在工程实践中确立三条清晰的选型准则：

1. **为什么超大规模训练选择「节点内 TP + 跨节点 PP + 外层 DP（ZeRO-1/2）」而非纯 ZeRO-3**：对照表中第三行数据，同样训练贯穿示例的 32 层模型（$m = 8$ 个微批次），ZeRO-3 在每个训练步需要通过集合通信搬运 3 倍模型参数量（约 $39.3\text{ GiB}$，若在每个微批次之间都释放并重新 `AllGather` 权重，通信量更会乘以 $m$ 倍暴涨至 $220\text{ GiB}$ 以上）。相比之下，流水线并行在每个阶段边界上累计往返 8 个微批次的激活与梯度，总通信量仅为 <mark>$64\text{ MiB} \times 8 = 512\text{ MiB}$（$0.50\text{ GiB}$），不到 ZeRO-3 通信量的 $\frac{1}{75}$</mark>。因此，当集群规模跨越数十乃至数百个节点、机间网络带宽成为瓶颈时，用 PP 跨机切分模型层、把 DP 通信收敛在步末一次梯度同步，远比跨全集群跑 ZeRO-3 更节省机间带宽。
2. **推理侧（Inference）流水线并行的适用边界**：在推理阶段没有反向传播（即只有 $F$、没有 $B$），因此不存在前反向等待导致的训练式气泡。但对于单个推理请求而言，它的词元必须依次串行走过 $S_0 \to S_1 \to \dots \to S_{p-1}$，没有多卡同时加速同一层计算，因此**推理 PP 无法缩短单请求的首字延迟（Time-To-First-Token, TTFT）或逐词元生成延迟（Time-Per-Output-Token, TPOT）**，甚至会因跨机 P2P 传输增加数毫秒延迟。推理引擎（如 vLLM、SGLang 在配置 `--pipeline-parallel-size > 1` 时）仅在**单机 8 卡放不下模型权重与 KV Cache，且线上存在高并发多批次请求**（Continuous Batching 可切出多个微批次填满各阶段）时，才用跨节点 PP 扩展容量与总吞吐。

::: details 点击展开：单训练步下 PP、TP 与 ZeRO-3 通信字节量完整对账推导
以全文贯穿示例为准：层数 $L = 32$，每层参数量 $P_{\text{layer}} \approx 218.10\text{ M}$（32 层主体参数合计 $P_{\text{total}} \approx 6.98\text{ B}$，连同首尾词表后总参数约 $8.03\text{ B}$，此处以 32 层主体或 $7.0\text{ B}$ 整数基准核算：`BF16` 权重体积 $\Phi = 14.0\text{ GiB}$），单微批次激活张量体积 $V_{\text{act}} = b \cdot s \cdot h \cdot 2\text{ Bytes} = 32\text{ MiB}$，单步微批次数 $m = 8$，并行度 $p = t = d = 8$（或 $p = 4$）。

1. **核算流水线并行（PP）单阶段边界在单个训练步的总通信量 $C_{\text{PP}}$**：
   每个微批次在相邻阶段边界上前向发送 1 次激活（$32\text{ MiB}$）、反向接收 1 次梯度（$32\text{ MiB}$），$m = 8$ 个微批次在单个边界上的双向总传输量为：
   $$
   \begin{aligned}
   C_{\text{PP}} &= 2 \cdot m \cdot V_{\text{act}} &&\text{（m 个微批次前反向往返）} \\
   &= 2 \times 8 \times 32\text{ MiB} &&\text{（代入 m=8, V\_act=32MiB）} \\
   &= 512\text{ MiB} &&\text{（即 0.50 GiB）}
   \end{aligned}
   $$
   即使开启 $v = 2$ 的交错式 1F1B，单步通信量也仅为 $v \cdot C_{\text{PP}} = 1.0\text{ GiB}$。
2. **核算张量并行（TP，$t = 8$）单卡在单个训练步的总通信量 $C_{\text{TP}}$**：
   在 Megatron-LM 标准 TP 下，每个 Transformer 层在前向执行 2 次 `AllReduce`、反向执行 2 次 `AllReduce`（共 4 次）。每次 Ring `AllReduce` 单卡收发数据量为 $2\frac{t - 1}{t} V_{\text{act}}$。对于 $L = 32$ 层、$m = 8$ 个微批次：
   $$
   \begin{aligned}
   C_{\text{TP}} &= 4 \cdot L \cdot m \cdot 2\frac{t - 1}{t} V_{\text{act}} &&\text{（每层 4 次 Ring AllReduce）} \\
   &= 4 \times 32 \times 8 \times 2 \times \frac{7}{8} \times 32\text{ MiB} &&\text{（代入 L=32, m=8, t=8）} \\
   &= 57,344\text{ MiB} &&\text{（精确 MiB 数）} \\
   &= 56.0\text{ GiB} &&\text{（为 PP 通信量的 112 倍）}
   \end{aligned}
   $$
3. **核算全分片数据并行（ZeRO-3 / FSDP，$d = 8$）单卡在单个训练步的最小通信量 $C_{\text{ZeRO-3}}$**：
   设模型 `BF16` 权重总体积 $\Phi = 14.0\text{ GiB}$（含 32 层主体占 $13.1\text{ GiB}$）。即使配置为在 $m = 8$ 个微批次期间缓存已聚合权重（仅在单步内做 1 次前向 `AllGather`、1 次反向 `AllGather` 与 1 次梯度 `ReduceScatter`，共 $3$ 次集合通信），每次集合通信单卡传输 $\frac{d - 1}{d} \Phi$：
   $$
   \begin{aligned}
   C_{\text{ZeRO-3}}^{\min} &= 3 \cdot \frac{d - 1}{d} \Phi &&\text{（2 次 AllGather + 1 次 ReduceScatter）} \\
   &= 3 \times \frac{7}{8} \times 14.0\text{ GiB} &&\text{（代入 d=8, Phi=14.0GiB）} \\
   &\approx 36.75\text{ GiB} &&\text{（若按微批次重聚拢则乘 m=8 达 269.5 GiB）}
   \end{aligned}
   $$
:::

## 小结

回看全文32层贯穿示例的演进脉络，流水线并行的系统设计围绕四条核心因果链展开：

1. **层间切分将高频集合通信转化为低频边界点对点传输**：把模型沿深度切分为 $p$ 个连续阶段后，跨设备通信仅发生在 $p - 1$ 个阶段切分面上，单次只传输形状为 $[b, s, h]$ 的一层边界激活（贯穿示例中单次仅 $32\text{ MiB}$），使流水线并行能够跨出单机 NVLink 域、平稳运行在跨节点网络上。
2. **微批次切分摊薄气泡，而 1F1B 调度锁死峰值激活显存**：将批次拆为 $m$ 个微批次可将气泡时间占比从 $\frac{p - 1}{p}$ 压低至 $\frac{p - 1}{m + p - 1}$；相比需要同时驻留全部 $m$ 份激活的 GPipe（AFAB），1F1B 调度通过「1 次反向立即释放激活 + 1 次新前向」的稳态交替，将阶段 $S_i$ 的峰值在途激活份数锁死在 $p - i \le p$，从而允许通过放大 $m$（$m \ge 4p$）将气泡压至 $10\%$ 以下。
3. **虚拟阶段交错与反向 $B/W$ 解耦进一步突破气泡下限**：当全局批次限制了 $m$ 的上限时，交错式 1F1B（Interleaved 1F1B）将每卡层块切碎为 $v$ 个虚拟阶段，以 $v$ 倍跨阶段通信量换取气泡缩小至 $\frac{p - 1}{v \cdot m + p - 1}$；Zero Bubble 与 DualPipe 则将反向传播拆解为关键路径上的输入梯度算子 $B$ 与非关键路径上的权重梯度算子 $W$，通过延迟 $W$ 回填等待空隙并配合双向流计算-通信重叠，将气泡逼近于零。
4. **首尾异构层均衡决定了稳态木桶上限**：大词表模型中末阶段的输出头（LM Head）与交叉熵损失在计算量与峰值显存上相当于 $2$ 个以上标准 Transformer 层，工程上必须通过扣减首尾阶段层数（如将 `[8, 8, 8, 8]` 调整为 `[8, 9, 9, 6]`）及融合交叉熵算子消除最慢阶段引起的同步等待。

当序列长度进一步从 $4\text{K}$ 扩展到 $128\text{K}$ 甚至 $1\text{M}$ 时，即便在 1F1B 调度下仅驻留 $p$ 份微批次激活，单个微批次（$b = 1$）内部随序列长度增长的注意力激活与键值缓存（KV Cache）也会撑爆单卡显存——这正是下一章**上下文并行**（Context Parallelism, CP）沿序列长度维度继续切分单个样本所要解决的核心矛盾。

## 延伸阅读

- **GPipe 原论文（微批次切分与同步流水线并行奠基之作）**：[GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism (Huang et al., NeurIPS 2019)](https://arxiv.org/abs/1811.06965)
- **Megatron-LM 流水线并行论文（1F1B 与 Interleaved 1F1B 虚拟阶段交错调度）**：[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (Narayanan et al., SC 2021)](https://arxiv.org/abs/2104.04473)
- **Zero Bubble 原论文（反向传播 $B/W$ 算子解耦与零气泡调度）**：[Zero Bubble Pipeline Parallelism (Qi et al., ICLR 2024)](https://arxiv.org/abs/2401.10241)
- **DeepSeek-V3 技术报告（第 3.2.1 节 DualPipe 双向流水线调度与计算-通信重叠）**：[DeepSeek-V3 Technical Report (DeepSeek-AI, 2024)](https://arxiv.org/abs/2412.19437) 与 [DualPipe 官方开源仓库](https://github.com/deepseek-ai/DualPipe)
- **The Ultra-Scale Playbook（流水线并行与 5D 并行交互实战指南）**：[The Ultra-Scale Playbook: Training LLMs on GPU Clusters — Pipeline Parallelism](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)
- **NVIDIA Megatron Core 官方文档（流水线并行与虚拟阶段配置指南）**：[Megatron Core Developer Guide — Parallelism Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)
- **PyTorch 官方文档（原生流水线并行 API `torch.distributed.pipelining`）**：[Pipeline Parallelism — PyTorch Distributed Pipelining Documentation](https://docs.pytorch.org/docs/stable/distributed.pipelining.html)
