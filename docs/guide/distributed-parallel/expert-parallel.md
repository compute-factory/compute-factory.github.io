---
title: 专家并行
description: 把 MoE 的专家摊到多卡，围绕稀疏路由、负载均衡、All-to-All 通信、多维并行组合与推理侧部署展开。
---

# 专家并行

在稠密大语言模型中，模型的总参数量与单次前向传播的浮点运算量（Floating-Point Operations, FLOPs）严格成正比：每个词元（Token）都必须流经全部参数，参数规模翻倍意味着训练与推理的单步算力开销同步翻倍。为了打破参数容量与单步算力的刚性绑定，现代前沿大模型普遍采用稀疏激活的混合专家架构，并在分布式系统中引入**专家并行（Expert Parallelism, EP）**——把同一层内互不耦合的专家子网络拆分到不同加速卡上，按路由结果动态跨卡分发词元。学完本章后，你将能够核算稀疏模型的显存与激活账本，掌握门控路由、负载均衡与无丢弃分组矩阵乘的执行机制，理清双阶段全交换通信的数据搬运过程，并建立 EP 在训练侧与推理侧与其他并行维度协同配合的入门直觉。

为保持上下文连贯，全章统一追踪同一个**64 专家稀疏层基准示例**：设隐藏层维度 $H = 4096$，每个专家采用 SwiGLU 前馈网络结构且中间维度 $D_{\text{ffn}} = 2048$，单层包含 $E_{\text{shared}} = 1$ 个常驻激活的共享专家与 $E = 64$ 个路由专家，每个词元动态激活 Top-$K = 4$ 个路由专家，并分布在专家并行度 $P_{\text{EP}} = 8$ 的多卡进程组上执行（单卡本地微批次词元数 $T = 4096$，计算与通信默认采用 `BF16` 精度，每元素占 $b = 2\text{ Bytes}$）。

## MoE 稀疏激活架构

稠密 Transformer 每一层的前馈网络（Feed-Forward Network, FFN）是一个整体权重块，而稀疏模型将其拆解为数十至数百个独立的专家子网络。这种结构如何实现「百亿级激活参数驱动千亿级总参数容量」，又为何无法仅靠单卡或传统数据并行承载？

### 稀疏门控路由原理

**混合专家模型通过门控路由让每个词元仅激活少数几个专家子网络，从而在成倍扩充模型总参数容量的同时将单词元计算量锁在恒定水平。**

**混合专家模型（Mixture-of-Experts, MoE）**：一种条件计算架构，它将 Transformer 层中的单一稠密 FFN 替换为由一个轻量级**门控网络**（Gating Network / Router）和 $E$ 个独立前馈子网络（即「专家」）组成的稀疏层（来源：[Shazeer et al., 2017](https://arxiv.org/abs/1701.06538)）。如下图所示，在自注意力层（Self-Attention）与残差归一化（Add + Normalize）之后，输入词元不再进入统一的 FFN，而是由 Router 动态打分并分发给选中的专家执行：

![Switch Transformer 中的混合专家（MoE）层与动态门控路由机制](/images/distributed-parallel/expert-parallel/switch-transformer-moe-official.png)
*图 1：Transformer 中的混合专家（MoE）层结构。每个词元经自注意力层后由 Router 独立计算专家概率分布，并路由至得分最高的专家子网络。来源：[Switch Transformers (Fedus et al., 2021)](https://arxiv.org/abs/2101.03961) 与 [Hugging Face — The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)。*

对照图 1 右侧的数据路径，输入词元向量 $x_t \in \mathbb{R}^{H}$ 离开自注意力层后进入路由器（Router），通过门控投影矩阵 $W_g \in \mathbb{R}^{H \times E}$ 计算向 $E$ 个路由专家分发与加权的完整方程如下（部分现代架构将 $\operatorname{Softmax}$ 替换为 $\operatorname{Sigmoid}$）：

$$
\begin{aligned}
p_t &= \operatorname{Softmax}(x_t W_g) \in \mathbb{R}^{E} &&\text{（计算E个专家路由概率）} \\
\mathcal{T}_t &= \operatorname{ArgTopK}(p_t,\, K) &&\text{（截取前K高概率专家索引）} \\
g_{t,i} &= \begin{cases}
p_{t,i}, & K = 1 \\
\dfrac{p_{t,i}}{\sum_{j \in \mathcal{T}_t} p_{t,j}}, & K \ge 2
\end{cases} &&\text{（确定选中专家门控权重）} \\
y_t &= \sum_{j=1}^{E_{\text{shared}}} E_{j}^{\text{shared}}(x_t) + \sum_{i \in \mathcal{T}_t} g_{t,i} \, E_i(x_t) &&\text{（共享与路由专家输出求和）}
\end{aligned} \tag{1}
$$

结合式 (1) 与图 1 右侧，门控路由的执行逻辑分为两点：
- **单专家路由（$K=1$）不重归一化**：在 Google Research 提出的 [Switch Transformers (Fedus et al., 2021)](https://arxiv.org/abs/2101.03961) 中（对应图 1 设定），每个词元仅选 1 个专家。若对单个选中概率做归一化会得到 $g_{t,i} \equiv 1$，直接切断向 $W_g$ 回传的梯度，因此取原始概率 $g_{t,i} = p_{t,i}$（即图中标注的 $p$）。
- **多专家路由（$K \ge 2$）重新归一化**：当同时激活多个专家时，按选中集合 $\mathcal{T}_t$ 内的概率之和归一化得到权重 $g_{t,i}$，确保各专家输出之和的尺度保持稳定。

这种按词元条件激活的机制直接拆开了**总参数量**（Total Parameters）与**激活参数量**（Activated Parameters）的耦合：
- **总参数量决定显存驻留底线**：所有 $E$ 个路由专家的权重都必须加载到集群显存中，总参数量随 $E$ 线性增长。
- **激活参数量决定单词元算力开销**：单个词元仅流经 $E_{\text{shared}} + K$ 个专家，由于 <mark>门控矩阵 $W_g$ 的参数量还不到单个专家的千分之一，单词元前向 FLOPs 仅取决于激活专家数 $E_{\text{shared}} + K$，与总专家数 $E$ 几乎无关</mark>。

::: details 点击展开：贯穿示例的 MoE 单层总参数量、激活参数量与 FLOPs 逐项核算
对前文设定的贯穿示例（$H = 4096$，$D_{\text{ffn}} = 2048$，$E_{\text{shared}} = 1$，$E = 64$，$K = 4$，`BF16` 精度 $b = 2\text{ Bytes}$），单个 SwiGLU 专家包含门控投影 $W_{\text{gate}}$、上投影 $W_{\text{up}} \in \mathbb{R}^{H \times D_{\text{ffn}}}$ 与下投影 $W_{\text{down}} \in \mathbb{R}^{D_{\text{ffn}} \times H}$ 三个矩阵。核算过程如下：

$$
\begin{aligned}
N_{\text{expert}} &= 3 \times H \times D_{\text{ffn}} &&\text{（单专家三矩阵参数）} \\
&= 3 \times 4096 \times 2048 &&\text{（代入维度参数）} \\
&= 25{,}165{,}824 &&\text{（单专家精确参数量）} \\
&\approx 25.17\text{ M} &&\text{（约合两千五百万参数）}
\end{aligned}
$$

在此基础上，单层 MoE 模块的总参数量 $N_{\text{total}}$（含 $1$ 个共享专家、$64$ 个路由专家及门控矩阵 $W_g \in \mathbb{R}^{4096 \times 64}$）与单词元激活参数量 $N_{\text{active}}$ 分别为：

$$
\begin{aligned}
N_{\text{total}} &= (E_{\text{shared}} + E) \times N_{\text{expert}} + H \times E &&\text{（全部专家加门控权重）} \\
&= 65 \times 25{,}165{,}824 + 262{,}144 &&\text{（代入65个专家与门控）} \\
&= 1{,}636{,}040{,}704 &&\text{（单层总参数精确值）} \\
&\approx 1.64\text{ B} &&\text{（单层总规模约16.4亿）}
\end{aligned}
$$

$$
\begin{aligned}
N_{\text{active}} &= (E_{\text{shared}} + K) \times N_{\text{expert}} + H \times E &&\text{（单Token激活参数构成）} \\
&= 5 \times 25{,}165{,}824 + 262{,}144 &&\text{（1个共享加4个路由专家）} \\
&= 126{,}091{,}264 &&\text{（单Token激活精确值）} \\
&\approx 126.09\text{ M} &&\text{（仅激活约7.7\%的参数）}
\end{aligned}
$$

按每次乘累加记 $2\text{ FLOPs}$ 折算，单个词元穿过该 MoE 层仅需 $2 \times N_{\text{active}} \approx 252.18\text{ MFLOPs}$ 计算量，与一个中间维度为 $5 \times 2048 = 10240$ 的常规稠密 FFN 完全相当，但模型实际拥有的知识存储容量却扩大到了后者的 $13$ 倍。
:::

### 典型专家粒度演进

**工业界 MoE 架构已从早期「少量粗粒度大专家」全面转向「海量细粒度小专家配合常驻共享专家」，通过拉高组合自由度消除知识冗余。**

围绕专家粒度（$D_{\text{ffn}}$ 与稠密基线中间维度的比值）以及是否剥离通用特征，主流开源 MoE 模型演化出两代典型形态：

#### 粗粒度路由专家（Mixtral 模式）

以 Mixtral 8x7B 为代表的早期架构采用**粗粒度专家设计**：每一层仅设置 $E = 8$ 个路由专家，每个专家的中间维度 $D_{\text{ffn}} = 14336$ 与单个 7B 稠密模型的 FFN 完全等大，每次路由选取 Top-$K = 2$ 个专家。这种设计实现简单、单专家矩阵规模大，但也存在两项上限：一是 $8$ 选 $2$ 仅有 $\binom{8}{2} = 28$ 种专家组合，特征专门化程度有限。二是为了保证不同路由路径都能处理基础语法与通用常识，多个大专家被迫在各自权重中重复存储共性知识。

#### 细粒度共享专家架构（DeepSeek-V3 / Qwen3 模式）

为解决粗粒度专家的知识冗余与组合受限，DeepSeek-V2/V3 与 Qwen3-MoE 引入了**细粒度专家拆分**（Fine-Grained Experts）与**共享专家隔离（Shared Expert Isolation）**（来源：[DeepSeek-V3 Technical Report, 2024](https://arxiv.org/abs/2412.19437)）：
1. **细粒度拆分提高组合容量**：将单个大专家的中间维度缩小为原来的 $1/m$（例如从 $14336$ 缩减至 $2048$），同时将总专家数 $E$ 同步放大 $m$ 倍至 $64$ 甚至 $256$ 个，并将激活数 $K$ 提高到 $4 \sim 8$。在激活参数量不变的前提下，$64$ 选 $4$ 的组合数跃升至 $\binom{64}{4} = 635{,}376$ 种（$256$ 选 $8$ 更超过 $4 \times 10^{14}$ 种），使长尾（出现频率低但细分种类繁多的冷门垂直知识）专业领域特征得以精确解耦。
2. **共享专家剥离共性底座**：单独划出 $1 \sim 2$ 个常驻激活的共享专家处理所有词元共有的高频语法与通用模式，让其余路由专家无需重复学习公共特征，专注沉淀垂直领域知识。

| 架构维度 | 稠密基线（Dense FFN） | 粗粒度 MoE（Mixtral 8x7B） | 细粒度 + 共享专家（贯穿示例） | 超大规模细粒度（DeepSeek-V3） |
| :--- | ---: | ---: | ---: | ---: |
| 隐藏层维度 $H$ | $4096$ | $4096$ | $4096$ | $7168$ |
| 单专家中间维度 $D_{\text{ffn}}$ | $10240$ | $14336$ | $2048$ | $2048$ |
| 共享专家数 $E_{\text{shared}}$ | $0$ | $0$ | $1$ | $1$ |
| 路由专家总数 $E$ | $1$ | $8$ | $64$ | $256$ |
| 单词元激活路由专家数 $K$ | $1$ | $2$ | $4$ | $8$ |
| 路由组合空间 $\binom{E}{K}$ | $1$ | $28$ | $635{,}376$ | $4.09 \times 10^{14}$ |
| 激活参数占该层总参数比例 | $100.0\%$ | $25.0\%$ | $7.7\%$ | $3.5\%$ |

对比上表右两列，细粒度 MoE 将单层激活率压低至 $3.5\% \sim 7.7\%$，在极小单步算力下撬动了数十倍的参数容量。

### 静态显存墙切分边界

**稀疏激活只能削减计算量，却不能减少驻留显存的静态权重与优化器状态；专家并行按专家编号做整块跨卡驻留，是从根源上化解 MoE 静态显存墙的专用切分维度。**

在分布式系统视角下，MoE 的核心矛盾在于**计算是稀疏的，但显存占用是稠密的**。以贯穿示例为例，即便单个词元只激活 $5$ 个专家，单层全部 $65$ 个专家的权重（约 $1.64\text{ B}$ 参数）在训练时仍需在显存中维护 `BF16` 权重（$2\text{ B}$）、`BF16` 梯度（$2\text{ B}$）以及混合精度 AdamW 的 `FP32` 主权重、一阶动量与二阶动量（$4 + 4 + 4 = 12\text{ B}$），合计每参数消耗 $16\text{ Bytes}$ 静态显存。若一个 $32$ 层模型每层均采用该配置，仅 MoE 专家层的静态状态就高达 $32 \times 1.64 \times 10^9 \times 16\text{ B} \approx 839.68\text{ GB}$，远超单张 80 GB 加速卡的物理容量上限。

如果直接套用张量并行（Tensor Parallelism, TP）把每个细粒度专家的权重矩阵再按列和行切开，当 $D_{\text{ffn}} = 2048$ 被 8 路 TP 切分后，单卡分到的局部矩阵中间维度仅剩 $256$，不仅导致矩阵乘法算术强度骤降、无法跑满 Tensor Core，还会在每一层强制引入高昂的全归约通信。为此，GShard 提出了**专家并行（Expert Parallelism, EP）**（来源：[Lepikhin et al., 2020 — GShard](https://arxiv.org/abs/2006.16668)）：

1. **按专家个体整块切分，不拆单专家矩阵**：设专家并行组包含 $P_{\text{EP}}$ 张加速卡（满足 $E \bmod P_{\text{EP}} = 0$），系统将 $E$ 个路由专家均匀分配到各卡上，第 $r$ 号卡（$r \in \{0, 1, \dots, P_{\text{EP}}-1\}$）完整持有编号为 $r \cdot \frac{E}{P_{\text{EP}}}$ 至 $(r+1)\cdot \frac{E}{P_{\text{EP}}} - 1$ 的 $\frac{E}{P_{\text{EP}}}$ 个路由专家。
2. **静态显存随 $P_{\text{EP}}$ 严格线性摊薄**：开启 $P_{\text{EP}} = 8$ 后，每张卡仅需驻留 $\frac{64}{8} = 8$ 个路由专家（外加复制到各卡或由数据并行分片的 $1$ 个共享专家），<mark>单卡路由专家的权重、梯度与优化器状态显存直接降至原来的 $1 / P_{\text{EP}}$，且每个专家的内部矩阵保持完整维度 $H \times D_{\text{ffn}}$，无需在专家计算内部插入张量并行同步</mark>。

## 动态路由均衡机制

将专家拆分到不同加速卡后，各卡的计算负载完全由门控网络实时生成的路由分布决定。如果大量词元在某一时刻集中涌向少数「热点专家」，系统不仅会遭遇严重的木桶等待与单卡激活显存爆炸，还会在训练过程中陷入专家坍缩。系统如何在损失层与算子层化解动态路由的负载偏斜？

### 负载偏斜原理

**动态路由天然产生长尾偏斜，导致不同加速卡接收的词元数参差不齐；静态容量因子虽然能为单专家锁定显存与耗时上限，却不可避免地触发词元丢弃或零填充浪费。**

在理想均匀分布下，若单次进入 MoE 层的总词元数为 $T_{\text{pool}}$，每个词元选取 Top-$K$ 个路由专家，则全局共产生 $T_{\text{pool}} \cdot K$ 次专家调用，平均每个专家应当分担 $\frac{T_{\text{pool}} \cdot K}{E}$ 个词元。然而在真实训练与推理中，门控网络遵循「富者愈富」的正反馈循环：初期偶然获得较大梯度的专家更容易在后续步骤拿到高亲和度得分，导致少数几个热点专家承接了数倍于均值的词元，而其余冷门专家几乎闲置。这种不均衡在系统层面直接造成三重冲击：
- **短板同步等待（Straggler Effect）**：专家并行组必须在层末完成集合通信同步，整层的执行耗时取决于接收到最多词元的那张热点加速卡。
- **动态激活显存峰值失控**：热点加速卡需要为涌入的超额词元分配数倍于均值的中间激活缓冲区，极易引发单卡显存溢出（Out-Of-Memory, OOM）。
- **静态计算图编译受阻**：各专家接收的词元数 $m_i$ 随每个批次动态波动（即产生变长张量 Ragged Tensor），难以直接塞入要求形状对齐的批量矩阵乘法（Batched GEMM）或 XLA 静态编译图。

为了给单专家计算量和显存占用戴上硬上限，GShard 与 Switch Transformer 早期引入了**容量因子（Capacity Factor, CF）**：

> **容量因子（Capacity Factor, CF）**：用于调节单个专家在单次前向中最多可接收词元数量的超参数倍率，将单专家的最大词元容量 $C$ 限制为理想平均负载的 $\text{CF}$ 倍（来源：[Fedus et al., 2021 — Switch Transformers](https://arxiv.org/abs/2101.03961)）。

用公式表示，在词元池规模为 $T_{\text{pool}}$、激活度为 $K$、路由专家总数为 $E$ 的组内，单个专家的**专家容量（Expert Capacity）** $C$ 定义为：

$$
C = \left\lceil \text{CF} \times \frac{T_{\text{pool}} \cdot K}{E} \right\rceil \tag{2}
$$

基于静态容量 $C$，早期固定形状（Static-Shape）框架将所有专家的输入张量统一规整为固定维度 $[E, C, H]$，并对偏离 $C$ 的两类专家分别执行截断与补齐：
1. **词元丢弃（Token Dropping）**：当路由到专家 $i$ 的实际词元数 $m_i > C$ 时，超出容量上限的 $m_i - C$ 个词元会被直接丢弃（跳过该专家前馈计算，仅通过残差连接传递至下一层）。
2. **空白填充（Token Padding）**：当 $m_i < C$ 时，框架在输入张量末尾补入 $C - m_i$ 行全零向量以凑齐矩阵高度 $C$，导致 Tensor Core 被迫在全零行上空耗无效算力。

在贯穿示例中，若按单卡本地词元池 $T_{\text{pool}} = 4096$、$K = 4$、$E = 64$ 核算，理想均分下每个专家处理 $\frac{4096 \times 4}{64} = 256$ 个词元。若取 $\text{CF} = 1.25$，则单专家容量上限 $C = \lceil 1.25 \times 256 \rceil = 320$：任何涌向同一专家的第 $321$ 个及后续词元都会被丢弃，而只收到 $100$ 个词元的冷门专家则会白白执行 $220$ 行零填充乘法。

### 典型负载均衡方案

**现代 MoE 训练通过「辅助均衡损失」或「无损动态偏置」在算法侧引导路由均匀，并在算子侧用「无丢弃分组矩阵乘（Dropless Grouped GEMM）」彻底消除固定容量带来的丢弃与填充浪费。**

为了同时解决路由坍缩与固定容量的算力浪费，工程实现从路由正则化与底层算子两个层面进行了迭代：

#### 辅助均衡损失（Auxiliary Loss）

为了用梯度惩罚抑制门控网络把词元集中推向少数专家，GShard 与 Switch Transformer 在语言建模主损失之外附加了**辅助负载均衡损失（Auxiliary Load Balancing Loss）**（来源：[Fedus et al., 2021](https://arxiv.org/abs/2101.03961)）：

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i \tag{3}
$$

式 (3) 中各项含义与梯度机制如下：
- $f_i = \frac{1}{T \cdot K}\sum_{t=1}^{T} \mathbb{I}(i \in \mathcal{T}_t)$：当前批次 $T$ 个词元中实际分配给专家 $i$ 的词元占比（满足 $\sum_{i=1}^{E} f_i = 1$）。由于指示函数 $\mathbb{I}(\cdot)$ 离散不可微，反向传播时 $f_i$ 视作常数权重。
- $P_i = \frac{1}{T}\sum_{t=1}^{T} p_{t,i}$：当前批次所有词元在专家 $i$ 上的平均 Softmax 路由概率（连续可微，承担梯度回传）。
- $\alpha$：损失平衡系数（在 Megatron-Core 中通过 `--moe-router-load-balancing-type aux_loss` 与 `--moe-aux-loss-coeff` 配置，通常取 $10^{-2} \sim 10^{-3}$）。

对 $P_i$ 求偏导可得 $\frac{\partial \mathcal{L}_{\text{aux}}}{\partial P_i} = \alpha E f_i$：<mark>某个专家实收词元占比 $f_i$ 越大，反向传播施加在其路由概率 $P_i$ 上的梯度惩罚系数就越高，迫使优化器压低过载专家的打分</mark>。当且仅当所有专家严格均摊负载（$f_i = P_i = \frac{1}{E}$）时，$\mathcal{L}_{\text{aux}}$ 达到理论最小值 $\alpha$。

::: details 点击展开：辅助均衡损失具体数值算例（过载惩罚对比）
设 $E = 4$ 个专家、当前批次共 $T = 100$ 个词元、Top-1 路由（$K = 1$），平衡系数 $\alpha = 0.01$（则系数乘积 $\alpha \cdot E = 0.04$）。对比两种路由状态：

1. **状态 A（热点严重偏斜）**：专家 $E_0$ 独占 $70$ 个词元，$E_1, E_2, E_3$ 各分得 $10$ 个词元，即实收占比 $f = [0.70, 0.10, 0.10, 0.10]$，对应平均路由概率为 $P = [0.64, 0.12, 0.12, 0.12]$。代入式 (3) 计算总辅助损失：

$$
\begin{aligned}
\mathcal{L}_{\text{aux}}^{(A)} &= 0.04 \times (0.70 \times 0.64 + 3 \times 0.10 \times 0.12) &&\text{（代入偏斜态f与P）} \\
&= 0.04 \times (0.448 + 0.036) &&\text{（分别计算热点与冷门项）} \\
&= 0.01936 &&\text{（偏斜态辅助损失）}
\end{aligned}
$$

此时反向梯度对各专家平均概率 $P_i$ 的下压力度分别为：

$$
\begin{aligned}
\frac{\partial \mathcal{L}_{\text{aux}}^{(A)}}{\partial P_0} &= 0.04 \times 0.70 &&\text{（热点专家E0梯度权重）} \\
&= 0.028 &&\text{（受强力向下惩罚）} \\
\frac{\partial \mathcal{L}_{\text{aux}}^{(A)}}{\partial P_1} &= 0.04 \times 0.10 &&\text{（冷门专家E1梯度权重）} \\
&= 0.004 &&\text{（仅为E0惩罚力度的1/7）}
\end{aligned}
$$

优化器为了最小化 $\mathcal{L}_{\text{aux}}$，会以 **7 倍于冷门专家的梯度力度**猛压 $E_0$ 的路由打分；在 Softmax 概率总和恒为 $1$ 的约束下，$P_0$ 下降的同时自然抬升了 $P_1, P_2, P_3$，将词元重新分流出去。

2. **状态 B（完全均衡）**：四位专家各分得 $25$ 个词元，即 $f = P = [0.25, 0.25, 0.25, 0.25]$。代入式 (3) 核算：

$$
\begin{aligned}
\mathcal{L}_{\text{aux}}^{(B)} &= 0.04 \times \bigl(4 \times 0.25 \times 0.25\bigr) &&\text{（代入完全均匀分布）} \\
&= 0.04 \times 0.25 &&\text{（四个专家项求和）} \\
&= 0.0100 &&\text{（达到理论下界α）}
\end{aligned}
$$

此时 $\mathcal{L}_{\text{aux}}$ 较偏斜态下降近一半，且四个专家的梯度权重均为 $0.04 \times 0.25 = 0.010$，各专家受力完全一致，不再推动路由分布偏转。
:::

#### 无辅助损失动态偏置（Aux-Loss-Free Bias）

辅助损失把负载均衡梯度直接叠加到语言建模主损失上：平衡系数 $\alpha$ 过大会干扰语义收敛，过小则压不住热点过载。为此，DeepSeek-V3 提出了**无辅助损失负载均衡策略（Auxiliary-Loss-Free Load Balancing）**（来源：[DeepSeek-V3 Technical Report, 2024](https://arxiv.org/abs/2412.19437)），为每个专家维护一个不参与梯度反向传播的动态偏置 $b_i$，并按以下三式执行解耦路由与步末更新：

$$
\begin{aligned}
\mathcal{T}_t &= \operatorname{ArgTopK}\bigl(\{s_{t,i} + b_i\}_{i=1}^{E},\, K\bigr) &&\text{（选专家时叠加动态偏置）} \\
g_{t,i} &= \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} &&\text{（门控加权仅用原始得分）} \\
b_i &\leftarrow b_i + \gamma \cdot \operatorname{sign}(\bar{m} - m_i) &&\text{（步末按负载差符号调偏置）}
\end{aligned} \tag{4}
$$

式 (4) 将**专家选取**与**门控加权**彻底解耦：
- **选取阶段用 $s_{t,i} + b_i$ 排序**：仅在决定词元 $x_t$ 进入哪 $K$ 个专家时叠加动态偏置 $b_i$（其中 $s_{t,i} = \text{Sigmoid}(x_t W_{g,i})$ 为原始亲和度得分）。
- **加权阶段回归原始得分 $s_{t,i}$**：进入式 (1) 计算最终输出的门控权重 $g_{t,i}$ 完全剔除偏置 $b_i$，确保主模型前向与反向计算图不受任何辅助项污染。
- **步末按负载偏差微调 $b_i$**：统计当前训练步各专家实收词元数 $m_i$ 与全局均值 $\bar{m} = \frac{1}{E}\sum_{i=1}^E m_i$，以步长 $\gamma$（Megatron-Core 参数 `--moe-router-bias-update-rate`，典型值 $10^{-3}$）更新偏置——若专家过载（$m_i > \bar{m}$），则 $\operatorname{sign}(\bar{m} - m_i) = -1$，下调 $b_i$ 以降低下步选中概率；若欠载（$m_i < \bar{m}$），则上调 $b_i$ 以吸引更多词元。

::: details 点击展开：无辅助损失动态偏置具体数值算例与算法 1 伪代码
**一、具体两步调偏算例**

设 $E = 4$ 个专家、Top-1 路由（$K = 1$）、批次目标均值 $\bar{m} = 25$，偏置更新步长 $\gamma = 0.05$，初始偏置 $b^{(0)} = [0,\, 0,\, 0,\, 0]$。观察一个原始 Sigmoid 亲和度得分为 $s_t = [0.62,\, 0.59,\, 0.30,\, 0.25]$ 的词元 $x_t$ 在连续两步中的路由变化：

1. **第 1 步（热点产生）**：由于 $b^{(0)} = 0$，排序得分等于原始得分，词元 $x_t$ 被分给最高分专家 $E_0$（$0.62 > 0.59$）。该步结束时统计全批次实收负载，发现 $E_0$ 严重过载（$m_0 = 40 > 25$），$E_1$ 欠载（$m_1 = 15 < 25$），$E_2, E_3$ 恰好均衡（$m_2 = m_3 = 25$）。
2. **步末偏置更新**：代入式 (4) 第三行分别更新四个专家的偏置：

$$
\begin{aligned}
b_0^{(1)} &= 0 + 0.05 \times \operatorname{sign}(25 - 40) &&\text{（E0过载，符号为-1）} \\
&= -0.05 &&\text{（下调E0排序门槛）} \\
b_1^{(1)} &= 0 + 0.05 \times \operatorname{sign}(25 - 15) &&\text{（E1欠载，符号为+1）} \\
&= +0.05 &&\text{（抬高E1排序优先权）}
\end{aligned}
$$

均衡专家 $E_2, E_3$ 偏置保持 $0$，更新后的偏置向量为 $b^{(1)} = [-0.05,\, +0.05,\, 0,\, 0]$。

3. **第 2 步（边界词元自动分流且零梯度污染）**：当相同特征词元（原始得分仍为 $s_t = [0.62,\, 0.59,\, 0.30,\, 0.25]$）再次到来时，排序用的修正得分变为：

$$
\begin{aligned}
\tilde{s}_{t,0} &= 0.62 + (-0.05) &&\text{（E0加上负偏置）} \\
&= 0.57 &&\text{（排序分回落）} \\
\tilde{s}_{t,1} &= 0.59 + 0.05 &&\text{（E1加上正偏置）} \\
&= 0.64 &&\text{（排序分反超E0）}
\end{aligned}
$$

词元 $x_t$ 随即自动改道进入欠载专家 $E_1$，从而削平了 $E_0$ 的负载峰值；同时对 $E_1$ 输出进行加权时，仍仅使用原始亲和度 $s_{t,1} = 0.59$ 而非 $0.64$，语言建模主损失的梯度未掺入任何辅助惩罚项。

**二、完整算法流程**

> **算法 1：无辅助损失动态偏置路由与单步更新**（来源：[DeepSeek-V3 Technical Report, 2024](https://arxiv.org/abs/2412.19437)）
> - **输入**：当前步输入隐状态批次 $X = \{x_1, \dots, x_T\} \in \mathbb{R}^{T \times H}$，门控权重 $W_g \in \mathbb{R}^{H \times E}$，专家动态偏置向量 $b \in \mathbb{R}^{E}$，偏置更新步长 $\gamma$，激活专家数 $K$
> - **输出**：本层路由输出批次 $Y = \{y_1, \dots, y_T\}$ 与更新后的偏置向量 $b$
>
> 1. **for** 每个词元 $t \in \{1, \dots, T\}$ **in parallel do**
> 2. &emsp;计算原始亲和度得分：$s_{t,i} \leftarrow \text{Sigmoid}(x_t W_{g,i})$，其中 $i \in \{1, \dots, E\}$
> 3. &emsp;叠加动态偏置用于排序：$\tilde{s}_{t,i} \leftarrow s_{t,i} + b_i$
> 4. &emsp;按修正得分选取前 $K$ 个专家：$\mathcal{T}_t \leftarrow \text{ArgTopK}(\{\tilde{s}_{t,1}, \dots, \tilde{s}_{t,E}\}, K)$
> 5. &emsp;用**原始得分** $s_{t,i}$ 计算归一化门控权重：$g_{t,i} \leftarrow \dfrac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}}$，其中 $i \in \mathcal{T}_t$
> 6. &emsp;聚合激活专家输出：$y_t \leftarrow \sum_{j=1}^{E_{\text{shared}}} E_j^{\text{shared}}(x_t) + \sum_{i \in \mathcal{T}_t} g_{t,i} \, E_i(x_t)$
> 7. **end for**
> 8. 跨全局批次归约统计各专家在本步接收的总词元数 $m_i$ 与全局均值 $\bar{m} = \dfrac{1}{E}\sum_{i=1}^E m_i$
> 9. **for** 每个专家 $i \in \{1, \dots, E\}$ **do**
> 10. &emsp;**if** $m_i > \bar{m}$ **then** $b_i \leftarrow b_i - \gamma$ &emsp;（该专家过载，下调偏置以减少下步选中率）
> 11. &emsp;**else if** $m_i < \bar{m}$ **then** $b_i \leftarrow b_i + \gamma$ &emsp;（该专家欠载，上调偏置以增加下步选中率）
> 12. **end for**
> 13. **return** $Y, b$
:::

#### 无丢弃分组矩阵乘（Dropless Grouped GEMM）

有了算法侧的负载均衡保证后，算子侧即可抛弃「静态容量截断 + 零填充」的粗放做法，改用 MegaBlocks 提出的**无丢弃混合专家**（Dropless MoE, dMoE）与**分组矩阵乘**（Grouped GEMM）机制（来源：[Gale et al., 2022 — MegaBlocks](https://arxiv.org/abs/2211.15841) 与 [NVIDIA Megatron-Core MoE Guide](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core/transformer/moe)）：
1. **词元重排（Token Permutation）**：根据路由表将归属同一专家的词元在显存中聚集排列为一段连续缓冲区。假设本地驻留的 $\frac{E}{P_{\text{EP}}}$ 个专家分别收到 $m_0, m_1, \dots$ 个词元，重排后的大张量总行数为 $\sum m_i$，并生成记录各专家起止行偏移量的元数据数组 `tokens_per_expert`。
2. **变长分组矩阵乘（Grouped GEMM）**：调用 CUTLASS 或 Transformer Engine 的 `TEGroupedMLP` 内核（在 Megatron-Core 中通过 `--moe-grouped-gemm` 默认启用），在**单次 Kernel Launch** 中并发执行多组行数 $m_i$ 各不相同的矩阵乘法 $[m_i, H] \times [H, D_{\text{ffn}}]$。<mark>Grouped GEMM 既无需丢弃任何超出阈值的词元（Dropless），也无需为冷门专家填补零行（Zero-Padding Free），同时把数十次碎小的逐专家串行启动（`SequentialMLP`）合并为一次高占用率的算子调用</mark>。
3. **逆重排与归并（Unpermutation）**：专家计算完成后，按重排时记录的逆索引将输出张量恢复为原始词元顺序，并乘上门控权重累加（现代实现常将门控概率乘法融合进 GroupedMLP 的激活函数或 Unpermute 融合算子 `--moe-permute-fusion` 中以节省显存带宽）。

### 路由数值精度边界

**门控网络在高专家数下必须保持 FP32 计算精度以防舍入失真；当突发输入分布突破静态权重布局时，需结合运行时虚拟专家复制或弹性容量缓冲兜底。**

在工程落地中，路由与均衡机制存在两条不可忽视的硬件与数值边界：
- **门控计算必须锁定 FP32 精度**：当路由专家总数 $E$ 达到 $64 \sim 256$ 且使用混合精度训练时，Router 的线性投影与 Softmax/Sigmoid 归一化必须显式配置为 `FP32`（例如在 Megatron-Core 中设置 `--moe-router-dtype fp32`）。若直接使用 `BF16` 计算路由分数，尾数位仅 7 比特的 `BF16` 会在 Top-$K$ 边界附近产生严重的数值并列（Tie-Breaking 抖动）以及加权求和时的累加精度损失，进而引发训练中后期的梯度尖峰（Loss Spike）。
- **无丢弃模式下的极端偏斜防护**：无丢弃（Dropless）模式虽然保证了算法零信息损失，但在训练极早期（偏置 $b_i$ 尚未收敛）或输入包含大段重复填充符时，仍会出现瞬时单卡词元聚集。为防止瞬时 OOM，生产配置一方面会在 CUDA 图预热与掩码阶段显式传入 `padding_mask` 跳过无效填充词元路由，另一方面可在高带宽 NVLink 域内启用**虚拟专家负载均衡（Virtual-Expert Load Balancing，如 MoonEP / HybridEP）**——在运行时利用对称显存将过载热点专家的权重临时预取复制到空闲卡的虚拟槽位上协同计算，反向阶段再将副本梯度归约回原主卡，在不改变任何路由逻辑的前提下从物理执行层面削平瞬时热点。

## All-to-All 集合通信

当 $E$ 个专家被专家并行（EP）拆分到 $P_{\text{EP}}$ 张加速卡后，每张卡的本地输入批次中都会包含大量「目标专家驻留在其他卡上」的词元。系统必须在前向与反向传播中穿插跨卡数据交换——这种通信具有怎样的张量搬运规律，又为何成为决定 MoE 集群组网形态的头号瓶颈？

### 双重 All-to-All 数据流原理

**专家并行在单层前向传播中必须执行两次对称的全交换（All-to-All）集合通信：第一次将词元隐状态按目标专家分发至对应加速卡，第二次将专家计算结果按原路径返还至源加速卡。**

**全交换通信（All-to-All, A2A）**：一种多对多集合通信原语，进程组内的每个逻辑进程编号 **Rank** $r$ 将本地发送缓冲区切分为 $P_{\text{EP}}$ 个分块，其中第 $j$ 个分块定向发送给 Rank $j$，同时从其余每个 Rank 接收发往本卡的第 $r$ 个分块（来源：[NVIDIA NCCL Collectives Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html#alltoall)）。在标准一卡一进程的分布式配置中，进程编号 `Rank r` 与物理加速卡 `GPU r` 一一对应（如 `Rank 0` 即 `GPU 0`）；为行文统一，下文正文、公式与图 2 统一用 `GPU r`（算例中简记 `G0`、`G1`）指代进程组内的第 $r$ 张加速卡。

标准等长 `AllToAll` 要求任意两张卡之间收发完全相同的字节数；而 EP 路由下每张卡发往不同卡的词元数各不相同，因此数据交换需要调用**变长全交换（Variable-Size All-to-All, `AllToAllV`，对应 PyTorch `dist.all_to_all_single`）**。$\mathrm{AllToAllV}(S^{(r)}, c^{(r)}, d^{(r)})$ 在 `GPU r` 上严格按两步运作：
1. **发送端按 $c^{(r)}$ 切分外发**：把连续发送缓冲 $S^{(r)}$ 依次切为 $P_{\text{EP}}$ 段 $[S^{(r)}_{\to 0};\, S^{(r)}_{\to 1};\, \dots;\, S^{(r)}_{\to P_{\text{EP}}-1}]$（第 $j$ 段占 $c_{r \to j}$ 行），并将第 $j$ 段发往 `GPU j`。
2. **接收端按 $d^{(r)}$ 顺序拼接**：从每个源卡 `GPU s`（$s \in \{0, \dots, P_{\text{EP}}-1\}$）接收对方发给本卡的行段 $S^{(s)}_{\to r}$（长度恰好为 $d^{(r)}_s = c_{s \to r}$），按卡号 $s$ 从小到大拼成接收缓冲 $U^{(r)} = [S^{(0)}_{\to r};\, S^{(1)}_{\to r};\, \dots;\, S^{(P_{\text{EP}}-1)}_{\to r}]$。

先统一定义单层 EP 前向计算与通信涉及的张量与计数符号：

| 符号 | 维度 / 取值 | 含义 |
| :--- | :--- | :--- |
| $P_{\text{EP}},\, E_{\text{loc}}$ | $E_{\text{loc}} = E / P_{\text{EP}}$ | EP 组卡数与每卡连续驻留的本地专家数（`GPU j` 持有专家 $jE_{\text{loc}}$ 至 $(j+1)E_{\text{loc}}-1$） |
| $X^{(r)},\, \mathcal{T}^{(r)}$ | $X^{(r)} \in \mathbb{R}^{T \times H}$ | `GPU r` 的本地输入隐状态矩阵（每行 1 个词元向量）与路由索引表（每词元取 Top-$K$） |
| $S^{(r)}$ | $\mathbb{R}^{(T \cdot K) \times H}$ | 将 $X^{(r)}$ 按选中专家数复制 $K$ 份并按目标专家升序重排（Permute）后的发送缓冲矩阵 |
| $N^{(r)},\, \tilde{N}^{(r)}$ | $\mathbb{Z}^{P_{\text{EP}} \times E_{\text{loc}}}$ | `GPU r` 的发送计数表（第 $j$ 行记录发往 `GPU j` 各专家的行数）与元数据通信后得到的接收计数表（第 $s$ 行来自 `GPU s`） |
| $c^{(r)},\, d^{(r)}$ | $\mathbb{Z}^{P_{\text{EP}}}$ | `GPU r` 发往各卡的总行数切分 `input_splits` 与从各卡接收的总行数切分 `output_splits` |
| $M^{(r)},\, U^{(r)}$ | $U^{(r)} \in \mathbb{R}^{M^{(r)} \times H}$ | `GPU r` 待接收总行数与 `AllToAllV` 拼装后的接收缓冲区 |
| $V^{(r)},\, R^{(r)}$ | $V^{(r)} \in \mathbb{R}^{M^{(r)} \times H}$ | 本地专家算完后写回的中间输出矩阵与 Combine 退回源卡后的结果矩阵（$\in \mathbb{R}^{(T\cdot K)\times H}$） |

::: details 点击展开：注释——Permute（词元重排）与 Unpermute（逆重排）的底层显存操作
为什么不能直接把输入张量 $X^{(r)}$ 送入集合通信，而必须先做一次 **Permute（词元重排）**？原因有两条：一是当 $K \ge 2$ 时，同一个词元会命中多个不同专家，需要被复制为 $K$ 份送往不同卡；二是网络通信库（NCCL）与分组矩阵乘（Grouped GEMM）要求发往同一张卡、或送入同一个专家的所有词元向量**在显存地址上连续存放**。

1. **Permute 做了什么（复制 + 按专家 ID 重排）**：
   - 先把每条路由请求展平为长度为 $T \cdot K$ 的专家编号数组 `flat_experts`，以及对应的原始词元行号数组 `token_ids`。
   - 对 `flat_experts` 按升序排序，得到置换索引 `perm = argsort(flat_experts)`。由于各卡持有的专家编号天然连续递增（`GPU 0` 持有 $0 \sim E_{\text{loc}}-1$，`GPU 1` 持有 $E_{\text{loc}} \sim 2E_{\text{loc}}-1$），按专家号排序就自动完成了「先按目标 GPU 聚拢、单卡内部再按专家号聚拢」。
   - 按 $S^{(r)} = X^{(r)}[\texttt{token\_ids}[\texttt{perm}]]$ 索引拷贝，瞬间生成行连续的发送缓冲矩阵 $S^{(r)} \in \mathbb{R}^{(T\cdot K)\times H}$，同时把 `perm` 与 `token_ids` 暂存下来供末尾还原使用。
2. **Unpermute 做了什么（门控加权 + 按原行号归并）**：
   - Combine 通信取回专家计算结果 $R^{(r)} \in \mathbb{R}^{(T\cdot K)\times H}$ 后，行顺序仍对应排序后的 `perm`。
   - 系统先为每行乘上其对应的门控权重 $g^{(r)}$，再依据之前保存的 `token_ids[perm]` 执行 `index_add_` 归并累加，把同一原始词元的 $K$ 条专家输出相加写回原位，恢复形状 $[T, H]$。
:::

基于上述符号，单层 EP 前向传播严格按以下五步依次执行：

1. **本地路由与 Permute 连续打包**：按目标专家编号复制并重排隐状态构成发送矩阵 $S^{(r)}$，并对计数矩阵 $N^{(r)}$ 按行求和得到发送切分向量 $c^{(r)}$：

$$
\begin{aligned}
S^{(r)} &= \operatorname{Permute}\!\left(X^{(r)},\, \mathcal{T}^{(r)}\right) \in \mathbb{R}^{(T \cdot K) \times H} &&\text{（按目标专家升序连续打包）} \\
c_{r \to j} &= \sum_{e=0}^{E_{\text{loc}}-1} N^{(r)}_{j,e} &&\text{（第j行求和得发往GPU j行数）} \\
c^{(r)} &= \bigl[c_{r \to 0},\, c_{r \to 1},\, \dots,\, c_{r \to P_{\text{EP}}-1}\bigr] &&\text{（构造Dispatch发送切分）}
\end{aligned}
$$

2. **等长元数据 All-to-All（计数矩阵按行跨卡转置）**：由于路由动态变化，`GPU r` 事先未知其他卡会发来多少行。各卡对固定形状矩阵 $N^{(r)}$ 调用等长 `AllToAll`，将 $N^{(r)}$ 的第 $j$ 行（长度固定为 $E_{\text{loc}}$）发给 `GPU j`，从而收齐所有源卡发向本卡的计数行组成 $\tilde{N}^{(r)}$：

$$
\begin{aligned}
\tilde{N}^{(r)} &= \operatorname{AllToAll}\!\left(N^{(r)}\right) \in \mathbb{Z}^{P_{\text{EP}} \times E_{\text{loc}}} &&\text{（第s行即GPU s发往本卡计数）} \\
d^{(r)}_{s} &= \sum_{e=0}^{E_{\text{loc}}-1} \tilde{N}^{(r)}_{s,e} = c_{s \to r} &&\text{（对第s行求和得接收切分）} \\
M^{(r)} &= \sum_{s=0}^{P_{\text{EP}}-1} d^{(r)}_{s} &&\text{（算出接收总行数并分配显存）}
\end{aligned}
$$

3. **变长数据 All-to-All Dispatch**：调用 `AllToAllV`，将 $S^{(r)}$ 按 $c^{(r)}$ 切段后发往对应目标卡，并按 $d^{(r)}$ 将来自各源卡的词元行段拼接为 $U^{(r)}$（其中本卡第 $r$ 段直接本地拷贝，其余段走 NVLink / RDMA；若有共享专家则在独立计算流并发执行）：

$$
U^{(r)} = \operatorname{AllToAllV}\!\left(S^{(r)},\; c^{(r)},\; d^{(r)}\right) \in \mathbb{R}^{M^{(r)} \times H}
$$

4. **本地专家聚拢与 Grouped GEMM**：依据接收计数表 $\tilde{N}^{(r)}$ 的第 $e$ 列，将不同源卡发来的词元聚拢成变长矩阵块 $U^{(r,e)}$，通过单次 `Grouped GEMM` 并发算出全部专家输出并写回按源卡分段的矩阵 $V^{(r)}$：

$$
\begin{aligned}
m_{r,e} &= \sum_{s=0}^{P_{\text{EP}}-1} \tilde{N}^{(r)}_{s,e} &&\text{（按列求和得专家e总行数）} \\
V^{(r,e)} &= E_e\!\left(U^{(r,e)}\right) \in \mathbb{R}^{m_{r,e} \times H} &&\text{（单次Grouped GEMM并发）}
\end{aligned}
$$

5. **变长数据 All-to-All Combine 与 Unpermute 还原**：严格互换步骤 3 的收发切分参数调用 `AllToAllV`，将 $V^{(r)}$ 按 $d^{(r)}$ 切段原路退回各源卡并按 $c^{(r)}$ 拼回 $R^{(r)}$，最后按步骤 1 逆索引乘以门控权重归并并叠加共享专家输出：

$$
\begin{aligned}
R^{(r)} &= \operatorname{AllToAllV}\!\left(V^{(r)},\; d^{(r)},\; c^{(r)}\right) \in \mathbb{R}^{(T \cdot K) \times H} &&\text{（按d切分退回并按c拼回）} \\
Y^{(r)} &= \operatorname{Unpermute}\!\left(R^{(r)},\, g^{(r)}\right) + E^{\text{shared}}\!\left(X^{(r)}\right) \in \mathbb{R}^{T \times H} &&\text{（加权归并还原输出形状）}
\end{aligned}
$$

下面以 2 卡（$P_{\text{EP}} = 2$）、4 专家（`GPU 0` 驻留 $E_0, E_1$；`GPU 1` 驻留 $E_2, E_3$）、每卡 $T = 2$ 个词元、Top-$K = 2$ 路由为例，显式写出每一步中各矩阵的具体行内容并对照图 2 核验：

![EP 单层张量流转：重排缓冲、All-to-All 与变长矩阵乘](/images/distributed-parallel/expert-parallel/ep-dispatch-combine-dataflow.svg)
*图 2：专家并行（EP）单层前向张量流转。彩色小块代表不同词元的 `[1, H]` 隐状态向量，依次经历 Permute 连续打包、All-to-All Dispatch 跨卡交错传输、变长 Grouped GEMM 矩阵乘、All-to-All Combine 逆向返还与 Unpermute 加权归并。*

两张卡的初始输入矩阵分别为 $X^{(0)} = [x_1;\, x_2] \in \mathbb{R}^{2\times H}$（路由为 $x_1 \to \{E_0, E_2\},\, x_2 \to \{E_1, E_3\}$）与 $X^{(1)} = [x_3;\, x_4] \in \mathbb{R}^{2\times H}$（路由为 $x_3 \to \{E_0, E_2\},\, x_4 \to \{E_2, E_3\}$）：

- **步骤 1（对照图 2 区域 ①）**：按目标专家编号 $E_0 \to E_1 \to E_2 \to E_3$ 升序复制重排词元行，两卡构造出的发送缓冲矩阵 $S^{(0)}, S^{(1)}$ 与发送计数表如下（虚线分隔发往 `GPU 0` 与 `GPU 1` 的分段）：

$$
\begin{aligned}
S^{(0)} &= \begin{bmatrix} x_1 \\ x_2 \\ \hdashline x_1 \\ x_2 \end{bmatrix} \in \mathbb{R}^{4 \times H} &&\text{（前2行x1(E0),x2(E1)留G0；后2行去G1）} \\
N^{(0)} &= \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} &&\text{（第0行G0:[E0=1,E1=1]；第1行G1:[E2=1,E3=1]）} \\
c^{(0)} &= [1+1,\; 1+1] &&\text{（对N(0)按行求和）} \\
&= [2,\, 2] &&\text{（G0发送切分：2行留G0，2行去G1）}
\end{aligned}
$$

$$
\begin{aligned}
S^{(1)} &= \begin{bmatrix} x_3 \\ \hdashline x_3 \\ x_4 \\ x_4 \end{bmatrix} \in \mathbb{R}^{4 \times H} &&\text{（第1行x3(E0)去G0；后3行留G1[E2,E2,E3]）} \\
N^{(1)} &= \begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix} &&\text{（第0行G0:[E0=1,E1=0]；第1行G1:[E2=2,E3=1]）} \\
c^{(1)} &= [1+0,\; 2+1] &&\text{（对N(1)按行求和）} \\
&= [1,\, 3] &&\text{（G1发送切分：1行去G0，3行留G1）}
\end{aligned}
$$

- **步骤 2（元数据 All-to-All 计数表按行交换）**：两卡执行等长 `AllToAll`——`GPU 0` 保留 $N^{(0)}$ 第 0 行 `[1, 1]` 并把第 1 行 `[1, 1]` 发给 `GPU 1`；`GPU 1` 把 $N^{(1)}$ 第 0 行 `[1, 0]` 发给 `GPU 0` 并保留第 1 行 `[2, 1]`，得到接收计数表 $\tilde{N}^{(r)}$、接收切分 $d^{(r)}$ 与总行数 $M^{(r)}$：

$$
\begin{aligned}
\tilde{N}^{(0)} &= \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix} &&\text{（G0收G0行[1,1]与G1行[1,0]）} \\
d^{(0)} &= [2,\, 1] &&\text{（按行求和得G0接收切分）} \\
M^{(0)} &= 2 + 1 &&\text{（汇总G0接收总行数）} \\
&= 3 &&\text{（预分配 [3, H] 接收缓冲）}
\end{aligned}
$$

$$
\begin{aligned}
\tilde{N}^{(1)} &= \begin{bmatrix} 1 & 1 \\ 2 & 1 \end{bmatrix} &&\text{（G1收G0行[1,1]与G1行[2,1]）} \\
d^{(1)} &= [2,\, 3] &&\text{（按行求和得G1接收切分）} \\
M^{(1)} &= 2 + 3 &&\text{（汇总G1接收总行数）} \\
&= 5 &&\text{（预分配 [5, H] 接收缓冲）}
\end{aligned}
$$

- **步骤 3（对照图 2 通道 ② `AllToAllV` Dispatch）**：`AllToAllV` 先分别按 $c^{(0)}$、$c^{(1)}$ 把发送缓冲切分为连续行段并跨卡交换，再按 $d^{(0)}$、$d^{(1)}$ 顺次拼出接收缓冲：

$$
\begin{aligned}
S^{(0)}_{\to 0} &= \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} &&\text{（按 c(0) 第1项截取前2行留 G0）} \\
S^{(0)}_{\to 1} &= \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} &&\text{（按 c(0) 第2项截取后2行发 G1）} \\
S^{(1)}_{\to 0} &= \begin{bmatrix} x_3 \end{bmatrix} &&\text{（按 c(1) 第1项截取第1行发 G0）} \\
S^{(1)}_{\to 1} &= \begin{bmatrix} x_3 \\ x_4 \\ x_4 \end{bmatrix} &&\text{（按 c(1) 第2项截取后3行留 G1）} \\
U^{(0)} &= \operatorname{AllToAllV}\!\left(S^{(0)},\; [2, 2],\; [2, 1]\right) &&\text{（G0收本地2行+G1的1行）} \\
&= \begin{bmatrix} S^{(0)}_{\to 0} \\ \hdashline S^{(1)}_{\to 0} \end{bmatrix} &&\text{（按源卡顺序拼接 G0、G1 分段）} \\
&= \begin{bmatrix} x_1 \\ x_2 \\ \hdashline x_3 \end{bmatrix} \in \mathbb{R}^{3 \times H} &&\text{（G0 最终接收缓冲 [3, H]）} \\
U^{(1)} &= \operatorname{AllToAllV}\!\left(S^{(1)},\; [1, 3],\; [2, 3]\right) &&\text{（G1收G0的2行+本地3行）} \\
&= \begin{bmatrix} S^{(0)}_{\to 1} \\ \hdashline S^{(1)}_{\to 1} \end{bmatrix} &&\text{（按源卡顺序拼接 G0、G1 分段）} \\
&= \begin{bmatrix} x_1 \\ x_2 \\ \hdashline x_3 \\ x_4 \\ x_4 \end{bmatrix} \in \mathbb{R}^{5 \times H} &&\text{（G1 最终接收缓冲 [5, H]）}
\end{aligned}
$$

- **步骤 4（对照图 2 区域 ③ Grouped GEMM）**：按 $\tilde{N}^{(r)}$ 各列求和聚拢本地同一专家的词元行（例如 `GPU 0` 把来自 `G0` 的 $x_1$ 与来自 `G1` 的 $x_3$ 聚成 $E_0$ 的 `[2, H]` 矩阵），用单次 `Grouped GEMM` 算完后写回 $V^{(0)}, V^{(1)}$：

$$
\begin{aligned}
m_{0,0} &= 1 + 1 = 2 &&\text{（G0 专家 E0：[x1; x3]，[2, H]）} \\
m_{0,1} &= 1 + 0 = 1 &&\text{（G0 专家 E1：[x2]，[1, H]）} \\
m_{1,2} &= 1 + 2 = 3 &&\text{（G1 专家 E2：[x1; x3; x4]，[3, H]）} \\
m_{1,3} &= 1 + 1 = 2 &&\text{（G1 专家 E3：[x2; x4]，[2, H]）} \\
V^{(0)} &= \begin{bmatrix} E_0(x_1) \\ E_1(x_2) \\ \hdashline E_0(x_3) \end{bmatrix} \in \mathbb{R}^{3 \times H} &&\text{（G0 专家输出按源卡分段）} \\
V^{(1)} &= \begin{bmatrix} E_2(x_1) \\ E_3(x_2) \\ \hdashline E_2(x_3) \\ E_2(x_4) \\ E_3(x_4) \end{bmatrix} \in \mathbb{R}^{5 \times H} &&\text{（G1 专家输出按源卡分段）}
\end{aligned}
$$

- **步骤 5（对照图 2 通道 ④ 与区域 ⑤ Combine & Unpermute）**：两卡互换切分参数发起第二次 `AllToAllV`——`GPU 0` 按 $d^{(0)}=[2,1]$ 切开 $V^{(0)}$ 把第 3 行 $E_0(x_3)$ 退回 `GPU 1`，同时从 `GPU 1` 收回 $E_2(x_1), E_3(x_2)$，拼回 $R^{(0)}, R^{(1)}$ 后按原始词元行号加权归并：

$$
\begin{aligned}
R^{(0)} &= \operatorname{AllToAllV}\!\left(V^{(0)},\; [2, 1],\; [2, 2]\right) &&\text{（G0退回1行并收回2行）} \\
&= \begin{bmatrix} E_0(x_1) \\ E_1(x_2) \\ \hdashline E_2(x_1) \\ E_3(x_2) \end{bmatrix} \in \mathbb{R}^{4 \times H} &&\text{（凑回x1、x2所需的4条专家结果）} \\
R^{(1)} &= \operatorname{AllToAllV}\!\left(V^{(1)},\; [2, 3],\; [1, 3]\right) &&\text{（G1退回2行并收回1行）} \\
&= \begin{bmatrix} E_0(x_3) \\ \hdashline E_2(x_3) \\ E_2(x_4) \\ E_3(x_4) \end{bmatrix} \in \mathbb{R}^{4 \times H} &&\text{（凑回x3、x4所需的4条专家结果）} \\
Y^{(0)} &= \operatorname{Unpermute}(R^{(0)}, g^{(0)}) + E^{\text{shared}}(X^{(0)}) \in \mathbb{R}^{2 \times H} &&\text{（G0 加权累加输出 y1, y2）} \\
Y^{(1)} &= \operatorname{Unpermute}(R^{(1)}, g^{(1)}) + E^{\text{shared}}(X^{(1)}) \in \mathbb{R}^{2 \times H} &&\text{（G1 加权累加输出 y3, y4）}
\end{aligned}
$$

在反向传播（Backward Pass）中，损失关于激活的梯度必须沿着完全相反的路径再走一遍：先经一次 All-to-All 将输出梯度从源卡发往专家所在卡计算专家权重梯度（`wgrad`）与输入梯度（`dgrad`），再经一次 All-to-All 将输入梯度送回源卡累加。因此，**每个 MoE 层在单次训练迭代中总共触发 4 次数据 All-to-All 通信（前向 2 次 + 反向 2 次），而在单次推理前向中触发 2 次数据 All-to-All 通信**。

在负载均衡假设下，单张加速卡上的 $T$ 个本地词元共产生 $T \cdot K$ 份待分发隐状态副本，其中留在本地卡的比例为 $\frac{1}{P_{\text{EP}}}$，需要通过网络发往其余 $P_{\text{EP}} - 1$ 张远端卡的比例为 $\frac{P_{\text{EP}} - 1}{P_{\text{EP}}}$。设每个元素的字节数为 $b$，则单层 MoE 前向传播（含 Dispatch 与 Combine 两次全交换）在单卡上产生的跨卡总发包通信量 $V_{\text{fwd}}^{\text{EP}}$ 为：

$$
V_{\text{fwd}}^{\text{EP}} = 2 \cdot T \cdot H \cdot b \cdot K \cdot \frac{P_{\text{EP}} - 1}{P_{\text{EP}}} \tag{5}
$$

式 (5) 揭示了专家并行通信开销的核心规律：<mark>单卡 EP 通信量与激活专家数 $K$、单卡词元数 $T$ 以及隐藏层维度 $H$ 严格成正比；当激活度 $K \ge 2$ 时，经过路由复制后的跨卡交换总量甚至是原始输入激活体积 $T \cdot H \cdot b$ 的 $(2K \cdot \frac{P_{\text{EP}}-1}{P_{\text{EP}}})$ 倍</mark>。

::: details 点击展开：PyTorch 单层 EP 路由重排与双阶段 All-to-All 核心实现与输出分析
下面这段基于 `torch.distributed` 的最小可运行代码完整实现了图 2 中的核心流程：先用一次轻量级 `all_to_all_single` 交换动态词元计数（`input_splits` 与 `output_splits`），再完成变长词元隐状态的跨卡 Dispatch、按本地专家分组执行前馈计算，最后通过逆向 All-to-All Combine 与 `index_add_` 归并还原。可在单机多卡环境中使用 `torchrun --nproc_per_node=2 ep_all2all_demo.py` 运行验证：

```python
import os
import torch
import torch.nn as nn
import torch.distributed as dist

class MinimalEPMoELayer(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int, num_experts: int, top_k: int, ep_group):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.ep_group = ep_group
        self.ep_size = dist.get_world_size(ep_group)
        self.ep_rank = dist.get_rank(ep_group)
        self.num_local_experts = num_experts // self.ep_size

        # 门控路由矩阵保持 FP32 计算以保证高专家数下的路由数值稳定性
        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.float32)
        # 当前 Rank 仅实例化并驻留属于本卡的 E / P_EP 个完整专家
        self.local_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, ffn_size, bias=False, dtype=torch.bfloat16),
                nn.SiLU(),
                nn.Linear(ffn_size, hidden_size, bias=False, dtype=torch.bfloat16),
            )
            for _ in range(self.num_local_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状: [T, H], dtype=torch.bfloat16
        T, H = x.shape
        device = x.device

        # 阶段 1: FP32 门控打分与 Top-K 选取
        logits = self.router(x.float())                          # [T, E]
        probs = torch.softmax(logits, dim=-1)                    # [T, E]
        topk_weights, topk_indices = torch.topk(probs, self.top_k, dim=-1)  # [T, K]
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # 展平为 T * K 条路由请求，并按目标专家编号升序重排（使发往同一 EP Rank 的词元在内存中连续）
        flat_experts = topk_indices.reshape(-1)                  # [T * K]
        flat_weights = topk_weights.reshape(-1)                  # [T * K]
        # 记录每条请求对应的原始词元行号 [0, 0, ..., 1, 1, ..., T-1]
        token_ids = torch.arange(T, device=device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)

        perm = torch.argsort(flat_experts, stable=True)          # 按专家 ID 升序排列的置换索引
        sorted_experts = flat_experts[perm]                      # 排序后的目标专家 ID
        sorted_token_ids = token_ids[perm]                       # 排序后对应的原始词元行号
        permuted_tokens = x[sorted_token_ids].contiguous()       # 重排后的待发送词元隐状态 [T * K, H]

        # 统计全量 E 个专家各自命中的词元数，并按每卡 E / P_EP 个专家折叠为发往各 Rank 的词元计数
        expert_counts = torch.bincount(sorted_experts, minlength=self.num_experts)  # [E]
        send_counts_by_rank = expert_counts.view(self.ep_size, self.num_local_experts)  # [P_EP, E_local]

        # 阶段 2: 先通过元数据 All-to-All 交换各卡发往各本地专家的详细词元计数
        recv_counts_by_rank = torch.empty_like(send_counts_by_rank)
        dist.all_to_all_single(recv_counts_by_rank, send_counts_by_rank, group=self.ep_group)

        input_splits = send_counts_by_rank.sum(dim=1).tolist()   # 本卡发往各目标 Rank 的词元总数列表
        output_splits = recv_counts_by_rank.sum(dim=1).tolist()  # 本卡从各源 Rank 接收的词元总数列表

        # 执行第一次隐状态 All-to-All (Token Dispatch)
        total_recv = sum(output_splits)
        dispatched_tokens = torch.empty((total_recv, H), dtype=x.dtype, device=device)
        dist.all_to_all_single(
            dispatched_tokens, permuted_tokens,
            output_split_sizes=output_splits, input_split_sizes=input_splits,
            group=self.ep_group
        )

        # 阶段 3: 将从不同 Rank 收到的数据按「本地专家 ID」二次聚拢并执行专家计算
        # recv_counts_by_rank 形状为 [来源 Rank, 本地专家 ID]，据此把同一本地专家的词元拼在一起
        expert_outputs = torch.empty_like(dispatched_tokens)
        # 计算来自每个 Rank 的数据块在 dispatched_tokens 中的起始偏移
        rank_offsets = [0] + torch.cumsum(torch.tensor(output_splits), dim=0).tolist()
        for local_e in range(self.num_local_experts):
            chunks, slice_indices = [], []
            for src_r in range(self.ep_size):
                # 定位 src_r 发来的块中属于本地专家 local_e 的子段起止位置
                sub_offset = int(recv_counts_by_rank[src_r, :local_e].sum().item())
                sub_count = int(recv_counts_by_rank[src_r, local_e].item())
                if sub_count > 0:
                    start = rank_offsets[src_r] + sub_offset
                    chunks.append(dispatched_tokens[start : start + sub_count])
                    slice_indices.append((start, start + sub_count))
            if chunks:
                # 生产环境中此处由单次 TEGroupedMLP (Grouped GEMM) 一次性并发完成所有本地专家计算
                expert_in = torch.cat(chunks, dim=0)
                expert_out = self.local_experts[local_e](expert_in)
                cursor = 0
                for start, end in slice_indices:
                    step = end - start
                    expert_outputs[start:end] = expert_out[cursor : cursor + step]
                    cursor += step

        # 阶段 4: 第二次 All-to-All (Token Combine)，将专家输出按原路径返还给源 Rank
        combined_tokens = torch.empty_like(permuted_tokens)
        dist.all_to_all_single(
            combined_tokens, expert_outputs,
            output_split_sizes=input_splits, input_split_sizes=output_splits,
            group=self.ep_group
        )

        # 逆置换 (Unpermute) 并乘以 FP32 门控权重，按原始词元行号归并累加
        weighted_tokens = (combined_tokens.float() * flat_weights[perm].unsqueeze(-1)).to(x.dtype)
        final_output = torch.zeros_like(x)
        final_output.index_add_(0, sorted_token_ids, weighted_tokens)
        return final_output
```

在 2 张加速卡（$P_{\text{EP}} = 2, E = 4, K = 2, T = 4$）上运行上述模块并打印各阶段张量形状与分块计数，其标准终端输出结构如下（预期输出格式示例，供读者在多卡环境中对照核验）：

```text
[Rank 0] Input x shape: [4, 4096] | Routed flat requests: 8
[Rank 0] Dispatch input_splits (to R0, R1): [5, 3] | output_splits (from R0, R1): [5, 4]
[Rank 0] Local experts E0, E1 processed total_recv=9 tokens -> Combine return splits: [5, 3]
[Rank 1] Input x shape: [4, 4096] | Routed flat requests: 8
[Rank 1] Dispatch input_splits (to R0, R1): [4, 4] | output_splits (from R0, R1): [3, 4]
[Rank 1] Local experts E2, E3 processed total_recv=7 tokens -> Combine return splits: [4, 4]
```

对照上方代码与输出日志可核实两项核心机制：
1. **动态非对称收发分块**：Rank 0 的 4 个词元经 Top-2 路由膨胀为 8 条专家调用请求，其中 5 条命中本地专家（发往 R0）、3 条命中远端专家（发往 R1），因此 `input_splits=[5, 3]`。与此同时，Rank 1 有 4 条请求命中 Rank 0 上的专家，故 Rank 0 在 Dispatch 阶段的接收计数 `output_splits=[5, 4]`，本地专家实际计算 $5 + 4 = 9$ 个词元，而 Rank 1 实际计算 $3 + 4 = 7$ 个词元，直观体现了动态路由造成的跨卡负载差异。
2. **Dispatch 与 Combine 的分块互逆性**：在阶段 4 的 Combine 通信中，`output_split_sizes` 与 `input_split_sizes` 恰好将阶段 2 的 `input_splits` 与 `output_splits` 位置对调——Rank 0 把替 Rank 1 算完的 4 个结果原路退回，收回自己发给 Rank 1 的 3 个结果，最终凑回完整的 8 条请求并通过 `index_add_` 归并还原为 `[4, 4096]` 的输出张量。
:::

### 跨节点通信优化机制

**当专家并行跨越多台服务器节点时，机间 RDMA 网卡带宽远低于机内 NVLink，系统必须通过节点受限路由、机内机间分层聚合分发（DeepEP / HybridEP）以及微批次计算通信重叠来掩盖 All-to-All 延迟。**

在单台 8 卡服务器内部，所有加速卡通过 NVSwitch 全互联（例如 Hopper 架构提供 $900\text{ GB/s}$ 双向带宽，Blackwell 架构提供 $1800\text{ GB/s}$ 双向带宽），All-to-All 可以在极短时间内完成。然而当细粒度专家数增长至 $64 \sim 256$、专家并行规模 $P_{\text{EP}}$ 扩展到 $16 \sim 64$ 张卡时，EP 通信域不得不跨越多个物理节点，受制于机间 InfiniBand 或 RoCE 网卡带宽（单卡通常为 $400\text{ Gbps} = 50\text{ GB/s}$ 双向速率，与机内 NVLink 相差 $9 \sim 18$ 倍）。为了突破机间 All-to-All 通信墙，现代训练与推理系统采用两类协同技术：

#### 节点受限分级分发（DeepEP / HybridEP）

如果同一个词元的 Top-$K = 8$ 个目标专家散落在 8 台不同的物理服务器上，该词元的隐状态就必须通过机间 RDMA 网络向 8 台服务器各发送一份完整拷贝，导致机间流量随 $K$ 线性暴涨。对此，DeepSeek-V3 与通信库 **DeepEP**（以及 Megatron-Core 集成的 **HybridEP** 后端）采用「算法限制节点扇出 + 底层两级融合转发」的设计（来源：[DeepSeek-V3 Technical Report, 2024](https://arxiv.org/abs/2412.19437) 与 [DeepEP Repository](https://github.com/deepseek-ai/DeepEP)）：
1. **节点受限路由（Node-Limited Routing）**：将全部专家按所驻留的物理服务器划分为若干组，Router 在选取 Top-$K$ 专家前，先根据各节点最高得分筛选出至多 $M$ 个目标节点（例如在 DeepSeek-V3 中限制单词元最多跨 $M = 4$ 个节点，即使 $K = 8$），所有 $K$ 个激活专家必须从这 $M$ 个节点内部产生。
2. **机间去重与 NVLink/RDMA 融合分发**：当一个词元命中了远端同一台服务器上的多个专家（如同时命中节点 2 上的专家 $E_{16}$ 与 $E_{19}$）时，DeepEP 不会在机间 RDMA 链路上重复发送两份相同的词元隐状态，而是**通过 RDMA 向目标节点仅发送 1 份去重后的词元拷贝**，到达目标节点后再利用机内高带宽 NVLink 将该词元扇出（Fan-out）转发给节点内的对应加速卡。这一分级去重直接将跨机 RDMA 流量上限从 $K$ 倍压缩至 $\le M$ 倍。

#### 1F1B 通信计算重叠

即便压缩了通信字节数，跨卡 All-to-All 在默认串行执行下仍会占据单步训练 $30\% \sim 40\%$ 的时间。为了把通信延迟藏在 Tensor Core 计算背后，Megatron-Core 提供了三级重叠调度机制（来源：[NVIDIA Megatron-Core MoE Documentation](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core/transformer/moe)）：
1. **共享专家并发重叠（`--moe-shared-expert-overlap`）**：由于共享专家无需跨卡路由，系统在发射 All-to-All Dispatch 通信的同时，在另一条计算流上并发执行共享专家的前向与反向 GEMM。
2. **微批次级 1F1B 通信重叠（`--overlap-moe-expert-parallel-comm`）**：在流水线并行（Pipeline Parallelism, PP）的稳态 1F1B（One-Forward-One-Backward）调度阶段，将相邻两个微批次的前向传播与反向传播交织融合——当微批次 $b$ 正在通信流上执行跨卡 All-to-All Dispatch 或 Combine 时，计算流立刻切入执行微批次 $b-1$ 的注意力层或专家层反向矩阵乘法，使网络传输与计算核心同时满载。
3. **权重梯度延迟计算（`--delay-wgrad-compute`）**：在反向传播中，专家层的反向计算包含两部分：一是向下游传递所需的关于激活的梯度 `dgrad`（处于关键路径上，后续反向 Combine 通信必须等它算完），二是更新本卡专家权重所需的梯度 `wgrad`（仅由本卡优化器消费，不阻塞下游通信）。开启 `--delay-wgrad-compute` 后，系统先算完 `dgrad` 并立即发射反向 All-to-All 通信，随后在等待通信完成的空窗期内异步计算本卡的 `wgrad`，从而多腾出一整段 GEMM 耗时用于掩盖 All-to-All 延迟。

### 跨卡带宽拓扑边界

**专家并行的通信耗时取决于激活膨胀倍数与机间互联带宽之比；采用 FP8 精度分发可将跨卡流量直接砍半，是跨节点 EP 降低通信占比的核心手段。**

将贯穿示例的各项参数（单卡词元数 $T = 4096$，隐藏层维度 $H = 4096$，激活路由专家数 $K = 4$，专家并行度 $P_{\text{EP}} = 8$）代入式 (5)，可以直观对比不同硬件拓扑与通信精度下的单层 All-to-All 成本。在 `BF16`（$b = 2\text{ Bytes}$）下，单卡原始输入激活张量 $[4096, 4096]$ 的体积仅为 $4096 \times 4096 \times 2\text{ B} = 33.55\text{ MB}$（即 $32\text{ MiB}$）。然而经过 Top-4 路由并执行前向 Dispatch 与 Combine 两次 All-to-All 后，单卡实际跨卡发送的字节数膨胀至 $234.88\text{ MB}$；若开启 **FP8 分发（FP8 Dispatch）**——即在阶段 1 重排后先将词元隐状态量化为 1 字节的 `FP8 (E4M3)` 再发起 Dispatch，单层前向通信量可缩减至约 $176.16\text{ MB}$（总降幅为 $25\%$ 而非 $50\%$，因为训练中前向 Dispatch 传输激活可量化为 `FP8` 省下一半流量，而 Combine 阶段为保持残差累加精度仍以 `BF16` 传回，详细分项核算见下方折叠框）。

::: details 点击展开：贯穿示例在机内 NVLink 与跨机 RDMA 下的 All-to-All 通信量及理论耗时推导
按式 (5) 精确核算贯穿示例（$T = 4096, H = 4096, K = 4, P_{\text{EP}} = 8$）的单卡通信字节数与理想无拥塞传输耗时（理论核算，按十进制 $\text{MB} = 10^6\text{ Bytes}$ 与网卡/总线单向有效负载带宽估算）：

1. **全程 `BF16`（$b = 2\text{ Bytes}$）下的单层前向与单步训练总通信量**：

$$
\begin{aligned}
V_{\text{dispatch}}^{\text{BF16}} &= T \cdot H \cdot b \cdot K \cdot \frac{P_{\text{EP}} - 1}{P_{\text{EP}}} &&\text{（单次Dispatch发包量）} \\
&= 4096 \times 4096 \times 2 \times 4 \times \frac{7}{8} &&\text{（代入贯穿示例参数）} \\
&= 117{,}440{,}512\text{ Bytes} &&\text{（单次全交换精确字节）} \\
&\approx 117.44\text{ MB} &&\text{（约合112 MiB）}
\end{aligned}
$$

单层前向传播含 Dispatch 与 Combine 共 2 次 All-to-All，单步训练（前向 + 反向）共 4 次 All-to-All：

$$
\begin{aligned}
V_{\text{fwd}}^{\text{BF16}} &= 2 \times V_{\text{dispatch}}^{\text{BF16}} &&\text{（前向含收发两次A2A）} \\
&= 234{,}881{,}024\text{ Bytes} &&\text{（单层前向总发包字节）} \\
&\approx 234.88\text{ MB} &&\text{（单层前向约235 MB）}
\end{aligned}
$$

$$
\begin{aligned}
V_{\text{step}}^{\text{BF16}} &= 4 \times V_{\text{dispatch}}^{\text{BF16}} &&\text{（训练单步含四次A2A）} \\
&= 469{,}762{,}048\text{ Bytes} &&\text{（单层单步总发包字节）} \\
&\approx 469.76\text{ MB} &&\text{（单层单步约470 MB）}
\end{aligned}
$$

2. **机内高带宽 NVLink 域（设单卡单向有效算法带宽 $B_{\text{intra}} = 350\text{ GB/s}$）与跨机 RDMA 网络（设单卡 $400\text{ Gbps}$ 网卡单向有效带宽 $B_{\text{inter}} = 45\text{ GB/s}$）的理论传输耗时对比**：

$$
\begin{aligned}
t_{\text{fwd, intra}}^{\text{BF16}} &= \frac{V_{\text{fwd}}^{\text{BF16}}}{B_{\text{intra}}} &&\text{（机内前向A2A理论耗时）} \\
&= \frac{234.88\text{ MB}}{350{,}000\text{ MB/s}} &&\text{（代入机内单向有效带宽）} \\
&\approx 0.67\text{ ms} &&\text{（机内单层仅需亚毫秒）}
\end{aligned}
$$

$$
\begin{aligned}
t_{\text{fwd, inter}}^{\text{BF16}} &= \frac{V_{\text{fwd}}^{\text{BF16}}}{B_{\text{inter}}} &&\text{（跨机前向A2A理论耗时）} \\
&= \frac{234.88\text{ MB}}{45{,}000\text{ MB/s}} &&\text{（代入400G网卡有效带宽）} \\
&\approx 5.22\text{ ms} &&\text{（跨机耗时陡增至7.8倍）}
\end{aligned}
$$

若将整个训练步（4 次 All-to-All，合计 $469.76\text{ MB}$）置于跨机 RDMA 链路上且不做通信重叠，仅单层 MoE 的跨机通信就会耗费 $10.44\text{ ms}$，$32$ 层模型累计通信时间将高达 $334\text{ ms}$。而在开启 `FP8` Dispatch（$V_{\text{dispatch}}^{\text{FP8}} \approx 58.72\text{ MB}$，附带极少量缩放因子元数据）与节点受限去重（跨机去重系数约 $0.6 \sim 0.7$）后，跨机单层前向通信耗时可压回 $2.3\text{ ms}$ 以内，再配合 1F1B 通信重叠即可被计算流基本掩盖。
:::

## 训练侧多维并行组合

专家并行只把每层后半段的 MoE 专家（FFN）拆到了多张卡上，但前半段的自注意力层（Self-Attention）、词嵌入层（Embedding）和输出头（LM Head）并不受 EP 切分。只开 EP 不搭配其他并行维度为什么跑不通？训练时又该如何把 EP 与 DP、TP、PP 组合起来？

### 混合并行组合原理

**EP 只切分每层后半段的专家权重，切不到前半段的自注意力层与输入样本；若不搭配 DP 或 TP，非专家层要么多卡算同一份重复计算，要么单卡算其余卡空等。**

一个完整的 Transformer 层由「前半段 `Self-Attention` + 后半段 `MoE FFN`」串联而成。假设有 2 张加速卡只开 EP（`GPU 1` 存 `FFN1`，`GPU 2` 存 `FFN2`），既不开数据并行（DP）也不开张量并行（TP）。进入后半段 MoE 专家层时，各卡按路由只算自己持有的那部分专家，专家本身并没有重复；问题出在前半段 `Self-Attention` 以及首尾的词嵌入、输出头——EP 对它们不做任何切分，全局也只有同一份输入样本 $X_1$：

- **如果两张卡都完整跑前向**：`GPU 1` 和 `GPU 2` 会用完全相同的注意力权重，把同一份样本 $X_1$ 的 `Self-Attention` 各自算一遍，白白浪费一倍注意力算力，激活显存也无法分摊。
- **如果只让一张卡算前半段**：让 `GPU 1` 算完 `Self-Attention(X_1)` 再把词元分发出去，那么在注意力阶段 `GPU 2` 只能全程空转等待，同样无法利用多卡分摊计算与显存。

因此在实际训练中，EP 从不单独使用，而是专门负责后半段的 MoE 专家层，同时把前半段注意力层与输入样本交给 DP、TP 或 PP 来分摊（来源：[Hugging Face — The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)）。下图展示了 MoE 训练中最常见的四种组合方式：

![MoE 训练中的四种典型混合并行组合方式](/images/distributed-parallel/expert-parallel/moe-parallel-combinations-official.png)
*图 3：MoE 模型的四种经典混合并行策略，分别为 (a) DP + EP、(b) DP + EP + TP、(c) DP + EP + PP 与 (d) EP + TP。来源：[A Survey on Mixture of Experts](https://arxiv.org/abs/2407.06204) 与 [Hugging Face — The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)。*

### 典型训练组合方式

**训练时最基础、最高效的搭档是「注意力层走 DP + 专家层走 EP」；仅当单卡放不下单个专家或模型过深时，才在对应位置叠加 TP 或 PP。**

对照图 3 中的 (a) 到 (d) 四个子图，可以直观理清三种最常用的组合思路：

1. **DP 协同 EP（最常见基础组合，对应图 3a）**：
   - **注意力层按 DP 切分样本**：`GPU 1` 读取样本 $X_1$，`GPU 2` 读取样本 $X_2$，两张卡各自独立完成 Self-Attention 与残差归一化，彼此不需要同步。
   - **MoE 层切换为 EP 交换词元**：进入蓝色 MoE 区域后，Gate 选出目标专家，两张卡通过 `All-to-All Dispatch` 把各自样本里的词元发往 `FFN1`（`GPU 1`）或 `FFN2`（`GPU 2`），算完再通过 `All-to-All Combine` 各自收回结果输出 $Y_1$ 和 $Y_2$。
   - 这种组合直接复用了同一组加速卡：<mark>在非 MoE 层它们按 DP 并行（各自保留完整注意力权重并同步梯度），到了 MoE 层它们自动切换成 EP 组（每卡只存一部分专家）</mark>。如果总卡数大于专家并行度（例如 16 张卡部署 8 路 EP），只需划成 2 个独立 EP 组（即 2 份专家副本），组间像普通 DP 一样同步专家梯度即可。
2. **TP 协同 EP（对应图 3b 与 3d）**：
   - **只在注意力层开 TP（对应图 3d）**：当输入序列很长、单卡放不下同一份输入 $X_1$ 的注意力头与激活值时，可以用 2 张卡做 TP 共同分担 Self-Attention，到了专家层再各自持有不同专家（`GPU 1` 持 `FFN1/FFN2`，`GPU 2` 持 `FFN3/FFN4`）。
   - **连专家内部也切开 TP（对应图 3b）**：当单个专家的权重特别大（比如早期粗粒度大专家），单卡连 1 个完整专家都装不下时，才把 `FFN1/FFN2` 横向切在 `GPU 1` 和 `GPU 2` 两张卡上协同计算。只要单卡装得下完整专家，尽量不在专家层内部开 TP，因为切碎小矩阵会降低 GPU 算力利用率，还会在每层多出一次 `AllReduce` 通信。
3. **PP 协同 EP（跨机扩展，对应图 3c）**：
   - 当模型总层数很多、单台 8 卡服务器装不下全部层时，使用流水线并行（PP）把前几层放到一组卡上（如 `GPU 1`、`GPU 2` 负责第 1 层 `SA1 + FFN11/12`），把后几层放到另一组卡上（如 `GPU 3`、`GPU 4` 负责第 2 层 `SA2 + FFN21/22`）。
   - 这样配置的最大好处是**把通信量巨大的 All-to-All 牢牢锁在同一台服务器内部的 NVLink 上**，服务器之间只需传输 PP 阶段交界处少量的层间激活张量。

::: details 点击展开：进阶参考——Megatron-Core 的异构并行折叠（MoE Parallel Folding）
当 64 卡以上规模训练 256 专家超大规模模型且叠加长上下文并行（CP）时，如果要求 MoE 层沿用与注意力层相同的切分上限（即传统框架强制 $\text{EP} \le \text{DP}$ 且继承 $\text{TP}$），会导致专家并行度上不去、单个小专家又被切碎的问题。为此，Megatron-Core 提出了**异构并行折叠（MoE Parallel Folding）**（来源：[Liu et al., 2025 — MoE Parallel Folding](https://arxiv.org/abs/2504.14960)）：

![训练混合并行网格：传统耦合映射对照异构并行折叠](/images/distributed-parallel/expert-parallel/ep-parallel-folding-mesh.svg)

*进阶附图：8 卡物理集群上传统耦合映射（左）对照异构并行折叠（右）的硬件网格映射。*

核心思路是在同一流水线并行阶段内让注意力层与 MoE 层的并行组尺寸各自独立配置，只需满足总卡数守恒：

$$
\text{TP} \times \text{CP} \times \text{DP} = \text{ETP} \times \text{EP} \times \text{EDP}
$$

如进阶附图右栏所示，注意力层保留 `TP=2 × CP=2 × DP=2` 应对长序列，而进入 MoE 层时将 `TP`、`CP`、`DP` 的全部 8 张卡折叠合并为一个纯专家并行域（`ETP=1 × EP=8 × EDP=1`），既把最大可用 EP 度扩至 8 卡，又保持每张卡上的专家权重 `[H, D]` 完整不被切碎。
:::

### 训练并行选型边界

**训练集群搭建 EP 组合时，优先用「DP + EP」起步；能在一张卡上装下完整专家就不切分专家内 TP，并尽量把 EP 通信组限制在单台服务器 NVLink 域内。**

下表汇总了训练阶段三种入门级组合方式的切分分工与适用场景：

| 训练组合方案 | 注意力层怎么切 | MoE 专家层怎么切 | 核心通信特点 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **DP + EP（首选基线）** | 按样本做 DP（无层内同步） | 按专家做 EP（保持单专家完整） | 注意力零跨卡，MoE 走 All-to-All | 绝大部分中小至百亿级 MoE 训练起点 |
| **DP + EP + TP** | 按样本 DP，组内再切 TP | 仅专家超大时才切专家内 TP | 多一层 TP `AllReduce` 同步 | 粗粒度大专家单卡装不下，或长序列激活溢出 |
| **DP + EP + PP** | 按层深分段，阶段内跑 DP | 阶段内各自跑机内 EP | All-to-All 锁在机内，跨机传 PP 激活 | 层数极多的百亿/千亿 MoE 多机集群扩展 |

## 推理侧大规模 EP 部署

训练时一个批次动辄包含几千个词元，所有专家都能分到足够厚实的矩阵块；但模型上线做推理服务时，尤其在逐个生成新词元的解码（Decode）阶段，每次并发请求可能只有几十个词元。推理服务能直接套用稠密模型的多卡张量并行吗？

### 推理阶段瓶颈原理

**在 MoE 在线推理的解码阶段，直接沿用多卡张量并行（TP）不仅会造成注意力层的 KV Cache 重复存储，还会让每个专家每次只算极少数词元、彻底卡死在显存读取带宽上。**

在线推理包含**预填充**（Prefill）与逐词元**解码**（Decode）两个阶段。若直接用传统多卡张量并行部署一个拥有较多专家的 MoE 模型，会在同一层里同时遇到两个直观问题：

1. **注意力层出现 KV Cache 冗余**：现代模型普遍减少了键值（KV）头的数量（例如只有 8 个 KV 头，甚至 DeepSeek 系列的 MLA 架构等价于只有 1 个共享 KV 头）。如果开 8 路或 16 路张量并行，超过 KV 头数的显卡分不到独立头，只能被迫**重复存放一模一样的 KV Cache**，白白吃掉宝贵显存；同时每层注意力前后还要做高频的跨卡同步。
2. **专家层变成「搬大权重算小向量」（Memory-Bound）**：在 Decode 阶段，假设一张卡正在并发服务 $32$ 个用户请求，这一步总共只有 $32$ 个新词元进入 MoE 层。如果模型一共有 $256$ 个专家、每个词元选 $8$ 个，算下来一共产生 $32 \times 8 = 256$ 次专家调用——<mark>平均每个专家在这一步只分到 $1$ 个词元</mark>！GPU 辛辛苦苦把一整块几千万参数的专家权重矩阵从显存搬进计算核心，结果只为了算这 $1$ 个词元，算力核心几乎一直在等显存搬数，吞吐极低。

### 典型推理部署架构

**主流推理引擎通过「注意力层做 DP 隔离请求，专家层做 EP 跨卡凑批」，在消除 KV Cache 冗余的同时把分散在各卡的解码词元聚拢成大矩阵块。**

为了同时解开上面两道死结，vLLM（通过 `--data-parallel-size` 配合 `--enable-expert-parallel` 开启，详见 [vLLM Expert Parallelism Deployment Guide](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)）与 SGLang 等推理引擎把同一层的「前半段」和「后半段」拆开并行。下图以 4 张卡为例展示了这一架构的数据流向：

![推理部署架构：Attention DP 协同 MoE EP 批次汇聚](/images/distributed-parallel/expert-parallel/ep-inference-dp-wide-ep.svg)
*图 4：MoE 推理侧 Attention DP 协同 MoE EP 架构。左段 4 张 GPU 各自独立维护本地请求与分页 KV Cache；中段按 Prefill 与 Decode 分别选路分发；右段将 4 卡词元汇入联合专家池增厚计算矩阵（如右上角小图对比），并用冗余槽位平摊热点专家流量。*

顺着图 4 从左到右理解推理侧 EP 的两个核心设计：

1. **Attention DP 协同 MoE EP（图 4 左段 ① 与右段 ③）**：
   - **前半段 Attention 做数据并行（DP）**：如图 4 左栏所示，`GPU 0` 到 `GPU 3` 各自接管一批互不重叠的用户请求（`Batch A` ~ `Batch D`），只在本地显存里存自己这批请求的 KV Cache（`KV_A` ~ `KV_D`）。卡与卡之间**既不复制别人的 KV Cache，也不用做跨卡注意力同步**。
   - **后半段 MoE 做专家并行（EP）**：走出注意力层后，4 张卡的词元通过 `All-to-All` 汇总到跨越 4 张卡的联合专家池中。对照图 4 右上角的矩阵对比小图：原来单卡独立算时，每个专家面对的是极薄的 `[1, H]` 向量；把 $N$ 张 DP 卡的词元全凑过来后，单专家一次就能同时计算来自多张卡的 `[N·B, H]` 联合批次（例如 32 卡每卡 32 个并发词元，汇在一起就有 $1024$ 个词元，每个专家平均分到 $32$ 个词元）。<mark>同样搬运一次专家权重，一次算出 $N$ 倍词元的结果，GPU 算力利用率立刻成倍抬升</mark>。
2. **面向推理的通信分流与热点复制（图 4 中段 ② 与右段右下角）**：
   - **Prefill 与 Decode 通信侧重点不同**：Prefill 阶段一次性送入几千个提示词元，数据包很大，通信策略优先考虑**榨干跨卡高带宽**；Decode 阶段每次只有几十个词元，数据包很小，通信策略优先考虑**压低微秒级传输延迟**，防止通信等待拖慢每个词的生成间隔（TPOT）。
   - **用「冗余专家副本」解决推理热点**：训练阶段可以用辅助损失或动态偏置强行拉平负载，但推理时模型参数已冻结，绝不能为了均衡而修改路由打分（否则会改变生成结果）。当线上请求集中涌向某个领域（如图 4 右栏 `GPU 2` 上的热点专家 `Hot E2`），工程上的解法是在低负载卡（`GPU 3`）预留的冗余槽位上后台多放一份 `E2'` 权重拷贝，然后把涌向 `E2` 的词元按 $50\% / 50\%$ 对半拆给两张卡并行算，在不改变任何输出数值的前提下削平尾延迟。

### 推理部署选型边界

**推理是否采用「Attention DP + MoE EP」，取决于并发请求量与模型规模：并发极低时优先用常规 TP 压低单请求延迟，高并发大规模 MoE 服务才切到 DP + EP 换取显存与吞吐收益。**

| 推理场景 | 推荐并发架构 | 核心收益与原因 |
| :--- | :--- | :--- |
| **单机极低并发（如并发 $B \le 4$）** | 常规 `TP`（或 `TP + EP`） | 并发词元太少，汇聚后矩阵依然很薄；直接用 TP 让多卡分担同一个请求的首字与解码时间更划算 |
| **高并发 / 长上下文大规模 MoE** | `Attention DP + MoE EP` | 各卡独立管本地 KV Cache 消除冗余；跨卡汇聚海量并发词元把专家计算推入高吞吐区间 |

在生产部署中，一旦同时满足「模型体量大、并发请求多、KV Cache 占用吃紧」这三个条件，把注意力层与专家层拆成 `Attention DP + MoE EP`（并在条件允许时给热点专家留出少量冗余副本）就能同时把显存容量与吞吐量拉到上限。

## 小结

专家并行（EP）围绕混合专家模型「静态参数巨大、动态计算稀疏」的核心特征构建了一整套分布式执行体系：

1. **容量与算力解耦**：MoE 通过 Top-$K$ 门控路由与常驻共享专家，让单词元计算量仅随激活专家数 $E_{\text{shared}} + K$ 变化，而总参数容量随总专家数 $E$ 线性扩展；专家并行按专家个体将 $E$ 个专家整块拆分至 $P_{\text{EP}}$ 张加速卡，在不切碎单个专家矩阵的前提下将静态权重与优化器状态显存线性摊薄为 $1 / P_{\text{EP}}$。
2. **动态均衡与无损算子协同**：动态路由的长尾偏斜通过辅助均衡损失（`aux_loss`）或无辅助损失动态偏置（`Aux-Loss-Free Bias`）在算法侧拉平，配合算子侧的词元重排（Permute）与无丢弃分组矩阵乘（`Dropless Grouped GEMM`），彻底消除了早期静态容量因子导致的词元丢弃与零填充算力浪费。
3. **双重 All-to-All 通信规律**：单层 EP 前向包含 Dispatch 与 Combine 两次 All-to-All 通信（训练单步含 4 次），单卡跨卡流量随激活度 $K$ 成倍放大；跨节点部署需借助节点受限路由、DeepEP / HybridEP 机间去重、`FP8` 激活分发以及 1F1B 通信计算重叠来压降机间 RDMA 带宽瓶颈。
4. **训练组合与推理形态**：训练侧必须将 EP 与 DP、TP、PP 协同使用（以 `DP + EP` 为首选基线，避免纯 EP 重复计算注意力层，并尽量把 All-to-All 留在单机 NVLink 内）；推理侧在高并发大规模 MoE 服务中采用 `Attention DP + MoE EP`，在隔离本地 KV Cache 的同时跨卡汇聚词元增厚专家批次，并靠冗余专家副本平摊热点负载。

至此，已经逐一拆解了数据并行（DP）、张量与序列并行（TP/SP）、流水线并行（PP）、上下文并行（CP）与专家并行（EP）五种并行维度。在下一章《并行方案比较与应用场景》中，将把这五个维度放进同一张显存与通信账本中进行横向比对，并推演稠密大模型、超大规模 MoE 与超长上下文场景下的完整并行配方。

## 延伸阅读

- **经典与前沿 MoE / EP 原论文**：
  - [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (Shazeer et al., 2017)](https://arxiv.org/abs/1701.06538)：奠定稀疏门控混合专家层与负载均衡正则化的开创性工作。
  - [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding (Lepikhin et al., 2020)](https://arxiv.org/abs/2006.16668)：首次系统提出专家并行（EP）、容量因子、词元丢弃与辅助均衡损失。
  - [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (Fedus et al., 2021)](https://arxiv.org/abs/2101.03961)：详细推导容量因子、简化版辅助损失与混合精度（FP32 路由）训练准则。
  - [MegaBlocks: Efficient Sparse Training with Mixture-of-Experts (Gale et al., 2022)](https://arxiv.org/abs/2211.15841)：提出基于块稀疏与分组矩阵乘的无丢弃 MoE（Dropless MoE）执行机制。
  - [DeepSeek-V3 Technical Report (DeepSeek-AI, 2024)](https://arxiv.org/abs/2412.19437)：详述细粒度路由专家 + 共享专家架构、无辅助损失动态偏置负载均衡、节点受限路由与 FP8 训练 / PD 分离 EP 推理架构。
  - [MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training (Liu et al., 2025)](https://arxiv.org/abs/2504.14960)：系统阐述解耦注意力层与 MoE 层并行网格的异构并行折叠机制。
- **官方框架文档与核心开源仓库**：
  - [NVIDIA Megatron-Core Mixture of Experts Package Guide](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core/transformer/moe)：Megatron-Core 官方 MoE 架构、Token Dispatcher（`alltoall` / `flex` / `deepep` / `hybridep`）、1F1B 通信重叠与调优指南。
  - [DeepEP: High-Throughput and Low-Latency Expert-Parallel Communication Library](https://github.com/deepseek-ai/DeepEP)：面向训练 / Prefill 高吞吐与 Decode 低延迟 IBGDA 的开源 EP All-to-All 通信内核库。
  - [vLLM Expert Parallelism Deployment Guide](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)：vLLM 官方关于 `--enable-expert-parallel`、Attention DP + MoE EP 以及 EPLB 动态负载均衡的配置文档。
  - [The Ultra-Scale Playbook: Training LLMs on GPU Clusters — Expert Parallelism](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)：Hugging Face Nanotron 团队编写的 5D 混合并行与 EP 交互对比教程。
