---
title: 数据并行
description: 先建立数据并行的核心定义与切分模型，再分别拆解训练阶段的梯度同步（DDP）、状态分片（ZeRO 与 FSDP），以及推理阶段的数据并行与 Attention DP。
---

# 数据并行

当单张 GPU 的算力跟不上大规模训练语料，或者无法独自承接高并发在线推理请求时，最直接的扩展思路是「让多张 GPU 同时跑同一个模型，每张卡各处理一部分输入数据」——这就是**数据并行（Data Parallelism, DP）**。在 AI Infra 工程体系中，数据并行是一切多卡系统的底座：它决定了批次大小如何随集群规模扩展、每张卡的显存里究竟存放哪些状态，以及跨卡网络链路上何时发生集合通信。

很多初学者容易把「训练时的数据并行」与「推理时的数据并行」混为一谈。事实上，训练需要不断更新模型权重，每一步都必须跨卡同步梯度并维护庞大的优化器状态；推理则完全冻结权重，核心关切转向了并发请求负载均衡与独立键值缓存（KV Cache）的前缀命中率。因此，本教程先建立数据并行的通用定义，随后将**训练阶段的数据并行**（依次讲解 DDP 梯度同步、ZeRO 三阶段状态分片与 PyTorch FSDP）与**推理阶段的数据并行**（标准多实例横向扩展、前缀亲和路由与工程边界）彻底拆开、逐层讲透。

## 数据并行基础

在进入具体的框架算法之前，我们需要先回答两个基本问题：在多卡并行体系里，数据并行究竟切分的是哪一个维度？为什么同样叫「数据并行」，它在训练和推理两个阶段会演化出截然不同的系统架构？

### 数据并行简介

**数据并行不切分模型算子内部的计算图，而是沿输入数据的批次（Batch）维度将样本或请求均分给 $N$ 个工作设备，让每个设备对各自的微批次独立执行模型层计算。**

在深度学习系统中，任何一层神经网络的运算都涉及两类张量：**输入数据批次 $X$** 与**模型参数权重 $\theta$**。围绕这两类张量，分布式并行分成了两条正交路线：
- **模型并行（Model Parallelism，含张量并行 TP 与流水线并行 PP）**：切分的是模型参数 $\theta$ 或网络层深度，多张 GPU 必须协同合作才能算完同一条样本的一次前向传播。
- **数据并行（Data Parallelism, DP）**：保持单层算子与网络深度的计算图完整不变，切分的是**输入数据维度**——把一个包含 $B$ 条样本（或并发请求）的全局批次，均匀拆成 $N$ 份互不重叠的子集，分发给 $N$ 张 GPU 并行处理。

![数据并行基本原理：沿批次维度均分输入数据，各设备独立执行完整模型计算图](/images/distributed-parallel/data-parallel/dp-concept-overview.svg)

*图 1：数据并行（DP）的核心切分逻辑。全局输入批次 $B$ 沿第 0 维（Batch 维度）被均分为 $N$ 份微批次 $X_0 \dots X_{N-1}$，分发给 $N$ 台工作设备；每台设备内部保留完整的模型层计算图（`Layer 1` 至 `Layer L`），独立算出对应的微批次输出 $Y_0 \dots Y_{N-1}$。*

对照图 1 的三个编号区域，我们可以把数据并行的通用概念与执行动作一次对齐（参考 [PyTorch Distributed Overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)）：
1. **步骤 ①（沿 Batch 维切分全局批次）**：设参与当前数据并行组的工作设备（进程）总数为**世界大小（World Size, $N$）**，每个工作进程拥有全局唯一编号 **`Rank`**（$k \in \{0, 1, \dots, N-1\}$）以及在单台物理节点内部的显卡编号 **`Local Rank`**。当系统收到一个大小为 $B$ 的**全局批次**（Global Batch Size）时，沿着张量的第 0 维（样本/请求维）将其均匀切分为 $N$ 份互不重叠的**本地微批次（Micro-Batch Size，$b = B / N$）**，即满足：

$$B = b \times N \tag{1}$$

2. **步骤 ②（各设备独立执行完整算子图）**：`Rank 0` 拿走微批次 $X_0$（形状 $[b, S, d_{\text{model}}]$），`Rank 1` 拿走微批次 $X_1$，一直到 `Rank N-1` 拿走 $X_{N-1}$。注意图 1 中间的绿色设备框：**每张 GPU 上的模型算子图（`Layer 1 → Layer 2 → Layer L`）都是完整的**，没有任何一层矩阵乘法被拦腰切开。
3. **步骤 ③（并行产出微批次结果）**：$N$ 台设备同时完成各自 $b$ 条样本的前向计算，分别输出 $Y_0, Y_1, \dots, Y_{N-1}$。<mark>因为各设备处理的输入样本互不依赖，只要没有跨卡同步阻塞，整个集群的数据处理总吞吐量就会随设备数 $N$ 线性放大</mark>。

### 训练与推理数据并行的差异

**训练数据并行是围绕「权重同步更新」运转的有状态闭环，必须解决跨卡梯度对齐与 $16\Psi$ 显存冗余；推理数据并行则是围绕「只读权重 + 独立 KV Cache」运转的前向流，核心目标是横向扩展请求吞吐量并消除缓存重复。**

虽然训练和推理在图 1 中都做了「把输入批次 $B$ 切成 $N$ 份微批次 $b$」这同一个动作，但前向计算算出输出 $Y_k$ 之后，两者的系统生命周期便彻底分开：

1. **训练阶段的数据并行（有状态闭环 · 强同步更新）**
   - **为什么必须跨卡通信**：训练的目标是不断更新模型权重 $\theta$。在每个训练步中，`Rank 0` 用微批次 $X_0$ 算出了梯度 $g_0$，`Rank 1` 用微批次 $X_1$ 算出了梯度 $g_1$。如果各卡只用自己的局部梯度更新权重，一步之后 $N$ 张卡上的模型就会分化成 $N$ 个参数各异的不同模型。因此，**每步反向传播都必须通过跨卡集合通信对齐梯度**，确保所有卡执行完全相同的权重更新。
   - **为什么显存压力极高**：训练不仅要在显存中存放模型参数，还要存放反向梯度、高精度的优化器动量状态（合称模型状态，混合精度下高达 $16\Psi$ 字节），以及供反向求导使用的前向激活值（Activations）。
2. **推理阶段的数据并行（只读前向流 · 独立缓存调度）**
   - **为什么默认零跨卡通信**：推理阶段模型权重 $\theta$ 完全冻结只读，不存在反向传播、梯度与优化器状态。只要每个 DP 副本持有完整的模型权重，不同用户的请求发往不同的 DP 副本后，从首词元预填充（Prefill）到逐词元解码（Decode）都在各自副本内独立闭环，**各 DP 副本之间不需要交换一字节数据**。
   - **推理独有的工程问题**：推理显存的大头变成了随并发请求和上下文长度动态增长的**键值缓存（Key-Value Cache, KV Cache）**。每个 DP 副本拥有各自物理隔离的 KV Cache 池，因此上游路由必须兼顾「各副本负载均衡」与「前缀缓存（Prefix Caching）亲和命中」。

下表将训练数据并行与推理数据并行的五项系统边界做了完整对照：

| 对比维度 | 训练阶段的数据并行（Training DP） | 推理阶段的数据并行（Inference DP） |
| :--- | :--- | :--- |
| **权重状态与计算流** | 权重每步可变；执行「前向 $\to$ 损失 $\to$ 反向 $\to$ 同步 $\to$ 更新」闭环 | 权重只读冻结；仅执行前向计算（Prefill + Decode） |
| **单卡常驻显存构成** | 模型参数 + 梯度 + 优化器状态（或它们的 $\frac{1}{N}$ 分片）+ 前向激活值 | 只读模型权重 + 动态分配的请求 KV Cache 块池 |
| **跨卡通信的根本目的** | 聚合各卡在本地微批次上算出的梯度（以及在分片模式下按需拼装参数） | 标准 DP 副本间**零通信**（各副本独立完成全部前向计算） |
| **各 Rank 步进耦合度** | 所有 Rank 必须在每一个训练步严格锁步同步 | 标准 DP 各副本完全异步独立，无请求时可独立休眠 |
| **核心技术关注点** | `DDP`（逆序分桶通信重叠）$\to$ `ZeRO-1/2/3` 与 `FSDP`（状态分片） | `DP × TP` 容量与吞吐规划 $\to$ 队列负载均衡与前缀缓存亲和路由 |

厘清了这两条分支的差异后，接下来我们先聚焦**训练阶段的数据并行**（分两章依次拆解 DDP 梯度同步与 ZeRO/FSDP 状态分片），随后再专门进入**推理阶段的数据并行**。

## 训练数据并行：DDP 与梯度同步

在训练阶段，所有数据并行进程必须共同训练出同一个模型。为了定量核算训练过程中的显存与通信流量，我们在整个训练部分固定使用同一组**训练贯穿基准配置**：
- **模型规模**：参数量 $\Psi = 7 \times 10^9$（7B 稠密 Transformer 模型）
- **并行规模与批次**：数据并行卡数 $N = 8$，全局批次 $B = 32$ 条序列（序列长度 $S = 4096$），单卡本地微批次 $b = B / N = 4$ 条序列
- **训练精度与优化器**：混合精度训练（`BF16` 参数与梯度，每元素 $2\text{ Bytes}$）配合 `FP32` AdamW 优化器（主权重、一阶动量 $m_t$、二阶动量 $v_t$，每元素合占 $12\text{ Bytes}$）

在这一训练基准下，把 $B=32$ 切给 $8$ 张卡分别求导，为什么把各卡梯度取平均就能与单卡跑 $B=32$ 完全等价？多进程 DDP 又是如何把几十 GB 的梯度通信藏进反向传播计算时间里的？

### 梯度等价原理与随机种子对齐

**同步数据并行在数学上并非近似算法：只要各卡微批次样本数相等且跨卡梯度同步取算术平均，多卡并行更新与单卡在全局批次上的参数更新严格等价。**

在标准监督微调或预训练中，一个批次的损失函数定义为批次内所有样本损失 $\ell(x_i; \theta)$ 的算术平均值。当全局批次 $B$ 被均匀切分为 $N$ 个大小为 $b = B / N$ 的本地微批次 $\mathcal{D}_0, \dots, \mathcal{D}_{N-1}$ 时，Rank $k$ 在本地微批次上独立反向求导得到的本地梯度为 $g_k = \frac{1}{b} \sum_{i \in \mathcal{D}_k} \nabla_{\theta} \ell(x_i; \theta)$。在反向传播中通过跨卡集合通信对 $N$ 张卡的本地梯度取算术平均，得到的全局同步梯度 $\bar{g}$ 满足：

$$\bar{g} = \frac{1}{B} \sum_{i=1}^{B} \nabla_{\theta} \ell(x_i; \theta) \tag{2}$$

式 $(2)$ 直接决定了训练数据并行的三条工程准则：
1. **梯度同步必须取平均（Average）而非求和（Sum）**：因为每张卡在计算本地损失时已经除以了微批次大小 $b = B / N$，跨卡必须再除以卡数 $N$（合起来除以 $b \times N = B$），才能还原全局批次的真实平均梯度；若跨卡只求和不除以 $N$，等效于把优化器学习率强行放大了 $N$ 倍。
2. **扩卡时注意有效批次与学习率缩放**：固定单卡微批次 $b = 4$，将训练规模从单卡扩充到 $N = 8$ 卡时，<mark>实际参与每次权重更新的有效全局批次从 $4$ 变成了 $B = 32$，单步梯度方差减小，工程上通常需配合学习率预热（Warmup）按比例调大峰值学习率</mark>。
3. **随机种子与数据采样器必须跨卡对齐**：多进程数据并行下，所有 $N$ 个进程同时启动相同的训练脚本，随机数发生器（RNG）种子必须按职责严格区分：

| 随机源类别 | 跨 Rank 种子策略 | 种子设置方式 | 底层原因与违背时的系统后果 |
| :--- | :--- | :--- | :--- |
| **模型权重初始化** | 所有 Rank **严格相同** | `torch.manual_seed(1234)` | 确保各进程在训练起点构造出逐位一致的初始权重 $\theta_0$ |
| **全局样本洗牌（Shuffle）** | 所有 Rank **严格相同** | `sampler.set_epoch(epoch)` | PyTorch [`DistributedSampler`](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler) 需在所有卡上生成同一份全局随机排列索引，再按 `indices[rank::world_size]` 交错切片，保证各卡样本不重不漏 |
| **数据增强与 Dropout** | 每个 Rank **彼此不同** | `torch.manual_seed(1234 + rank)` | 确保各卡在同一训练步内的随机丢弃掩码与动态裁剪互不相同，维持样本统计多样性 |

::: details 点击展开：数据并行梯度严格等价的多步数学推导与非均匀词元修正
1. **单卡全局批次梯度基准**：设模型参数为 $\theta$，第 $i$ 个样本的损失为 $\ell(x_i; \theta)$，单卡在全局批次 $B$ 上的平均损失梯度 $g_{\text{global}}$ 为：
   $$
   \begin{aligned}
   g_{\text{global}} &= \nabla_{\theta} \left( \frac{1}{B} \sum_{i=1}^{B} \ell(x_i; \theta) \right) &&\text{（全局平均损失定义）} \\
   &= \frac{1}{B} \sum_{i=1}^{B} \nabla_{\theta} \ell(x_i; \theta) &&\text{（微分线性算子交换）}
   \end{aligned}
   $$
2. **多卡微批次切分与跨卡平均**：将下标集合 $\{1, \dots, B\}$ 无交集地均分为 $N$ 个大小为 $b = B / N$ 的子集 $\mathcal{D}_0, \dots, \mathcal{D}_{N-1}$。第 $k$ 张卡在本地算出的微批次平均梯度为 $g_k = \frac{1}{b} \sum_{i \in \mathcal{D}_k} \nabla_{\theta} \ell(x_i; \theta)$，对 $N$ 张卡的局部梯度取算术平均：
   $$
   \begin{aligned}
   \bar{g} &= \frac{1}{N} \sum_{k=0}^{N-1} g_k &&\text{（跨卡梯度取算术平均）} \\
   &= \frac{1}{N} \sum_{k=0}^{N-1} \left( \frac{1}{b} \sum_{i \in \mathcal{D}_k} \nabla_{\theta} \ell(x_i; \theta) \right) &&\text{（代入本地微批次梯度）} \\
   &= \frac{1}{N \cdot b} \sum_{k=0}^{N-1} \sum_{i \in \mathcal{D}_k} \nabla_{\theta} \ell(x_i; \theta) &&\text{（提出常数因子 1/b）} \\
   &= \frac{1}{B} \sum_{i=1}^{B} \nabla_{\theta} \ell(x_i; \theta) &&\text{（合并互不相交样本子集）} \\
   &= g_{\text{global}} &&\text{（与单卡全局梯度恒等）}
   \end{aligned}
   $$
3. **非均匀有效词元数（Valid Tokens）修正**：在大模型变长序列训练中，若未采用序列拼接（Packing）而是做了填充（Padding），各卡微批次内实际参与损失计算的非填充词元数 $T_k$ 会彼此不同。此时若直接对各卡本地平均损失求梯度再跨卡取算术平均，词元少的卡会被赋予过高的权重。严格无偏的做法是在各卡本地对有效词元损失求和（$\sum \nabla \ell$），跨卡通过 `AllReduce(SUM)` 汇总分子与全局有效词元总数 $T_{\text{total}} = \sum_{k=0}^{N-1} T_k$，最后统一除以 $T_{\text{total}}$。
:::

### DDP 架构与分桶重叠机制

**分布式数据并行（DDP）通过「每卡一独立进程 + 对等 Ring AllReduce」消除了单进程主卡瓶颈，并按反向求导逆序将梯度打包进 25 MB 分桶（Bucket），利用计算流与通信流并行隐藏跨卡同步耗时。**

在 PyTorch 的演进历史上，训练数据并行经历了从第一代单进程 `torch.nn.DataParallel`（简称单进程 DP）到第二代多进程**分布式数据并行（Distributed Data Parallel, DDP）**（详见 [PyTorch DDP Design Note](https://docs.pytorch.org/docs/stable/notes/ddp.html) 与论文 [Li et al., VLDB 2020](https://arxiv.org/abs/2006.15704)）的彻底重构。下面从进程通信架构、逆序分桶重叠以及梯度累积控制三个层次拆解 DDP 的核心机制。

#### 从单进程 DP 到多进程 Ring AllReduce

早期单进程 `DataParallel` 只启动 1 个 Python 进程，利用多线程管理多张 GPU，把 `GPU 0` 当作中心化主卡：每个训练步都要由 `GPU 0` 把输入切分（Scatter）给从卡、把模型权重重新复制（Replicate）到从卡、把各卡前向输出收集（Gather）回 `GPU 0` 算损失，最后把梯度汇总回 `GPU 0` 更新权重。这种主从架构受制于三大瓶颈：**Python 全局解释器锁（GIL）多线程争抢**、**主卡 `GPU 0` 显存与通信严重倾斜（常出现主卡 OOM 而从卡空闲）**，以及**每步重复复制完整权重的高昂开销**。

DDP 将架构彻底改为**多进程对等模式**：
1. **单卡单进程，一次广播定起点**：通过 `torchrun` 为每张 GPU 启动一个拥有独立 Python 解释器的进程，彻底消除 GIL 争抢。仅在构造 `DDP(model)` 初始化时，由 `Rank 0` 调用一次 `Broadcast` 将初始权重与缓冲区同步给所有进程；此后整个训练生命周期内**前向传播完全无跨卡通信**。
2. **去中心化 Ring AllReduce 同步梯度**：反向传播产出梯度时，各进程对等调用底层 [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) 的 `AllReduce` 原语求平均；随后各进程用完全相同的平均梯度 $\bar{g}$ 独立更新本地优化器与权重，使所有卡在更新后继续保持严格一致。

对总体积为 $2\Psi\text{ Bytes}$（`BF16` 梯度，共 $\Psi$ 个元素）的梯度张量执行一次带宽最优的环形全归约（Ring AllReduce），在底层等价于依次执行一次**归约散播**（ReduceScatter）与一次**全收集（AllGather）**。每张 GPU 在单个训练步中向外发送（及接收）的梯度通信字节数 $V_{\text{DDP}}$ 为：

$$V_{\text{DDP}} = 4\Psi \cdot \frac{N - 1}{N} \text{ Bytes} \quad (\text{按参数元素个数计为 } 2\Psi \cdot \frac{N - 1}{N} \approx 2\Psi) \tag{3}$$

式 $(3)$ 表明：<mark>DDP 单卡每步的通信量收敛于常数 $2\Psi$ 个元素（对 7B `BF16` 模型在 $N=8$ 时为 $28\text{ GB} \times \frac{7}{8} = 24.50\text{ GB}$），不会随着集群卡数 $N$ 的增加而膨胀</mark>。

::: details 点击展开：Ring AllReduce 单卡通信量公式（2Ψ）的多步推导与 7B 模型核算
1. **分块与两阶段拆解**：将每张卡上大小为 $M_{\text{grad}} = 2\Psi\text{ Bytes}$ 的 `BF16` 梯度张量均匀切分为 $N$ 个分块，每个分块字节数为 $\frac{2\Psi}{N}$。Ring AllReduce 由两个连续阶段组成：
   - **第一阶段（ReduceScatter）**：环上相邻 GPU 传递并累加分块，共执行 $N - 1$ 步，每步每张卡向下一跳邻居发送 1 个分块（$\frac{2\Psi}{N}\text{ Bytes}$），结束时每张卡持有 $\frac{1}{N}$ 份已完成跨卡求和的梯度块。
   - **第二阶段（AllGather）**：各卡将所持有的完整归约分块沿环广播，同样执行 $N - 1$ 步，每步每张卡发送 1 个分块（$\frac{2\Psi}{N}\text{ Bytes}$），结束时所有卡均拼出完整的全局平均梯度。
2. **单卡总发送字节数化简**：将两个阶段的单卡发送量相加：
   $$
   \begin{aligned}
   V_{\text{DDP}} &= (N - 1) \cdot \frac{2\Psi}{N} + (N - 1) \cdot \frac{2\Psi}{N} &&\text{（ReduceScatter 与 AllGather 相加）} \\
   &= 2 \cdot (2\Psi) \cdot \frac{N - 1}{N} &&\text{（合并同类项，2Ψ 为梯度总字节）} \\
   &= 4\Psi \cdot \frac{N - 1}{N} \text{ Bytes} &&\text{（精确通信字节数公式）} \\
   &\approx 4\Psi \text{ Bytes} &&\text{（当 N 较大时 (N-1)/N 趋近于 1）}
   \end{aligned}
   $$
3. **代入 7B 模型（$\Psi = 7 \times 10^9, N = 8$）核算**：
   - 单卡完整 `BF16` 梯度体积：$2\Psi = 14.0\text{ GB}$（$13.04\text{ GiB}$）
   - ReduceScatter 阶段单卡发送量：$14.0 \times \frac{7}{8} = 12.25\text{ GB}$
   - AllGather 阶段单卡发送量：$14.0 \times \frac{7}{8} = 12.25\text{ GB}$
   - 单步单卡总发送（及总接收）通信量：$12.25 + 12.25 = 24.50\text{ GB}$（$22.82\text{ GiB}$）
:::

#### 逆序分桶（Bucketing）与双流重叠

如果等整网反向传播全部算完再一次性发起 $24.50\text{ GB}$ 的 `AllReduce`，在通信持续的数十毫秒内 GPU Tensor Core 将完全闲置；反之，若每算完一个参数张量就立即发起一次 `AllReduce`，数千次小消息通信又会被内核启动与网络握手延迟拖垮。DDP 利用「反向传播总是从最后一层往第一层逆序推进」的规律，设计了**逆序分桶（Bucketing）与计算-通信双流重叠机制**。

![DDP 逆序分桶触发机制与双流重叠时间线](/images/distributed-parallel/data-parallel/ddp-bucketing-overlap.svg)

*图 2：DDP 逆序分桶（Bucketing）触发机制与计算-通信双流重叠时间线。区域 A 对比朴素串行同步与 DDP 双流重叠的时间收益；区域 B 展示逆序梯度填充 25 MB 分桶并触发异步 AllReduce 的过程；区域 C 总结 DDP 的通信与显存账本。*

对照图 2 的三个区域，DDP 的分桶重叠机制可以归结为以下三个核心要点：
- **逆序分桶与 Autograd 钩子触发（图 2 区域 B）**：DDP 在初始化时按 `model.parameters()` 的**逆序**（即从输出层向输入层）将参数梯度划分为若干固定容量上限的连续内存桶（`bucket_cap_mb`，默认 `25 MB`），并为每个参数的 `AccumulateGrad` 节点注册反向完成钩子（Autograd Hook）。反向传播期间，每当某层参数的梯度计算就绪，钩子将其复制到对应 Bucket 并将桶内待就绪计数器减 1；**一旦该桶计数器归零（桶满），无需等待前层算完，立即在 NCCL 流上异步发射该桶的 `AllReduce`**。
- **计算流与通信流双流并发（图 2 区域 A）**：朴素串行模式必须等 `L4 → L3` 与 `L2 → L1` 全部算完才开始 `AllReduce`，GPU 计算单元在通信期间全程空转。而 DDP 同时启用**计算流**（Compute Stream）与 **NCCL 通信流（NCCL Stream）**：当计算流刚完成步骤 ① 后层 `L4 → L3` 的反向求导并填满 `Bucket 1` 时，通信流立即并行启动 `Bucket 1 AllReduce`；与此同时，计算流继续执行步骤 ② 前层 `L2 → L1` 的反向计算。后层梯度的网络传输被隐藏在前层反向计算的时间窗口内（节省耗时 $\Delta t$），只有最后一个分桶（步骤 ③ `Bucket 2 AllReduce`）暴露在步骤 ④ `Optimizer 更新`之前。
- **系统收益与不变边界（图 2 区域 C）**：逆序分桶改变的是通信发生的时间窗口与消息粒度（配合 `no_sync()` 还可在梯度累积期间按需跳过钩子触发），从而大幅压缩每步暴露的通信延迟；但它不改变单步总通信量（仍为 $2\Psi \cdot \frac{N-1}{N}$ 个元素）与单卡模型状态显存（仍为 $16\Psi\text{ Bytes}$）。

::: details 点击展开：算法 1（DDP 逆序分桶构建与反向钩子异步同步伪代码）
> **算法 1：DDP 逆序分桶与 Autograd 钩子异步 AllReduce 调度**（来源：[Li et al., PyTorch Distributed, VLDB 2020](https://arxiv.org/abs/2006.15704)）
> - **输入**：模型参数列表 $P = [p_1, p_2, \dots, p_M]$，分桶容量上限 $C_{\text{bucket}}$（默认 $25\text{ MB}$），进程数 $N$
> - **输出**：完成全局平均同步的各参数梯度 $\{p_m.\text{grad}\}_{m=1}^M$
>
> 1. **初始化阶段（构造 DDP 时执行一次）**：
> 2. 将 Rank 0 的参数 $P$ 与缓冲区通过 $\text{Broadcast}$ 同步至全部 $N$ 个进程
> 3. 按参数逆序 $[p_M, p_{M-1}, \dots, p_1]$ 遍历，将参数按字节累加打包为分桶序列 $\mathcal{B} = [B_1, B_2, \dots, B_K]$，满足每桶体积 $\le C_{\text{bucket}}$
> 4. 为每个参数 $p_m \in B_k$ 的 `AccumulateGrad` 节点注册反向完成回调函数 $\text{Hook}(p_m, B_k)$
> 5. **每个训练迭代步的反向传播阶段**：
> 6. 将所有分桶的待就绪参数计数器重置为桶内参数个数：$\text{pending}(B_k) \leftarrow |B_k|$
> 7. **for** 反向计算流（Compute Stream）按图拓扑逆序算出某参数梯度 $p_m.\text{grad}$ **do**
> 8. &emsp;触发回调 $\text{Hook}(p_m, B_k)$：将 $p_m.\text{grad}$ 写入分桶 $B_k$ 的预分配扁平连续缓冲区，并令 $\text{pending}(B_k) \leftarrow \text{pending}(B_k) - 1$
> 9. &emsp;**if** $\text{pending}(B_k) = 0$ **then**
> 10. &emsp;&emsp;在 NCCL 通信流上令该流等待计算流完成当前桶梯度写入事件（CUDA Event）
> 11. &emsp;&emsp;在 NCCL 通信流上异步发射 $\text{AllReduce}(B_k, \text{op}=\text{AVG})$，计算流继续向更前层推进
> 12. &emsp;**end if**
> 13. **end for**
> 14. 在 `loss.backward()` 返回前，计算流等待全部 $K$ 个分桶的异步 $\text{AllReduce}$ 完成事件，并将扁平缓冲区视图写回各 $p_m.\text{grad}$
> 15. **return** $\{p_m.\text{grad}\}_{m=1}^M$
:::

#### 梯度累积与 no_sync 上下文

当单卡显存无法容纳较大的微批次 $b$ 时，训练常采用**梯度累积（Gradient Accumulation）**：连续执行 $K_{\text{acc}}$ 个微步的前向与反向传播，将梯度在本地累加，直到第 $K_{\text{acc}}$ 步才调用一次 `optimizer.step()`。

由于 DDP 的 `AllReduce` 是由 `loss.backward()` 内部的 Autograd 钩子自动触发的，若直接循环调用 $K_{\text{acc}}$ 次 `backward()`，每个微步都会触发一次全网 `AllReduce`。然而根据加法分配律，「先在本地累加 $K_{\text{acc}}$ 步梯度、最后做 1 次跨卡平均」与「每步都做跨卡平均、再累加 $K_{\text{acc}}$ 次」严格相等。因此，工程上必须在前 $K_{\text{acc}} - 1$ 个微步使用 `with model.no_sync():` 上下文临时挂起 Autograd 钩子，仅在第 $K_{\text{acc}}$ 个微步放行 `AllReduce`，将跨卡通信频率与总流量直接降低至 $\frac{1}{K_{\text{acc}}}$。

::: details 点击展开：DDP 配合 `no_sync()` 梯度累积的标准代码模式与流量核算
```python
import torch
from contextlib import nullcontext

# 设梯度累积步数为 K_acc = 4
grad_accum_steps = 4
optimizer.zero_grad(set_to_none=True)

for micro_step, (inputs, targets) in enumerate(dataloader):
    # 前 K_acc - 1 个微步进入 model.no_sync() 挂起梯度 AllReduce 钩子
    # 仅在最后一个微步（(micro_step + 1) % grad_accum_steps == 0）放行 AllReduce
    is_sync_step = (micro_step + 1) % grad_accum_steps == 0
    sync_context = nullcontext() if is_sync_step else model.no_sync()

    with sync_context:
        outputs = model(inputs)
        # 损失预先除以累积步数，保证 K_acc 步累加后的梯度与大批次平均损失梯度一致
        loss = criterion(outputs, targets) / grad_accum_steps
        loss.backward()  # 仅当 is_sync_step 为 True 时，才在 NCCL 流上触发分桶 AllReduce

    if is_sync_step:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

**通信流量对比分析**：
- **未使用 `no_sync()`**：每 $4$ 个微步触发 $4$ 次全量梯度 `AllReduce`，7B 模型单卡累计发送 $4 \times 24.50\text{ GB} = 98.0\text{ GB}$。
- **使用 `no_sync()`**：前 $3$ 个微步零跨卡通信，仅第 $4$ 个微步发送 $24.50\text{ GB}$，在跨机低带宽网络下大幅消除通信等待。
:::

### DDP 的适用边界与 16Ψ 显存墙

**DDP 要求所有进程在反向传播中严格触发相同的分桶通信，且因为每张 GPU 都必须完整存放 $16\Psi$ 字节的模型状态（7B 模型达 112 GB），加再多卡也无法突破单卡显存容量上限。**

把 DDP 投入大模型训练时，会遇到两道明确的工程边界：

1. **动态控制流引发的分桶死锁（Bucket Hang）**：回顾图 2 区域 B，每个 Bucket 必须等桶内所有参数的梯度计数器全部归零才会发射 `AllReduce`。若模型前向传播存在条件分支，导致 `Rank 0` 跳过了某参数 $p_m$ 而 `Rank 1` 执行了 $p_m$，则 `Rank 0` 上该分桶计数器永远无法归零、不会发起 `AllReduce`，而 `Rank 1` 已发起该桶的 `AllReduce` 并在集合通信屏障处无限期等待 `Rank 0`，最终导致全集群超时死锁。虽然开启 `DDP(model, find_unused_parameters=True)` 可让框架在每次前向后遍历求导图跳过未用参数，但图遍历会带来额外的 CPU 同步开销，大模型训练中应优先保持各卡计算图静态一致。
2. **无法摊薄的 $16\Psi$ 单卡模型状态显存墙**：这是 DDP 最根本的物理限制。在标准混合精度训练（[PyTorch AMP](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html) + AdamW 优化器）中，除掉前向激活值，每张 GPU 必须常驻显存的**静态模型状态**（Model States）包含四项：
   - **`BF16` / `FP16` 模型参数（Parameters）**：前向与反向矩阵乘直接读取的半精度权重，占 $2\Psi\text{ Bytes}$。
   - **`BF16` / `FP16` 参数梯度（Gradients）**：反向传播产出的半精度梯度，占 $2\Psi\text{ Bytes}$。
   - **`FP32` 优化器主权重（Master Weights）**：防止半精度下微小更新量 `lr * grad` 在加法中因尾数位不足而下溢归零，占 $4\Psi\text{ Bytes}$。
   - **`FP32` AdamW 一阶与二阶动量（$m_t, v_t$）**：各占 $4\Psi\text{ Bytes}$，合占 $8\Psi\text{ Bytes}$。

把主权重与一、二阶动量统称为**优化器状态（Optimizer States，共 $12\Psi\text{ Bytes}$）**，DDP 下每张 GPU 持久占用的静态模型状态显存恒为 $2\Psi + 2\Psi + 12\Psi = 16\Psi\text{ Bytes}$。代入 7B 模型基准（$\Psi = 7 \times 10^9$）：

| 模型状态分项 | 精度格式 | 单参数字节数 | 通用显存公式 | 7B 模型单卡占用（十进制 GB） | 7B 模型单卡占用（二进制 GiB） | 占模型状态比例 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 模型参数（Parameters） | `BF16` / `FP16` | $2\text{ B}$ | $2\Psi$ | $14.0\text{ GB}$ | $13.04\text{ GiB}$ | $12.5\%$ |
| 参数梯度（Gradients） | `BF16` / `FP16` | $2\text{ B}$ | $2\Psi$ | $14.0\text{ GB}$ | $13.04\text{ GiB}$ | $12.5\%$ |
| 优化器主权重（Master Weights） | `FP32` | $4\text{ B}$ | $4\Psi$ | $28.0\text{ GB}$ | $26.08\text{ GiB}$ | $25.0\%$ |
| 优化器一阶动量（$m_t$） | `FP32` | $4\text{ B}$ | $4\Psi$ | $28.0\text{ GB}$ | $26.08\text{ GiB}$ | $25.0\%$ |
| 优化器二阶动量（$v_t$） | `FP32` | $4\text{ B}$ | $4\Psi$ | $28.0\text{ GB}$ | $26.08\text{ GiB}$ | $25.0\%$ |
| **DDP 单卡模型状态合计** | **混合精度** | **$16\text{ B}$** | **$16\Psi$** | **$112.0\text{ GB}$** | **$104.31\text{ GiB}$** | **$100.0\%$** |

这张账本直接点明了 DDP 的天花板：<mark>仅静态模型状态一项，7B 模型在单卡上就固定消耗 $112.0\text{ GB}$（$104.31\text{ GiB}$）显存，其中优化器状态独占 $75\%$（$84.0\text{ GB}$），直接超出单卡 80 GB 显存容量上限</mark>；而且在 DDP 架构下，哪怕把卡数 $N$ 从 8 加到 512，每张卡上的这 $112.0\text{ GB}$ 冗余副本也不会减少一字节。

## 训练状态分片：ZeRO 与 FSDP

既然 DDP 撞上单卡显存墙的根源是「所有 $N$ 张 GPU 都一模一样地冗余保存了 $16\Psi$ 的完整模型状态」，那么在保持数据并行「按样本切分批次」的前提下，能不能把这 $16\Psi$ 的优化器状态、梯度和参数切碎分摊到 $N$ 张卡上，让每张卡只存 $\frac{1}{N}$？

为了避免把算法原理和具体框架实现混为一谈，本章先完整拆解微软 DeepSpeed 提出的 **ZeRO**（零冗余优化器）三阶段算法脉络，随后再单独介绍 PyTorch 官方将该算法落地的原生组件 **FSDP（全分片数据并行）**。

### ZeRO 状态分片原理

**零冗余优化器（ZeRO）通过将跨卡重复存储的模型状态改为跨卡均匀分片存储，按「优化器状态 $\to$ 梯度 $\to$ 参数」三个递进阶段，将单卡模型状态显存从恒定的 $16\Psi$ 逐步削减至 $\frac{16\Psi}{N}$。**

**零冗余优化器（Zero Redundancy Optimizer, ZeRO）**（由微软团队在 [Rajbhandari et al., SC20](https://arxiv.org/abs/1910.02054) 原论文中提出，详见 [DeepSpeed ZeRO Tutorial](https://www.deepspeed.ai/tutorials/zero/)）的核心洞察非常直接：在数据并行训练中，所有 $N$ 张卡上的模型状态完全相同，存 $N$ 份一模一样的副本纯粹是为了避免通信；但事实上，**没有任何一张卡需要在所有时刻同时持有所有层的完整参数、完整梯度与完整优化器状态**。

原论文将模型状态显存冗余的消除过程划分为三个递进阶段：$P_{\text{os}}$（**ZeRO-1**，仅分片优化器状态）、$P_{\text{os+g}}$（**ZeRO-2**，分片优化器状态 + 梯度）与 $P_{\text{os+g+p}}$（**ZeRO-3**，分片优化器状态 + 梯度 + 参数）。

![ZeRO 原论文中的三阶段模型状态分片与显存通信对比](/images/distributed-parallel/data-parallel/zero-memory-stages-official.png)

*图 3：ZeRO 原论文中的基线数据并行（Baseline，即 DDP）与三个递进分片阶段（$P_{\text{os}}$、$P_{\text{os+g}}$、$P_{\text{os+g+p}}$）的显存分布、计算公式及通信量倍率对照。来源：[Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (SC20)](https://arxiv.org/abs/1910.02054)。*

对照图 3 从上到下的四行结构（图中 $K=12$ 对应混合精度 Adam 优化器状态每参数 $12\text{ Bytes}$，$N_d$ 即数据并行卡数 $N$）：
- **第一行（Baseline，传统 DDP）**：每张卡（$\text{gpu}_0 \dots \text{gpu}_{N-1}$）都完整保存蓝色参数条（$2\Psi$）、橙色梯度条（$2\Psi$）与最宽的绿色优化器状态条（$K\Psi = 12\Psi$），单卡显存恒为 $(2 + 2 + K)\Psi = 16\Psi$。
- **第二行（$P_{\text{os}}$，ZeRO-1）**：把占显存大头（$75\%$）的绿色优化器状态条竖着切为 $N_d$ 份，每张卡只存属于自己的 $\frac{1}{N_d}$ 绿条；蓝色参数和橙色梯度仍完整保留。单卡显存降至 $2\Psi + 2\Psi + \frac{12\Psi}{N_d}$，通信量维持 `1x`（与 DDP 完全相同）。
- **第三行（$P_{\text{os+g}}$，ZeRO-2）**：在切分绿色优化器状态的基础上，把橙色梯度条也竖着切为 $N_d$ 份，每卡只留 $\frac{1}{N_d}$ 的梯度与优化器状态；仅蓝色参数保持完整。单卡显存进一步降至 $2\Psi + \frac{14\Psi}{N_d}$，通信量依然维持 `1x`。
- **第四行（$P_{\text{os+g+p}}$，ZeRO-3）**：连同蓝色参数条一并切为 $N_d$ 份，每张卡在任何静态时刻都只保存 $\frac{1}{N_d}$ 的参数、梯度与优化器状态。<mark>单卡静态模型状态显存随卡数 $N_d$ 线性降至 $\frac{16\Psi}{N_d}$，代价是单步通信量上升至基线的 `1.5x`（即从 $2\Psi$ 增至 $3\Psi$）</mark>。

### ZeRO 三个阶段的执行机制

**ZeRO-1 与 ZeRO-2 仅通过把 DDP 的单次 AllReduce 拆分为 ReduceScatter 与 AllGather，就零通信增量地消除了优化器与梯度冗余；ZeRO-3 则通过逐层「按需 AllGather 拼装参数、算完立即释放」把参数冗余也彻底消除。**

为什么图 3 中 ZeRO-1 和 ZeRO-2 砍掉了超过四分之三的显存，通信量却维持 `1x`（$2\Psi$）一字节未增，直到 ZeRO-3 通信量才变成 `1.5x`（$3\Psi$）？下面为 ZeRO-1、ZeRO-2、ZeRO-3 分别配一张单步执行图，逐一拆解它们的运行过程。

#### ZeRO-1：优化器状态分片

在 **ZeRO-1（$P_{\text{os}}$）** 中，我们将模型的所有参数索引均匀划分为 $N$ 个分片（Shard $0 \dots N-1$）。规定 `Rank k` 只负责维护第 $k$ 片参数的 `FP32` 优化器状态（主权重、一阶动量 $m_t$、二阶动量 $v_t$，占 $\frac{12\Psi}{N}\text{ Bytes}$），但每张卡依然在显存中保存完整的 `BF16` 参数（$2\Psi$）与完整的 `BF16` 梯度缓冲区（$2\Psi$）。

![ZeRO-1（优化器状态分片）的单卡显存构成与单步四阶段执行链路](/images/distributed-parallel/data-parallel/zero1-lifecycle.svg)

*图 4：ZeRO-1（$P_{\text{os}}$）的显存构成（区域 A）与单步四阶段执行链路（区域 B）。通过将 DDP 的一次 `AllReduce`（$2\Psi$）拆分为梯度 `ReduceScatter`（$\Psi$）与参数 `AllGather`（$\Psi$），实现零通信增量的优化器状态分片。*

对照图 4 右栏（区域 B）的四个步骤，ZeRO-1 的一个训练步按如下流程运转：
1. **步骤 ①（前向传播与反向求导，通信量 $0$）**：由于每张卡都存有完整的 `BF16` 参数（$2\Psi$），各卡直接用本地微批次算完整个前向传播与反向传播，在本地显存中算出完整的梯度张量 $G$（大小 $2\Psi$）。
2. **步骤 ②（反向结束时对梯度执行 `ReduceScatter`，通信量 $+\Psi$）**：在 DDP 中，此时会对梯度做一次完整的 `AllReduce`（通信量 $2\Psi$）让每张卡都拿到全部平均梯度。但在 ZeRO-1 中，既然 `Rank k` 只需要更新第 $k$ 片参数，它根本不需要其他 $N-1$ 片参数的梯度！因此各卡只执行 `AllReduce` 的前半段——**`ReduceScatter`**（单卡通信量仅为 $\Psi$ 个元素），跨卡对梯度求和取平均后，让 `Rank k` 只收回第 $k$ 片参数的全局平均梯度 $\bar{G}^{(k)}$（大小 $\frac{2\Psi}{N}$）。
3. **步骤 ③（本地分片优化器更新，通信量 $0$）**：`Rank k` 使用刚收到的 $\frac{1}{N}$ 平均梯度 $\bar{G}^{(k)}$，在本地更新自己保管的那 $\frac{1}{N}$ `FP32` 主权重与动量状态（$\frac{12\Psi}{N}$），并将更新后的主权重降精度写回本地的第 $k$ 片 `BF16` 参数 $W^{(k)}$（大小 $\frac{2\Psi}{N}$）。
4. **步骤 ④（优化器步末尾对参数执行 `AllGather`，通信量 $+\Psi$）**：为了准备下一轮迭代的前向传播，所有卡在优化器更新完成后执行一次 **`AllGather`**（单卡通信量为 $\Psi$ 个元素），将各自刚更新好的第 $k$ 片 `BF16` 参数广播收集给其余所有卡，拼回完整的 `BF16` 参数（$2\Psi$）。

核算 ZeRO-1 的总账：单卡静态显存从 $16\Psi$ 降至 $4\Psi + \frac{12\Psi}{N}$（7B 模型在 $N=8$ 下从 $112.0\text{ GB}$ 降至 $38.5\text{ GB}$）；而单步总通信量为步骤 ② 的 $\Psi$ 加上步骤 ④ 的 $\Psi$，合计 **$2\Psi$ 个元素**，与 DDP 的单次 `AllReduce` 完全相等。

#### ZeRO-2：梯度与优化器状态分片

观察图 4 左栏（区域 A）可以发现，ZeRO-1 虽然只更新 $\frac{1}{N}$ 的参数，但在反向传播过程中仍然在每张卡上为全部参数分配了完整的 $2\Psi$ 梯度显存（7B 模型占 $14.0\text{ GB}$），直到反向全部结束才做 `ReduceScatter`。**ZeRO-2**（$P_{\text{os+g}}$）针对这一浪费做了进一步优化：**把梯度的 `ReduceScatter` 提前到反向传播逐层计算的过程中，算完一层就立刻归约并当场释放非本地梯度**。

![ZeRO-2（梯度与优化器状态分片）的单卡显存构成与单步四阶段执行链路](/images/distributed-parallel/data-parallel/zero2-lifecycle.svg)

*图 5：ZeRO-2（$P_{\text{os+g}}$）的显存构成（区域 A）与单步四阶段执行链路（区域 B）。反向传播逐层执行 `ReduceScatter` 并当场释放非本地梯度，使常驻梯度显存也降至 $\frac{2\Psi}{N}$。*

对照图 5 右栏（区域 B）的四个步骤，ZeRO-2 的运行流程如下：
1. **步骤 ①（前向传播，通信量 $0$）**：每张卡依然常驻完整的 `BF16` 参数（$2\Psi$），无需任何跨卡通信即可独立算完前向传播。
2. **步骤 ②（反向逐层求导 + 即时 `ReduceScatter` 与释放，通信量 $+\Psi$）**：这是 ZeRO-2 区别于 ZeRO-1 的核心步骤。反向传播从最后一层往前推，每当某一层（或某一个分桶，该层参数属于 `Rank k` 负责的分片）的梯度计算完毕，**立即对该层梯度发起 `ReduceScatter`**，将跨卡平均后的梯度汇聚到负责该分片的 `Rank k` 上；一旦 `ReduceScatter` 完成，**其余所有 $N-1$ 张卡立即释放该层梯度的显存缓冲区**！如此逐层往前推进，整趟反向传播走完时，每张卡的显存里只留下了自己负责的那 $\frac{1}{N}$ 平均梯度分片（$\frac{2\Psi}{N}$），全程累计通信量依然是一次全模型规模的 `ReduceScatter`（$\Psi$ 个元素）。
3. **步骤 ③（本地分片优化器更新，通信量 $0$）**：与 ZeRO-1 相同，`Rank k` 用本地保留的 $\frac{2\Psi}{N}$ 梯度分片，更新本地持有的 $\frac{12\Psi}{N}$ `FP32` 优化器状态与 $\frac{2\Psi}{N}$ `BF16` 参数分片。
4. **步骤 ④（优化器步末尾对参数执行 `AllGather`，通信量 $+\Psi$）**：各卡通过一次参数 `AllGather`（通信量 $\Psi$ 个元素）同步更新后的参数分片，恢复完整 `BF16` 参数（$2\Psi$）。

核算 ZeRO-2 的总账：<mark>单卡模型状态显存进一步降至 $2\Psi + \frac{2\Psi + 12\Psi}{N} = 2\Psi + \frac{14\Psi}{N}$（7B 模型在 $N=8$ 下从 $112.0\text{ GB}$ 骤降至 $26.25\text{ GB}$，省去 $76.6\%$ 显存），而单步总通信量依然维持 $\Psi + \Psi = 2\Psi$ 零增长</mark>。

#### ZeRO-3：参数、梯度与优化器全分片

当模型参数量继续增大（如 30B、70B 甚至上千亿参数），连 ZeRO-2 中每张卡常驻的那一份完整 `BF16` 参数（$2\Psi$）加上激活值都会撑爆单卡显存。此时必须启用 **ZeRO-3（$P_{\text{os+g+p}}$）**：连同 `BF16` 模型参数也按 $\frac{1}{N}$ 切分，每张卡在静态时刻仅保管 $\frac{2\Psi}{N}$ 的参数、$\frac{2\Psi}{N}$ 的梯度与 $\frac{12\Psi}{N}$ 的优化器状态；当计算需要用到某一层的完整参数时，再**按需通过 `AllGather` 临时拼出来、算完该层立刻扔掉**。

![ZeRO-3（全状态分片）的逐层按需组装与用完即弃生命周期](/images/distributed-parallel/data-parallel/zero3-lifecycle.svg)

*图 6：ZeRO-3（$P_{\text{os+g+p}}$）单个层（或分片单元）在阶段 1（前向传播）、阶段 2（反向传播）与阶段 3（分片优化器更新）中的完整显存与通信生命周期。*

对照图 6 的三个阶段与编号 ①–⑨，ZeRO-3 在单个训练步内按如下链路运转：
- **阶段 1：前向传播（单卡通信量 $\Psi$）**
  - **步骤 ①（常驻分片）**：初始状态下，每张卡仅持久保存自己负责的 $\frac{1}{N}$ 参数分片（显存占用 $\frac{2\Psi}{N}\text{ Bytes}$）。
  - **步骤 ②（逐层前向 `AllGather`）**：准备计算第 $l$ 层前，各卡发起一次 `AllGather`，从其余 $N-1$ 张卡收集分片，在临时缓冲区拼出第 $l$ 层的完整 `BF16` 权重（通信量为该层参数量 $\Psi_l$）。
  - **步骤 ③（前向计算与异步预取）**：计算流使用完整权重完成第 $l$ 层前向计算，同时通信流并行预取（Prefetch）第 $l+1$ 层的参数分片以隐藏通信耗时。
  - **步骤 ④（用完即弃）**：第 $l$ 层前向算子一结束，**立即释放刚拼出来的 $\frac{N-1}{N}$ 非本地参数分片**，使该层权重显存瞬间回落至 $\frac{2\Psi_l}{N}$。所有层依次走完前向，共发生一次全模型规模的参数 `AllGather`（通信量 $\sum_l \Psi_l = \Psi$）。
- **阶段 2：反向传播（单卡通信量 $2\Psi$）**
  - **步骤 ⑤（逐层反向 `AllGather`）**：反向传播逆序回到第 $l$ 层时，由于前向结束后完整权重已在步骤 ④ 被释放，各卡必须**再次发起一次 `AllGather`** 重新拼出第 $l$ 层的完整权重（通信量 $+\Psi_l$）。
  - **步骤 ⑥（计算本地完整梯度）**：利用重组的完整权重与前向保存的激活值，算出第 $l$ 层在本地微批次上的完整参数梯度。
  - **步骤 ⑦（梯度 `ReduceScatter`）**：紧接着对第 $l$ 层梯度执行 `ReduceScatter`（通信量 $+\Psi_l$），一步完成跨卡梯度求平均与分片投递。
  - **步骤 ⑧（双释放）**：立即释放第 $l$ 层的完整临时权重与非本地梯度，每张卡仅留下属于自己的 $\frac{1}{N}$ 梯度分片（$\frac{2\Psi_l}{N}\text{ Bytes}$）。所有层走完反向，共发生一次全模型参数 `AllGather`（$\Psi$）与一次全模型梯度 `ReduceScatter`（$\Psi$）。
- **阶段 3：分片更新与总账对账（通信量 $0$）**
  - **步骤 ⑨（本地优化器步）**：每张卡仅用本地收集齐的 $\frac{2\Psi}{N}$ 梯度，原地更新本地持有的 $\frac{12\Psi}{N}$ `FP32` 优化器状态，并将更新后的主权重降精度写回本地的 $\frac{2\Psi}{N}$ `BF16` 参数分片。注意：由于下一轮迭代的前向传播在步骤 ② 本就会逐层执行 `AllGather`，**ZeRO-3 在优化器步末尾不再需要执行参数广播**。

将图 6 三个阶段的通信操作相加，ZeRO-3 单步单卡的总通信字节数 $V_{\text{ZeRO-3}}$ 为：

$$V_{\text{ZeRO-3}} = \underbrace{2\Psi \cdot \frac{N-1}{N}}_{\text{前向参数 AllGather}} + \underbrace{2\Psi \cdot \frac{N-1}{N}}_{\text{反向参数 AllGather}} + \underbrace{2\Psi \cdot \frac{N-1}{N}}_{\text{反向梯度 ReduceScatter}} = 6\Psi \cdot \frac{N-1}{N} \text{ Bytes} \quad (\text{按参数元素计为 } 3\Psi) \tag{4}$$

现在我们将基线 DDP 与 **ZeRO-1、ZeRO-2、ZeRO-3** 三个阶段的分片对象、通信时机、显存公式以及在 **7B 模型（$\Psi = 7 \times 10^9$）、$N = 8$ 卡**下的具体数值汇总为一张对照总表：

| 方案阶段 | 跨卡分片（切为 $\frac{1}{N}$）的状态 | 单卡完整保留的状态 | 单卡模型状态显存公式 | 7B 模型单卡状态显存（$N=8$） | 单步发生的集合通信原语与时机 | 单步单卡通信量（元素 / 7B 字节） | 相对 DDP 通信倍率 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| **Baseline（DDP）** | 无（全部完整复制） | 参数 + 梯度 + 优化器 | $2\Psi + 2\Psi + 12\Psi = 16\Psi$ | $112.0\text{ GB}$（$104.31\text{ GiB}$） | 反向时 1 次梯度 `AllReduce` | $2\Psi$（$24.50\text{ GB}$） | $1.0\times$ |
| **ZeRO-1（$P_{\text{os}}$）** | 优化器状态（$\frac{12\Psi}{N}$） | 参数（$2\Psi$）+ 梯度（$2\Psi$） | $4\Psi + \frac{12\Psi}{N}$ | $38.5\text{ GB}$（$35.86\text{ GiB}$） | 反向末 1 次梯度 `ReduceScatter` + 更新后 1 次参数 `AllGather` | $2\Psi$（$24.50\text{ GB}$） | $1.0\times$ |
| **ZeRO-2（$P_{\text{os+g}}$）** | 优化器（$\frac{12\Psi}{N}$）+ 梯度（$\frac{2\Psi}{N}$） | 仅参数（$2\Psi$） | $2\Psi + \frac{14\Psi}{N}$ | $26.25\text{ GB}$（$24.45\text{ GiB}$） | 反向逐层梯度 `ReduceScatter`（即算即释）+ 更新后 1 次参数 `AllGather` | $2\Psi$（$24.50\text{ GB}$） | $1.0\times$ |
| **ZeRO-3（$P_{\text{os+g+p}}$）** | 参数 + 梯度 + 优化器全分片 | 无（仅算当前层时临时拼出 $2\Psi_{\text{layer}}$） | $\frac{16\Psi}{N} + 2\Psi_{\text{layer}}$ | $14.0\text{ GB}$（$13.04\text{ GiB}$）+ 单层缓冲 | 前向逐层参数 `AllGather` + 反向逐层参数 `AllGather` + 反向逐层梯度 `ReduceScatter` | $3\Psi$（$36.75\text{ GB}$） | $1.5\times$ |

::: details 点击展开：算法 2（ZeRO-3 带前向与反向异步预取的逐层执行伪代码）
> **算法 2：ZeRO-3 逐层按需分片重组与异步预取（Prefetching）**（来源：[Rajbhandari et al., SC20](https://arxiv.org/abs/1910.02054) 与 [Zhao et al., VLDB 2023](https://arxiv.org/abs/2304.11277)）
> - **输入**：划分为 $L$ 个分片单元的模型 $[U_1, U_2, \dots, U_L]$，本卡持有的分片参数 $\{W_l^{(k)}\}_{l=1}^L$ 与分片优化器状态 $\{O_l^{(k)}\}_{l=1}^L$，本地微批次输入 $X_1$
> - **输出**：更新后的本地参数分片 $\{W_l^{(k)}\}_{l=1}^L$ 与优化器状态 $\{O_l^{(k)}\}_{l=1}^L$
>
> 1. **前向传播阶段（Forward Pass）**：
> 2. 在通信流上发射首层同步收集：$W_1 \leftarrow \text{AllGather}(W_1^{(k)})$
> 3. **for** $l = 1$ **to** $L$ **do**
> 4. &emsp;**if** $l < L$ **then** 在通信流上异步预取下一层：$W_{l+1} \leftarrow \text{AsyncAllGather}(W_{l+1}^{(k)})$ **end if**
> 5. &emsp;计算流等待 $W_l$ 就绪，执行前向计算：$X_{l+1} \leftarrow U_l.\text{forward}(X_l; W_l)$
> 6. &emsp;立即释放非本地参数缓冲 $\text{Free}(W_l \setminus W_l^{(k)})$，显存回落至 $|W_l^{(k)}| = \frac{2\Psi_l}{N}$
> 7. **end for**
> 8. **反向传播阶段（Backward Pass）**：
> 9. 在通信流上发射末层权重收集：$W_L \leftarrow \text{AllGather}(W_L^{(k)})$
> 10. **for** $l = L$ **downto** $1$ **do**
> 11. &emsp;**if** $l > 1$ **then** 在通信流上异步预取前一层权重：$W_{l-1} \leftarrow \text{AsyncAllGather}(W_{l-1}^{(k)})$ **end if**
> 12. &emsp;计算流等待 $W_l$ 就绪，计算本层激活梯度与完整权重梯度：$(dX_l, G_l) \leftarrow U_l.\text{backward}(dX_{l+1}; X_l, W_l)$
> 13. &emsp;在通信流上异步发射梯度归约散播：$G_l^{(k)} \leftarrow \text{AsyncReduceScatter}(G_l, \text{op}=\text{AVG})$
> 14. &emsp;立即释放完整权重 $W_l$ 与完整梯度 $G_l$，仅保留本卡梯度分片 $G_l^{(k)}$
> 15. **end for**
> 16. **分片优化器更新阶段（Optimizer Step）**：
> 17. 计算流等待所有层的 $G_l^{(k)}$ 完成，在本地更新 $(W_l^{(k)}, O_l^{(k)}) \leftarrow \text{AdamWStep}(W_l^{(k)}, G_l^{(k)}, O_l^{(k)})$
> 18. **return** $\{W_l^{(k)}\}_{l=1}^L, \{O_l^{(k)}\}_{l=1}^L$
:::

### PyTorch FSDP 与工程边界

**全分片数据并行（FSDP）是 PyTorch 官方对 ZeRO-2 与 ZeRO-3 算法的原生工程实现；在生产训练中需结合跨机带宽选择混合分片（HSDP），并注意 ZeRO/FSDP 均不削减前向激活值显存。**

理解了 ZeRO 的三个阶段后，**PyTorch FSDP（Fully Sharded Data Parallel）**（详见 [Zhao et al., VLDB 2023](https://arxiv.org/abs/2304.11277) 与 [PyTorch FSDP2 Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)）的定位就非常清晰了：**ZeRO 是 DeepSpeed 提出的状态分片算法，而 FSDP 是 PyTorch 官方将该算法直接内建到 `torch.distributed.fsdp` 中的原生模块**。它的分片策略（`ShardingStrategy`）与 ZeRO 各阶段严格一一对应：

| PyTorch FSDP 分片策略 | 对应的 ZeRO 算法阶段 | 底层行为与适用场景 |
| :--- | :--- | :--- |
| `NO_SHARD` | Baseline（等价 DDP） | 参数、梯度、优化器状态均不分片，用于代码调试对照 |
| `SHARD_GRAD_OP` | **ZeRO-2（$P_{\text{os+g}}$）** | 分片梯度与优化器状态，参数在前向后不释放（通信量 $2\Psi$），适合中等规模模型 |
| `FULL_SHARD`（默认） | **ZeRO-3（$P_{\text{os+g+p}}$）** | 参数、梯度、优化器状态全分片，前向与反向均按需 `AllGather`（通信量 $3\Psi$），省显存能力最强 |
| `HYBRID_SHARD`（HSDP） | **机内 ZeRO-3 + 机间 DDP** | 机内 8 卡走高带宽 NVLink 执行 ZeRO-3 全分片，跨机之间走低流量 DDP 梯度 `AllReduce`，多机大模型首选 |

在 PyTorch 2.x 演进中，FSDP 进一步从第一代模块包装器 **FSDP1**（将子模块内所有参数拍平拼接为一个一维 `FlatParameter`）升级为新一代 **FSDP2**（`torch.distributed.fsdp.fully_shard`）：FSDP2 基于 PyTorch 统一的分布式张量 **`DTensor`** 抽象，对每个 `nn.Parameter` 独立按第 0 维做**逐参数分片（Per-Parameter Sharding）**，消除了拼接截断与 CUDA 缓存分配器碎片，并能直接与 `DeviceMesh`、张量并行（TP）和 `torch.compile` 无缝组合。

在工程上应用 ZeRO 与 FSDP 时，需牢记两条物理边界：
1. **按显存缺口阶梯选型，不盲目跨级开 ZeRO-3 / `FULL_SHARD`**：如果单卡显存在开启 ZeRO-2（`SHARD_GRAD_OP`）后已能装下模型与激活值，就不应开启 ZeRO-3，以免白白多付 $50\%$（从 $2\Psi$ 增至 $3\Psi$）的参数 `AllGather` 通信流量。
2. **ZeRO 与 FSDP 不切分前向激活值（Activations）**：无论开启哪一级 ZeRO，每张卡在处理本地微批次 $b$ 时，前向传播保存下来供反向求导使用的中间激活值显存 $M_{\text{act}} \propto b \cdot S \cdot L \cdot d_{\text{model}}$ 一字节都不会减少。面对长上下文序列（如 $S \ge 32\text{K}$）导致的激活值显存爆炸，必须在数据并行之上叠加**激活重计算（Activation Checkpointing）**、**张量并行**（TP）或**上下文序列并行（CP）**（详见 [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)）。

::: details 点击展开：PyTorch FSDP2（`fully_shard`）配合 `DeviceMesh` 的标准训练初始化代码
```python
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

# 1. 初始化一维数据并行设备网格（DeviceMesh），管理 8 张 GPU 的通信组
dp_mesh = init_device_mesh("cuda", (8,))

# 2. 定义混合精度策略：前向/反向 AllGather 的计算参数用 BF16，ReduceScatter 梯度归约用 BF16
mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
)

# 3. 自底向上逐层对每个 TransformerBlock 调用 fully_shard（构成独立的 ZeRO-3 预取与释放单元）
for layer in model.layers:
    fully_shard(layer, mesh=dp_mesh, mp_policy=mp_policy)

# 4. 最后对根模型调用 fully_shard，将其余顶层参数（Embedding、LM Head、Final Norm）纳管为根分片组
fully_shard(model, mesh=dp_mesh, mp_policy=mp_policy)

# 5. 在 fully_shard 之后构造优化器：此时 model.parameters() 已全部就地转换为 1/8 大小的 DTensor 分片
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
```

**代码机制要点说明**：
- **自底向上包装顺序**：先对内层 `layer` 调用 `fully_shard`，再对外层 `model` 调用 `fully_shard`。已被内层纳管的参数会自动从外层根分组中排除，确保前向与反向按单个 `TransformerBlock` 粒度执行 `AllGather` 与用完即弃。
- **优化器创建时机**：必须在完成 `fully_shard` 后再实例化 `AdamW`，使优化器只为本地 $\frac{1}{8}$ 的 `DTensor` 分片分配 `FP32` 主权重与动量状态。
:::

## 推理阶段的数据并行

现在彻底切换到**在线推理服务**（Inference Serving）场景。在推理阶段，前文训练部分讨论的反向传播、参数梯度（$2\Psi$）与 AdamW 优化器状态（$12\Psi$）全部不复存在，GPU 显存仅由两部分组成：**只读的模型权重**（`BF16` 下为 $2\Psi$，或 `FP8`/`INT4` 量化权重）与**随并发请求动态分配的键值缓存（Key-Value Cache, KV Cache）**。

既然不再需要同步梯度，推理系统如何利用数据并行扩展吞吐量？在多个相互隔离的推理副本之间，又该如何设计请求路由与负载均衡？

### 推理数据并行原理

**推理数据并行（Inference DP）通过部署多个模型权重副本并分流独立用户请求来线性扩展并发吞吐量（QPS），与切分单层权重以降低单请求延迟的张量并行（TP）形成正交互补。**

在标准推理数据并行下，集群启动 $N_{\text{DP}}$ 个独立的模型实例（每个实例称为一个 `DP Rank`），每个实例持有完整的模型权重并维护各自物理隔离的 **KV Cache 池**。当海量用户请求同时到达时，前端路由器将不同请求分发给不同的 `DP Rank`；每个 `DP Rank` 各自运行独立的连续批处理（Continuous Batching）调度循环，从预填充（Prefill）到逐词元解码（Decode）全程在实例内部闭环完成，**跨 DP 实例之间的层间通信量为 $0\text{ Bytes}$**。

在多卡推理部署中，工程师首先需要区分**推理数据并行**（DP）与**推理张量并行**（TP）各自改变的系统指标（参考 [vLLM Parallelism and Scaling 官方文档](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)）：

| 对比维度 | 推理数据并行（Inference DP，副本数 $N_{\text{DP}}$） | 推理张量并行（Inference TP，切分卡数 $N_{\text{TP}}$） |
| :--- | :--- | :--- |
| **切分与放置方式** | 权重按副本完整复制；不同用户的请求分流至不同副本 | 单份权重沿矩阵行/列切分到多张卡；多卡协同计算同一批请求 |
| **单卡权重显存占用** | $2\Psi$（不降低单卡权重占用，要求单副本能装下） | $\frac{2\Psi}{N_{\text{TP}}}$（线性摊薄单卡权重，可装下超大模型） |
| **单请求延迟（TTFT / TPOT）** | **不降低**（单请求只由 1 个副本计算，受单副本带宽限制） | **显著降低**（$N_{\text{TP}}$ 张卡的 HBM 显存带宽叠加读取权重） |
| **系统总并发吞吐（QPS）** | **线性扩展**（无跨副本通信开销，扩容效率接近 $100\%$） | **亚线性扩展**（每层 2 次同步 `AllReduce`，通信占比随卡数上升） |
| **KV Cache 管理模式** | 各 DP 副本维护**各自物理隔离的独立 KV Cache 池** | 同一 TP 组内各卡按注意力 KV 头切分并同步管理同一份 KV Cache |

从上表可以直接得出生产推理集群的黄金组合法则：先用**最小的张量并行度 $N_{\text{TP}}$** 保证单个模型副本能够装进显存并满足单请求延迟服务等级协议（SLA），随后将剩余算力全部用于**数据并行横向复制（$N_{\text{DP}} = N_{\text{total}} / N_{\text{TP}}$）**，<mark>在不增加任何跨副本层间通信的前提下，让系统总 QPS 与全局可用 KV Cache 容量随 $N_{\text{DP}}$ 严格线性增长</mark>。

![vLLM V1 架构下 8 卡 TP=2 与 DP=4 的多进程拓扑结构](/images/distributed-parallel/data-parallel/vllm-v1-dp-architecture-official.png)

*图 7：vLLM V1 引擎在 8 张 GPU 上启用 `TP=2, DP=4` 时的 17 进程架构拓扑（4 个 API Server + 4 个 Engine Core + 8 个 GPU Worker + 1 个 DP Coordinator）。来源：[vLLM Architecture Overview — V1 Process Architecture](https://docs.vllm.ai/en/latest/design/arch_overview/)。*

对照图 7 的进程组件关系，现代推理引擎通过三级进程解耦支撑高并发 `DP × TP` 部署：
1. **接入层（`API Server 0..3`）**：当 DP 副本数增加、并发吞吐翻倍时，单个 HTTP 前端进程的 Tokenizer 分词、反序列化与网络 I/O 会率先成为 CPU 瓶颈。通过设置 `--api-server-count=4` 启动多个前端 API Server 进程共享端口，并通过 `ZMQ` 套接字与后端所有 DP 引擎全连接通信。
2. **调度核心层（`DP Rank 0..3` / `Engine Core 0..3`）**：每个 DP Rank 对应一个完全独立的 `Engine Core` 进程，各自维护独立的等待/运行队列与分页 KV Cache 块表（Block Table）。
3. **执行工作层（`GPU Worker 0..7`）与协调器（`DP Coordinator`）**：每个 `Engine Core` 管辖 `TP=2` 个 `GPU Worker` 进程（绑定 2 张物理 GPU）。顶部的 `DP Coordinator` 进程负责向各 API Server 实时发布各引擎的排队负载，并在特殊耦合架构下协调各分支步进。

::: details 点击展开：vLLM 数据并行（DP × TP）服务启动命令与三种负载均衡模式分析
```bash
# 模式 1：单机 8 卡启动 DP=4, TP=2（内部负载均衡 Internal LB）
# 4 个 DP 副本各占 2 张 GPU，对外暴露单一 HTTP 端口，由 4 个前端 API Server 进程在内部自动均衡请求
vllm serve /path/to/models/Llama-3.1-8B-Instruct \
    --data-parallel-size 4 \
    --tensor-parallel-size 2 \
    --api-server-count 4 \
    --enable-prefix-caching
```

```bash
# 模式 2：双机 16 卡启动全局 DP=4, TP=4（混合负载均衡 Hybrid LB）
# 节点 0 启动命令（每台节点自带本地 API Server，仅调度本机的 2 个 DP 副本，避免跨机 ZMQ 转发瓶颈）：
vllm serve /path/to/models/Llama-3.1-70B-Instruct \
    --data-parallel-size 4 \
    --data-parallel-size-local 2 \
    --data-parallel-start-rank 0 \
    --tensor-parallel-size 4 \
    --data-parallel-hybrid-lb \
    --data-parallel-address 192.168.1.100 \
    --data-parallel-rpc-port 13345
```

**三种推理 DP 负载均衡模式（来源：[vLLM Data Parallel Deployment 文档](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)）解读**：
1. **内部负载均衡（Internal LB）**：单一入口端点，`API Server` 进程集中运行在头节点，根据 `DP Coordinator` 汇总的各 `Engine Core` 排队深度在内部自动分发请求，最适合单机多卡部署。
2. **混合负载均衡（Hybrid LB，`--data-parallel-hybrid-lb`）**：每台物理节点各自运行本地 `API Server`，仅向本机托管的本地 DP 副本分发请求，上游再由 Ingress 网关分流跨机 HTTP 流量，消除了大规模 DP 下单机前端进程的跨机转发瓶颈。
3. **外部负载均衡（External LB）**：每个 DP 副本独立暴露 HTTP 端口（如 Kubernetes 中的独立 Pod），交由外部推理网关结合实时 KV Cache 遥测指标做全局前缀亲和路由。
:::

### 推理 DP 的负载均衡与工程边界

**推理数据并行的核心工程问题在于：各 DP 副本的 KV Cache 池物理隔离，上游路由器必须在「各副本计算负载均衡」与「前缀缓存（Prefix Caching）亲和命中」之间取得平衡。**

在生产集群中运维推理数据并行时，主要需要处理以下三项系统边界与架构延伸：

| 核心关注维度 | 触发场景与退化机制 | 生产系统的应对策略 |
| :--- | :--- | :--- |
| **1. 长短请求负载倾斜（Request Skew）** | 不同请求的输入长度（Prefill）与生成长度（Decode 步数）差异可达百倍；静态轮询（Round-Robin）会导致某个 DP 副本积压多个超长上下文请求、触发 KV Cache 满载抢占（Preemption），而其余副本处于饥饿状态 | 负载均衡器摒弃简单轮询，改为按各 `Engine Core` 实时上报的**在途词元总数**（Running/Waiting Tokens）与**剩余可用 KV 块比例**动态分配新请求 |
| **2. 前缀缓存隔离与亲和路由（Prefix-Aware Routing）** | 各 DP 副本的显存相互隔离。若多轮对话或共享长系统提示词（System Prompt）的请求被随机打散到不同 DP 副本，所有副本都必须重复执行 Prefill 并重复存储相同的前缀 KV Cache | 路由器对请求前缀计算哈希，优先将相同前缀的请求定向分发至已缓存该前缀的 DP 副本；同时设置**队列水位阈值（有界亲和路由）**，当目标副本排队过长时主动溢出至次空闲副本，防止单副本热点拥塞 |
| **3. 进阶变体：算子级 Attention DP** | 对于常规稠密模型（如 8 个 KV 头的 70B 模型在单机 8 卡上跑 `TP=8`），每张卡分摊 1 个 KV 头，无 KV 重复；但在 DeepSeek-V2/V3 等采用**多头潜在注意力**（MLA，KV 被压缩为不可按头切分的单一潜在向量）或超大规模 MoE 跨多机部署（总卡数远大于 KV 头数）的特殊场景下，对 Attention 层做大跨度 TP 会导致多卡重复存储相同的 KV Cache | SGLang 与 vLLM V1 针对此类模型提供了**算子级 Attention DP**：仅让权重占比很小的 Attention 层按请求做数据并行（各卡独占本地请求的 KV Cache，消除跨卡 KV 重复），而在下游参数占大头的 FFN / MoE 层再通过集合通信汇合词元跨卡联合计算（遇到 MLA/MoE 推理时可进一步查阅文末 vLLM 官方文档） |

## 小结

从核心定义出发，沿着**训练阶段**与**推理阶段**两条完全独立的演进脉络，数据并行的系统因果可以收束为以下四条主线：

1. **核心定义与训推分野**：数据并行保持模型算子内部计算图完整，沿输入批次维度将全局批次 $B$ 均分为 $N$ 份本地微批次 $b = B / N$。在**训练阶段**，数据并行是为了共同更新同一份权重，核心矛盾是「跨卡梯度同步耗时」与「$16\Psi$ 模型状态显存冗余」；在**推理阶段**，权重只读冻结、无梯度与优化器状态，核心矛盾转向「QPS 零通信横向扩展」与「独立 KV Cache 池的负载均衡及前缀命中率」。
2. **训练梯度同步（DDP）**：多卡局部梯度取算术平均与单卡全局批次梯度严格等价。DDP 通过每卡一独立进程消除了单进程 DP 的 GIL 与主卡瓶颈，并按反向求导逆序将梯度打包进 25 MB 分桶（Bucket），在计算流与 NCCL 通信流之间实现反向计算与 Ring `AllReduce`（单步单卡恒定通信量 $2\Psi$ 个元素，7B 模型 $N=8$ 下为 $24.50\text{ GB}$）的重叠。
3. **训练状态分片（ZeRO 与 FSDP）**：混合精度 AdamW 训练下，DDP 每张卡冗余存放 $2\Psi$ 参数、$2\Psi$ 梯度与 $12\Psi$ 优化器状态（合计 $16\Psi$，7B 模型达 $112.0\text{ GB}$）。**ZeRO-1**（分片优化器状态）与 **ZeRO-2**（分片梯度+优化器状态）将 `AllReduce` 拆为 `ReduceScatter` 与 `AllGather`，在保持 $2\Psi$ 通信量零增长的前提下将单卡状态显存降至 $4\Psi + \frac{12\Psi}{N}$ 与 $2\Psi + \frac{14\Psi}{N}$；**ZeRO-3** 进一步按需收集并当场释放参数，将状态显存降至 $\frac{16\Psi}{N}$（7B 8 卡仅 $14.0\text{ GB}$），代价是单步通信量增加 $50\%$ 至 $3\Psi$。**PyTorch FSDP** 作为 ZeRO 的原生工程实现，在多机训练中可通过混合分片（HSDP）将高频通信限制在机内 NVLink，且需注意 ZeRO/FSDP 均不削减前向激活值显存。
4. **推理数据并行**：推理阶段通过 `DP × TP` 正交组合，用最小的 TP 满足单副本显存与延迟需求，再用 DP 复制副本以零跨卡通信开销线性扩展系统总 QPS 与全局 KV Cache 容量；上游路由则通过结合在途词元负载与有界前缀缓存亲和性，最大化集群有效吞吐。

无论是训练时的 ZeRO-3 / FSDP，还是推理时的多副本数据并行，每张 GPU 在执行数据并行计算时仍然需要完整算完对应的单层算子。当单层矩阵乘法本身大到需要跨卡切分权重与激活，或者必须叠加多卡显存带宽来压低单请求推理延迟时，仅靠按样本切分的数据并行便到达了物理边界——这正是下一章**张量与序列并行**（Tensor & Sequence Parallelism）要解决的问题。

## 延伸阅读

- **PyTorch 分布式总览与 DDP 架构论文**：[PyTorch Distributed Overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)、[Li et al., *PyTorch Distributed: Experiences on Accelerating Data Parallel Training* (VLDB 2020)](https://arxiv.org/abs/2006.15704) 与 [PyTorch DDP Design Note](https://docs.pytorch.org/docs/stable/notes/ddp.html)——系统介绍进程组概念、逆序分桶状态机、`Autograd` 钩子触发时序与 `no_sync` 的底层实现。
- **DeepSpeed ZeRO 原论文与官方教程**：[Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* (SC20)](https://arxiv.org/abs/1910.02054) 与 [DeepSpeed ZeRO Tutorial](https://www.deepspeed.ai/tutorials/zero/)——详细推导 $16\Psi$ 模型状态显存账本及 $P_{\text{os}}$（ZeRO-1）、$P_{\text{os+g}}$（ZeRO-2）、$P_{\text{os+g+p}}$（ZeRO-3）三阶段的显存与通信量界限。
- **PyTorch FSDP 论文与 FSDP2（DTensor）官方指南**：[Zhao et al., *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* (VLDB 2023)](https://arxiv.org/abs/2304.11277) 与 [Getting Started with Fully Sharded Data Parallel (FSDP2)](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)——对照 ZeRO 算法在 PyTorch 中的工程落地，以及从 `FlatParameter` 到 `DTensor` 逐参数分片与 `DeviceMesh` 混合分片的实现演进。
- **大规模分布式训练实战手册**：[Hugging Face — *The Ultra-Scale Playbook: Training LLMs on GPU Clusters*](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)——结合实测曲线剖析训练阶段 DDP、ZeRO-1/2/3 与张量并行、流水线并行的显存及带宽折中。
- **vLLM 推理并行扩展与数据并行文档**：[vLLM Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) 与 [vLLM Data Parallel Deployment](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)——涵盖推理阶段 `DP × TP` 拓扑规划、内部/混合/外部三种负载均衡架构、前缀缓存亲和路由以及针对 MLA/MoE 模型的 Attention DP 扩展。
