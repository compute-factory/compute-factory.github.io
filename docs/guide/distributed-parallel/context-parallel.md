---
title: 上下文并行
description: 把长序列沿长度维度切开，让单请求的激活与 KV Cache 也能跨卡摊薄。
---

# 上下文并行

在长文档阅读、代码库级分析与多模态视频理解场景中，大语言模型的上下文窗口已从早期的 4K 扩展至 128K 乃至 1M 词元。当单条序列长度跨越十万量级时，系统的瓶颈会发生根本转移：模型权重占用的显存保持恒定，而**单条序列产生的中间激活值与键值缓存呈线性膨胀，自注意力算子的计算量更呈平方级暴增**。传统的数据并行无法切分单条样本，张量并行受限于注意力头数与节点内通信带宽，均无法独立支撑百万级长序列。掌握上下文并行，能够让你看清长序列在多卡间的切分边界、通信掩盖条件与负载均衡方法。全篇将围绕同一个 8B 级模型基准展开定量核算：层数 $L=32$，隐藏维度 $H=4096$，前馈网络中间维度 $D_{\text{ffn}}=14336$，查询头数 $N_q=32$，键值头数 $N_{kv}=8$，单头维度 $d=128$，数值精度采用 `BF16`（每元素 $2\text{ Bytes}$），输入批次 $B=1$，序列长度 $S=131072$（即 128K），上下文并行度 $CP=4$。

## 长上下文的系统瓶颈

当输入序列长度从 4K 拉升 32 倍至 128K 时，一个权重仅占 $16\text{ GiB}$ 的 8B 模型也会在单张 $80\text{ GiB}$ 显卡上触发显存溢出，且首字生成耗时从毫秒级恶化至数十秒。长序列究竟把显存和算力消耗在了哪些环节？

### 长序列下的显存膨胀

**在长上下文训练与推理中，模型参数显存与序列长度无关，而单序列激活值、键值缓存与自注意力算力随序列长度呈线性至平方级增长，迅速超越权重本身成为首要瓶颈。**

先明确两个决定长上下文系统成本的核心概念：

- **键值缓存（Key-Value Cache, KV Cache）**：自回归推理中为避免重复计算历史词元，将每一层已生成的键张量（$K$）与值张量（$V$）驻留在高带宽显存（High Bandwidth Memory, HBM）中的缓存结构。
- **分组查询注意力（Grouped-Query Attention, GQA）**：将 $N_q$ 个查询头分为 $N_{kv}$ 个组，每组共享同一套键头与值头（来源：[Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)），在维持模型质量的同时将 KV Cache 容量压缩为标准多头注意力的 $N_{kv} / N_q$。

即便引入了 GQA 与避免显式实例化 $S \times S$ 注意力矩阵的**闪存注意力（FlashAttention）**（来源：[Dao et al., 2022](https://arxiv.org/abs/2205.14135)），长序列依然会从三个维度击穿单卡容量与算力上限。代入开篇给定的 8B 模型参数（$L=32, H=4096, N_q=32, N_{kv}=8, d=128$，`BF16` 精度），对比 $S=4096$（4K）与 $S=131072$（128K）在单样本 $B=1$ 下的资源账本：

| 资源维度 | 缩放阶数 | $S = 4096$（4K） | $S = 131072$（128K） | 增长倍率与系统后果 |
| :--- | :--- | ---: | ---: | :--- |
| 模型权重显存（`BF16`） | $O(1)$ | $16.00\text{ GiB}$ | $16.00\text{ GiB}$ | $1\times$（恒定不变） |
| 推理 KV Cache 总显存 | $O(L \cdot B \cdot S \cdot N_{kv} \cdot d)$ | $0.50\text{ GiB}$ | $16.00\text{ GiB}$ | $32\times$（单请求追平权重体积） |
| 训练保存激活值（开启选择性重计算） | $O(L \cdot B \cdot S \cdot H)$ | $2.19\text{ GiB}$ | $70.00\text{ GiB}$ | $32\times$（叠加权重与梯度即爆显存） |
| 单层前向线性投影与 MLP 计算量 | $O(B \cdot S \cdot H^2)$ | $0.61\text{ TFLOPs}$ | $19.66\text{ TFLOPs}$ | $32\times$（随词元数线性增长） |
| 单层前向因果自注意力计算量 | $O(B \cdot S^2 \cdot H)$ | $0.14\text{ TFLOPs}$ | $140.74\text{ TFLOPs}$ | $1024\times$（反超线性层 $7.16$ 倍） |

对照上表可以得出两条关键判断。第一，在显存侧，当 $S=128\text{K}$ 时，<mark>单条样本在开启选择性激活重计算后仍需占用约 $70.00\text{ GiB}$ 激活显存</mark>，推理侧仅单条请求的 KV Cache 就高达 $16.00\text{ GiB}$；一旦序列继续扩展至 512K 或 1M，单卡连一条序列的激活或缓存都无法容纳。第二，在算力侧，$S=4\text{K}$ 时自注意力计算量仅占单层总算力的 $18.7\%$，而到了 $S=128\text{K}$，<mark>因果自注意力计算量暴增 1024 倍至每层 $140.74\text{ TFLOPs}$，占单层前向总算力的 $87.7\%$</mark>。

$$M_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot N_{kv} \cdot d \cdot b_{\text{dtype}} \tag{1}$$

::: details 点击展开：128K 长序列下激活值、KV Cache 与注意力算力的分步核算
1. **推理 KV Cache 显存核算**：
   根据式 (1)，每层包含 $K$ 和 $V$ 两个张量，每个词元在单层占用的元素个数为 $2 \cdot N_{kv} \cdot d$，`BF16` 精度下每元素字节数 $b_{\text{dtype}} = 2\text{ Bytes}$。代入 $L=32, B=1, S=131072, N_{kv}=8, d=128$：
   $$
   \begin{aligned}
   M_{\text{KV}} &= 2 \times 32 \times 1 \times 131072 \times 8 \times 128 \times 2\text{ Bytes} &&\text{（代入公式 1 各参数）} \\
   &= 17,179,869,184\text{ Bytes} &&\text{（计算总字节数）} \\
   &= 16.00\text{ GiB} &&\text{（按 } 2^{30}\text{ Bytes 换算）}
   \end{aligned}
   $$
2. **训练选择性重计算下的激活值显存核算**：
   在采用 FlashAttention 与选择性激活重计算（Selective Activation Recomputation，来源：[Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198)）时，前向无需保存 $S \times S$ 注意力矩阵，但每层仍需保存 LayerNorm 输入、QKV 投影、注意力输出以及 SwiGLU 前馈网络（含 Gate、Up 两个中间投影，维度 $D_{\text{ffn}}=14336 \approx 3.5 H$）的激活张量供反向传播求导。在 GQA（$N_{kv} = N_q / 4$）结构下，单层每词元保存的激活字节数约为 $17.5 H \times 2\text{ Bytes} = 35 H\text{ Bytes}$：
   $$
   \begin{aligned}
   M_{\text{act}} &= L \cdot B \cdot S \cdot (35 H)\text{ Bytes} &&\text{（单层激活累加）} \\
   &= 32 \times 1 \times 131072 \times 35 \times 4096\text{ Bytes} &&\text{（代入 } L, S, H\text{）} \\
   &= 601,295,421,440\text{ Bytes} &&\text{（未切分总激活字节）} \\
   &= 560.00\text{ GiB} &&\text{（单卡全量保存值）}
   \end{aligned}
   $$
   即便配合 $TP=8$ 的张量并行与序列并行分摊，$560.00\text{ GiB} / 8 = 70.00\text{ GiB}$，单卡仅激活值就会耗尽 $80\text{ GiB}$ 显存。
3. **单层前向因果自注意力与线性层 FLOPs 对比**：
   单层线性变换包含 QKV 投影（输入 $H$，输出 $H + 2 N_{kv} d = 6144$）、输出投影（$H \to H$）与 SwiGLU 三个矩阵乘（$H \to D_{\text{ffn}}$ 两次、$D_{\text{ffn}} \to H$ 一次，总权重参数量 $74,448,896$）。矩阵乘法每元素乘加计 $2\text{ FLOPs}$：
   $$
   \begin{aligned}
   \text{FLOPs}_{\text{linear}} &= 2 \cdot B \cdot S \cdot P_{\text{layer}} &&\text{（线性层前向乘加次数）} \\
   &= 2 \times 1 \times 131072 \times 74,448,896 &&\text{（代入 } S=131072\text{）} \\
   &\approx 19.52\text{ TFLOPs} &&\text{（加上 RoPE/Norm 约 19.66T）}
   \end{aligned}
   $$
   因果自注意力包含 $Q K^T$ 与 $P V$ 两次批量矩阵乘。全矩阵计算量为 $4 B N_q S^2 d = 4 B S^2 H$，因下三角因果掩码跳过上三角一半无效位置，实际有效计算量为 $2 B S^2 H$：
   $$
   \begin{aligned}
   \text{FLOPs}_{\text{attn}} &= 2 \cdot B \cdot S^2 \cdot H &&\text{（因果注意力有效乘加）} \\
   &= 2 \times 1 \times 131072^2 \times 4096 &&\text{（代入 } S=131072, H=4096\text{）} \\
   &= 140,737,488,355,328\text{ FLOPs} &&\text{（精确乘加次数）} \\
   &\approx 140.74\text{ TFLOPs} &&\text{（约为线性层的 7.16 倍）}
   \end{aligned}
   $$
:::

### 上下文并行的全链路切分边界

**Megatron 序列并行只是张量并行的附属补丁，在自注意力与前馈网络内部依然维持完整序列长度；上下文并行则在所有网络层中全程沿序列维度切分张量，将跨卡通信严格收敛到自注意力算子内部。**

面对长序列带来的显存膨胀，初学者最容易混淆**序列并行**（Sequence Parallelism, SP）与**上下文并行（Context Parallelism, CP）**。先把两者的工程定义和配套依赖界定清楚：

- **张量并行（Tensor Parallelism, TP）**：将单层线性变换的权重矩阵沿列或行切分到多张 GPU 上，使多卡协同计算同一层的不同注意力头或隐藏维度分片（来源：[Shoeybi et al., 2019](https://arxiv.org/abs/1909.08053)）。
- **序列并行（Sequence Parallelism, SP）**：特指 Megatron-LM 提出的激活切分技术（来源：[Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198)），仅在 TP 作用区域之外的 LayerNorm、Dropout 与残差连接处将激活张量沿序列维度切为 $S / TP$。
- **上下文并行（Context Parallelism, CP）**：将输入序列从词嵌入层到最终输出层全程沿序列长度维度 $S$ 切分为 $CP$ 份（每张 GPU 仅持有 $S / CP$ 个词元），所有非注意力算子均在本地分片上独立执行，仅在自注意力层通过跨卡协同完成全局上下文交互（来源：[NVIDIA Megatron-Core Parallelism Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)）。

为什么已经有了 TP + SP，还需要专门引入 CP？对照下方图 1 的左右两栏，跟踪同一个形状为 $[B, S, H]$ 的隐藏状态张量在单层 Transformer 内的形状演变与通信动作：

![序列并行（SP + TP）与上下文并行（CP）的单层张量切分及通信边界对比](/images/distributed-parallel/context-parallel/cp-vs-sp-sharding.svg)

*图 1：方案 A（左）Megatron 序列并行（SP 绑定 TP）与方案 B（右）上下文并行（CP）在单层 Transformer 内的张量形状与集合通信边界。*

观察图 1 左栏的方案 A（SP + TP，$N=4$ 卡）：
1. **步骤 ①（SP 切分区）**：输入经过 LayerNorm 时形状为 $[B, S/4, H]$，单卡只存 $1/4$ 序列的归一化激活。
2. **步骤 ②（进入 TP 区前的阻塞汇聚）**：因为后续列并行线性层需要按隐藏维度切分权重 $W_{QKV} \in [H, H/4]$，每张卡在进入 QKV 投影前必须先执行一次 `AllGather(S)`，**把激活张量恢复为完整序列 $[B, S, H]$**。随后的自注意力层只是按注意力头切分成了 $H/4$，每张卡上的序列长度依然是完整的 $S$。
3. **步骤 ③（出 TP 区与 MLP 循环）**：自注意力输出投影后执行 `ReduceScatter(S)` 回到 $[B, S/4, H]$，但在进入前馈网络（MLP）前又要再次执行 `AllGather(S)` 恢复完整序列 $[B, S, H]$。

方案 A 暴露了两个硬伤：一是每层前向包含 2 次 `AllGather` 和 2 次 `ReduceScatter`，在 `AllGather` 完成后的瞬态峰值期，单卡依然要承载完整长度 $S$ 的中间激活（在 $S \ge 128\text{K}$ 时照样触发显存溢出）；二是 TP 的并行度上限被 GQA 的键值头数死死卡住（例如基准模型 $N_{kv}=8$，在不复制 KV 头的前提下 $TP \le 8$），无法继续通过加卡来摊薄百万级序列。

再看图 1 右栏的方案 B（上下文并行 CP，$CP=4$ 卡）：
1. **步骤 ①（逐词元算子零通信）**：Transformer 中除了自注意力（Self-Attention）之外，LayerNorm、QKV 线性投影、**旋转位置编码（Rotary Position Embedding, RoPE）**（来源：[Su et al., 2021](https://arxiv.org/abs/2104.09864)）、输出投影以及 SwiGLU MLP 全部属于**逐词元独立运算（Token-wise Operations）**——第 $t$ 个词元的计算完全不依赖第 $t'$ 个词元。因此，输入张量切为 $[B, S/4, H]$ 后，直接无通信地穿过 LayerNorm、QKV 投影和 RoPE，产出本地分片 $Q_i, K_i, V_i \in [B, S/4, H]$。
2. **步骤 ②（唯一通信点——分布式自注意力）**：只有自注意力需要让本地查询分片 $Q_i$ 看到全局所有位置的键 $K$ 和值 $V$。CP 将全层的跨卡通信收敛到这一步（通过 Ring Attention 环状传递 KV，或通过 DeepSpeed-Ulysses 做维度转置），计算完成后直接输出本地分片 $O_i \in [B, S/4, H]$。
3. **步骤 ③（全程保持分片）**：注意力输出 $O_i$ 无需任何 `ReduceScatter` 或 `AllGather`，以 $[B, S/4, H]$ 形态直通后续残差连接、LayerNorm 与 SwiGLU MLP。

通过这一结构调整，<mark>上下文并行将单卡在所有算子上的激活值与 KV Cache 严格降至原来的 $1/CP$</mark>，且完全消除了 MLP 与 LayerNorm 边界上的集合通信。

## Ring Attention 路线

既然上下文并行把跨卡交互全部收束到了自注意力层，而在 128K 乃至 1M 序列下，任何一张卡都放不下完整的 $K, V \in [B, S, H]$，如何在不收集完整序列的前提下算出精确的全局注意力？**环状注意力**（Ring Attention）给出了基于分块流式传递与在线归一化的解法。

### Ring Attention 原理

**Ring Attention 利用在线 Softmax 的分块可合并性质，让每张显卡固定持有本地查询分块 $Q_i$，并在逻辑环上依次流式扫过所有显卡的键值分块 $(K_j, V_j)$，在无需驻留完整键值张量的前提下还原出与单卡全序列完全一致的注意力输出。**

要读懂 Ring Attention，必须先拆解两个核心机制：

- **在线归一化指数函数（Online Softmax）**：一种单遍流式扫描的精确 Softmax 归约算法（来源：[Milakov & Gimelshein, 2018](https://arxiv.org/abs/1805.02867)）。当新的键值分块到达时，通过动态更新当前行最大值 $m_i$ 并对历史累加和乘上指数修正因子 $\exp(m_i^{\text{old}} - m_i^{\text{new}})$，无需保存历史注意力得分矩阵即可精确合并任意数量的分块。
- **环状注意力（Ring Attention）**：将 $CP$ 张 GPU 组织为逻辑环，每张卡的本地查询分块 $Q_i$ 原地不动，键值分块 $(K_j, V_j)$ 沿环执行 $CP$ 步点对点接力传递，每步调用本地 FlashAttention 算子并通过 Online Softmax 增量归约输出（来源：[Liu et al., 2023](https://arxiv.org/abs/2310.01889)）。

先写出标准安全 Softmax 的定义公式，作为分块归约的对照基准。给定查询向量对应的全序列注意力原始得分向量 $s = [s_1, s_2, \dots, s_S] = q K^T / \sqrt{d}$，为了避免指数上溢，安全 Softmax 先减去全序列最大值 $m = \max_{1 \le k \le S} s_k$ 再做归一化：

$$
\text{Softmax}(s_j) = \frac{\exp(s_j - m)}{\sum_{k=1}^{S} \exp(s_k - m)}, \qquad m = \max_{1 \le k \le S} s_k
$$

在传统计算中，必须看完全部 $S$ 个词元的得分才能求出全局最大值 $m$ 与全局分母和 $\sum_{k=1}^{S} \exp(s_k - m)$。而 Online Softmax 为每张卡的查询分块 $Q_i \in \mathbb{R}^{(S/CP) \times d}$ 维护三个轻量级运行状态：当前行最大值向量 $m_i \in \mathbb{R}^{(S/CP) \times 1}$（初值 $-\infty$）、当前行指数分母累加和 $\ell_i \in \mathbb{R}^{(S/CP) \times 1}$（初值 $0$），以及当前归一化输出矩阵 $O_i \in \mathbb{R}^{(S/CP) \times d}$（初值 $\mathbf{0}$）。

每当第 $r$ 步收到一个新的键值分块 $(K_j, V_j)$ 时，本地 FlashAttention 内核先算出该局部块的块内最大值 $\tilde{m}_{ij}$、块内指数和 $\tilde{\ell}_{ij}$ 与块内未归一化输出，随后用新的全局最大值 $m_i^{\text{new}} = \max(m_i, \tilde{m}_{ij})$ 对历史累加器做指数缩放重校准：

$$O_i^{\text{new}} = \frac{\ell_i \cdot \exp(m_i - m_i^{\text{new}}) \cdot O_i + \exp(\tilde{m}_{ij} - m_i^{\text{new}}) \cdot \tilde{P}_{ij} V_j}{\ell_i^{\text{new}}} \tag{2}$$

式 (2) 中 $\tilde{P}_{ij} = \exp(Q_i K_j^T / \sqrt{d} - \tilde{m}_{ij})$ 为当前块的局部指数权重，$\ell_i^{\text{new}} = \ell_i \exp(m_i - m_i^{\text{new}}) + \tilde{\ell}_{ij} \exp(\tilde{m}_{ij} - m_i^{\text{new}})$ 为更新后的分母和。经历恰好 $CP$ 轮迭代后，每张卡的 $m_i$ 与 $\ell_i$ 严格收敛至全序列全局最大值与全局分母和，<mark>最终得到的 $O_i$ 在数学上与单卡一次性算完全长序列 $S$ 的注意力输出逐位恒等</mark>，而单卡在任一时刻最多只存放两份大小为 $S/CP$ 的 KV 分块（当前计算缓冲与后台接收缓冲）。如果要进一步了解 Online Softmax 结合分块矩阵乘（Tiling）与反向传播重计算的完整数学推导，可参阅 FlashAttention 原论文（[Dao et al., 2022](https://arxiv.org/abs/2205.14135) 第 3 节与附录）及 Online Softmax 原论文（[Milakov & Gimelshein, 2018](https://arxiv.org/abs/1805.02867)）。

::: details 点击展开：算法 1（Ring Attention 在线 Softmax 环状迭代伪代码）
> **算法 1：单卡视角下的 Ring Attention 前向环状归约**（来源：[Liu et al., 2023](https://arxiv.org/abs/2310.01889)）
> - **输入**：本卡序号 $i \in \{0, \dots, CP-1\}$，本地查询分块 $Q_i \in \mathbb{R}^{S_{\text{local}} \times d}$，初始本地键值分块 $K^{(0)} = K_i, V^{(0)} = V_i \in \mathbb{R}^{S_{\text{local}} \times d}$
> - **输出**：全局精确注意力输出分块 $O_i \in \mathbb{R}^{S_{\text{local}} \times d}$ 与对数指数和 $\text{LSE}_i \in \mathbb{R}^{S_{\text{local}} \times 1}$
>
> 1. 初始化运行状态：$m_i \leftarrow -\infty$，$\ell_i \leftarrow 0$，$O_i \leftarrow \mathbf{0}$
> 2. **for** 环状步数 $r = 0$ **to** $CP - 1$ **do**
> 3. &emsp;**if** $r < CP - 1$ **then**
> 4. &emsp;&emsp;在通信流异步启动点对点收发：向后继卡 $(i+1) \bmod CP$ 发送 $(K^{(r)}, V^{(r)})$，从前驱卡 $(i-1+CP) \bmod CP$ 接收 $(K^{(r+1)}, V^{(r+1)})$
> 5. &emsp;**end if**
> 6. &emsp;在计算流计算当前块的注意力得分矩阵：$S^{(r)} \leftarrow Q_i (K^{(r)})^T / \sqrt{d}$（若含因果掩码则对越界位置赋 $-\infty$）
> 7. &emsp;提取当前块行最大值 $\tilde{m} \leftarrow \text{rowmax}(S^{(r)})$，局部权重 $\tilde{P} \leftarrow \exp(S^{(r)} - \tilde{m})$，局部行和 $\tilde{\ell} \leftarrow \text{rowsum}(\tilde{P})$
> 8. &emsp;更新全局行最大值：$m_i^{\text{new}} \leftarrow \max(m_i, \tilde{m})$
> 9. &emsp;计算历史状态与当前块的缩放系数：$\alpha \leftarrow \exp(m_i - m_i^{\text{new}})$，$\beta \leftarrow \exp(\tilde{m} - m_i^{\text{new}})$
> 10. &emsp;更新分母累加和：$\ell_i^{\text{new}} \leftarrow \alpha \cdot \ell_i + \beta \cdot \tilde{\ell}$
> 11. &emsp;按式 (2) 增量合并输出：$O_i \leftarrow \left( \alpha \cdot \ell_i \cdot O_i + \beta \cdot \tilde{P} V^{(r)} \right) / \ell_i^{\text{new}}$
> 12. &emsp;推进状态：$m_i \leftarrow m_i^{\text{new}}$，$\ell_i \leftarrow \ell_i^{\text{new}}$
> 13. &emsp;**if** $r < CP - 1$ **then** 等待步骤 4 的异步通信流完成，切换双缓冲指针 **end if**
> 14. **end for**
> 15. 记录反向传播所需的全局对数指数和：$\text{LSE}_i \leftarrow m_i + \ln(\ell_i)$
> 16. **return** $O_i, \text{LSE}_i$

下面验证算法第 11 步在两次相邻迭代 $r=0$ 与 $r=1$ 合并时的代数等价性：
$$
\begin{aligned}
\ell_i^{(1)} \cdot O_i^{(1)} &= \alpha \cdot \ell_i^{(0)} \cdot O_i^{(0)} + \beta \cdot \tilde{P}^{(1)} V^{(1)} &&\text{（将式 2 两端同乘 }\ell_i^{\text{new}}\text{）} \\
&= \exp(m_i^{(0)} - m_i^{(1)}) \cdot \exp(S^{(0)} - m_i^{(0)}) V^{(0)} + \exp(\tilde{m}^{(1)} - m_i^{(1)}) \cdot \exp(S^{(1)} - \tilde{m}^{(1)}) V^{(1)} &&\text{（代入初值与 }\alpha, \beta\text{ 定义）} \\
&= \exp(S^{(0)} - m_i^{(1)}) V^{(0)} + \exp(S^{(1)} - m_i^{(1)}) V^{(1)} &&\text{（指数相加抵消旧最大值）}
\end{aligned}
$$
每次迭代都将所有已扫描分块的指数基准统一校准到当前最新最大值 $m_i^{(r)}$，既防止了 `FP16`/`BF16` 指数上溢，又避免了额外显存占用。
:::

为直观验证这一数值重校准过程，下面的折叠算例以 $CP=2$、总序列长 $S=4$、头维度 $d=4$ 的最小矩阵为例，追踪后到达分块得分最大值反超本地分块时，式 (2) 如何精确合并出与单卡全量注意力一致的结果。

::: details 点击展开：低维简易算例（2 卡 4 词元 Online Softmax 环状归约手算核对）
设定总序列长度 $S=4$（词元 $0, 1$ 放在 `GPU 0`，词元 $2, 3$ 放在 `GPU 1`），并行度 $CP=2$，单头维度 $d=4$（缩放因子 $\sqrt{d} = 2$）。令 `V` 矩阵采用单位基向量，以便输出向量的 4 个分量直接对应 4 个词元的最终注意力权重：

$$
K_0 = \begin{bmatrix} 2 & 2 & 0 & 0 \\ 2 & 0 & 1 & 0 \end{bmatrix}, \quad V_0 = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}, \qquad K_1 = \begin{bmatrix} 0 & 0 & 1 & 1 \\ 2 & 0 & 0 & 1 \end{bmatrix}, \quad V_1 = \begin{bmatrix} 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}
$$

下面追踪 `GPU 1` 上最后一个词元的查询向量 $q_3 = \begin{bmatrix} 1 & 1 & 0 & 0 \end{bmatrix}$（在因果掩码下可关注全序列所有 4 个词元）的两轮环状迭代：

1. **第 1 步（$r=0$，计算本地分块 $K_1, V_1$）**：
   先算本地注意力得分向量：
   $$
   \begin{aligned}
   S^{(0)} &= \frac{q_3 K_1^T}{\sqrt{4}} &&\text{（本地分块点积并缩放）} \\
   &= \begin{bmatrix} 0 & 1 \end{bmatrix} &&\text{（得词元 2、3 原始得分）}
   \end{aligned}
   $$
   提取本地行最大值 $\tilde{m}^{(0)} = 1$，并求局部指数权重与累加状态：
   $$
   \begin{aligned}
   \tilde{P}^{(0)} &= \begin{bmatrix} \exp(0 - 1) & \exp(1 - 1) \end{bmatrix} &&\text{（减去本地最大值防溢出）} \\
   &= \begin{bmatrix} e^{-1} & 1 \end{bmatrix} &&\text{（保留精确指数表达）} \\
   &\approx \begin{bmatrix} 0.3679 & 1.0000 \end{bmatrix} &&\text{（取四位小数近似）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   \tilde{\ell}^{(0)} &= 1 + e^{-1} &&\text{（本地分母累加和）} \\
   &\approx 1.3679 &&\text{（取四位小数近似）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   O_1^{(0)} &= \frac{\tilde{P}^{(0)} V_1}{\tilde{\ell}^{(0)}} &&\text{（首步归一化输出）} \\
   &= \begin{bmatrix} 0 & 0 & \frac{e^{-1}}{1 + e^{-1}} & \frac{1}{1 + e^{-1}} \end{bmatrix} &&\text{（代入 } V_1 \text{ 的单位基行）} \\
   &\approx \begin{bmatrix} 0 & 0 & 0.2689 & 0.7311 \end{bmatrix} &&\text{（第 1 步输出近似值）}
   \end{aligned}
   $$
   此时保存的运行状态为 $m_1 = 1$、$\ell_1 = 1 + e^{-1}$。

2. **第 2 步（$r=1$，计算接收自 `GPU 0` 的分块 $K_0, V_0$ 并重校准合并）**：
   计算接收到分块的注意力得分向量：
   $$
   \begin{aligned}
   S^{(1)} &= \frac{q_3 K_0^T}{\sqrt{4}} &&\text{（远端分块点积并缩放）} \\
   &= \begin{bmatrix} 2 & 1 \end{bmatrix} &&\text{（词元 0 得分反超本地最大值）}
   \end{aligned}
   $$
   提取该块局部最大值 $\tilde{m}^{(1)} = 2$，求局部权重与分母和：
   $$
   \begin{aligned}
   \tilde{P}^{(1)} &= \begin{bmatrix} \exp(2 - 2) & \exp(1 - 2) \end{bmatrix} &&\text{（按本块最大值 2 平移）} \\
   &= \begin{bmatrix} 1 & e^{-1} \end{bmatrix} &&\text{（精确局部权重）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   \tilde{\ell}^{(1)} &= 1 + e^{-1} &&\text{（本块分母累加和）} \\
   &\approx 1.3679 &&\text{（取四位小数近似）}
   \end{aligned}
   $$
   由于 $\tilde{m}^{(1)} = 2 > m_1 = 1$，更新全局最大值 $m_1^{\text{new}} = \max(1, 2) = 2$，并计算两个缩放系数：
   $$
   \begin{aligned}
   \alpha &= \exp(1 - 2) &&\text{（旧状态缩小为 } e^{-1} \text{ 倍）} \\
   &= e^{-1} &&\text{（精确缩放因子）} \\
   &\approx 0.3679 &&\text{（取四位小数近似）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   \beta &= \exp(2 - 2) &&\text{（新分块基准已对齐全局最大）} \\
   &= 1 &&\text{（无需缩放新分块）}
   \end{aligned}
   $$
   合并分母和与最终输出向量：
   $$
   \begin{aligned}
   \ell_1^{\text{new}} &= \alpha \cdot \ell_1 + \beta \cdot \tilde{\ell}^{(1)} &&\text{（重校准旧分母后相加）} \\
   &= e^{-1}(1 + e^{-1}) + (1 + e^{-1}) &&\text{（代入精确项合并）} \\
   &= 1 + 2e^{-1} + e^{-2} &&\text{（等价于 } (1 + e^{-1})^2 \text{）} \\
   &\approx 1.8711 &&\text{（全局总分母和）}
   \end{aligned}
   $$
   $$
   \begin{aligned}
   O_1^{(1)} &= \frac{\alpha \cdot \ell_1 \cdot O_1^{(0)} + \beta \cdot \tilde{P}^{(1)} V_0}{\ell_1^{\text{new}}} &&\text{（按式 2 合并两块加权和）} \\
   &= \frac{e^{-1}\begin{bmatrix} 0 & 0 & e^{-1} & 1 \end{bmatrix} + \begin{bmatrix} 1 & e^{-1} & 0 & 0 \end{bmatrix}}{1 + 2e^{-1} + e^{-2}} &&\text{（代入前后两步未归一化项）} \\
   &= \frac{\begin{bmatrix} 1 & e^{-1} & e^{-2} & e^{-1} \end{bmatrix}}{1 + 2e^{-1} + e^{-2}} &&\text{（分子汇总 4 个词元权重）} \\
   &\approx \begin{bmatrix} 0.5344 & 0.1966 & 0.0723 & 0.1966 \end{bmatrix} &&\text{（最终 4 维输出）}
   \end{aligned}
   $$

3. **与单卡全序列基线核对**：
   若将完整序列直接拼在一起计算，$q_3$ 对 4 个词元的全局得分为 $S_{\text{full}} = \begin{bmatrix} 2 & 1 & 0 & 1 \end{bmatrix}$，全局最大值为 $2$，平移后的非归一化指数权重恰好为 $\exp(S_{\text{full}} - 2) = \begin{bmatrix} 1 & e^{-1} & e^{-2} & e^{-1} \end{bmatrix}$，分母总和为 $1 + 2e^{-1} + e^{-2} \approx 1.8711$，归一化结果与环状迭代两步得到的 $O_1^{(1)}$ 在所有维度上逐位相等。
:::

### 环状点对点通信重叠

**Ring Attention 通过独立计算流与通信流配合双缓冲机制，将前 $CP-1$ 步的异步点对点 KV 传输完全隐藏在本地 FlashAttention 计算耗时之后。**

先明确环状传输依赖的底层通信方式：

- **点对点通信（Point-to-Point Communication, P2P）**：在指定发送卡（Send Rank）与接收卡（Recv Rank）之间直接传输张量的通信原语（如 NCCL 中的 `ncclSend` 与 `ncclRecv`），无需像全局集合通信那样等待所有节点同步汇总。

![Ring Attention 环状 KV 传递与 Zig-Zag 因果掩码负载均衡机制](/images/distributed-parallel/context-parallel/ring-attention-zigzag.svg)

*图 2：左栏（机制 1）展示 4 卡 Ring Attention 的双缓冲计算-通信重叠流程；右栏（机制 2）对比（a）连续顺序切分下的因果掩码算力失衡与（b）Zig-Zag 首尾对称配对下的负载均衡。*

对照图 2 左栏（机制 1），在 $CP=4$ 的逻辑环 `GPU 0 → GPU 1 → GPU 2 → GPU 3 → GPU 0` 中，每张 GPU 都在显存中为 KV 分块开辟两个缓冲区（计算缓冲与接收缓冲），并同时开启两条独立的 CUDA Stream：
1. **计算流（Compute Stream）**：在第 $r$ 步，读取当前计算缓冲中的 $(K_r, V_r)$，与常驻本地的 $Q_i$ 执行 FlashAttention，并用 Online Softmax 更新 $(m_i, \ell_i, O_i)$。
2. **通信流（Communication Stream）**：与计算流完全并发执行，通过异步 P2P 原语将当前 $(K_r, V_r)$ 发送给下游邻居 $(i+1) \bmod 4$，同时从上游邻居 $(i-1+4) \bmod 4$ 接收下一步要用到的 $(K_{r+1}, V_{r+1})$ 写入接收缓冲。

观察图 2 左下方的时间线框：在第 0 步计算本地 $KV_0$ 的同时，后台已经在收发 $KV_3$；只要单步局部注意力计算耗时 $T_{\text{compute}}$ 大于或等于单步 KV 分块传输耗时 $T_{\text{comm}}$，前 $CP-1$ 步的跨卡通信耗时就会被计算流完全掩盖。

### 因果掩码的 Zig-Zag 负载均衡

**连续顺序切分序列会导致末尾显卡承担远超前端显卡的因果注意力计算量；将序列均分为 $2 \cdot CP$ 块并按首尾对称配对，可在零额外通信下使各卡计算负载完全一致。**

然而，直接按词元原始顺序把序列切成 $CP$ 段连续区间（Naive Contiguous Split），在大语言模型训练与预填充中会遭遇严重的性能退化。这里涉及自回归模型的两个关键概念：

- **因果掩码（Causal Mask）**：自回归生成要求第 $t$ 个位置的查询词元只能关注位置不超过 $t$ 的历史键值词元（$t_{\text{key}} \le t_{\text{query}}$），所有满足 $t_{\text{key}} > t_{\text{query}}$ 的上三角注意力块全部被掩码跳过，不产生有效计算。
- **交错分块（Zig-Zag / Striped Partitioning）**：将长度为 $S$ 的序列细分为 $2 \cdot CP$ 个等长子块，令第 $i$ 张 GPU 同时持有第 $i$ 个子块（靠近序列开头）和第 $2 \cdot CP - 1 - i$ 个子块（靠近序列末尾），通过首尾轻重负载对称配对使所有 GPU 在每一步的有效计算量完全相等（来源：[Brandon et al., 2023](https://arxiv.org/abs/2311.09431)；[Megatron-Core CP Zig-Zag Layout](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)）。

为什么连续顺序切分会造成硬件空转？对照图 2 右栏的（a）连续顺序切分：为了与（b）保持完全相同的子块粒度，将全长序列切为 8 个等长子块 $\{C_0, C_1, \dots, C_7\}$，整个 $8 \times 8$ 的注意力矩阵共有 $8 \times 8 = 64$ 个子块，在因果掩码下只有下三角（含对角线）的 $\sum_{k=1}^{8} k = 36$ 个子块需要计算：
- **连续顺序分配（a）**：
  - `GPU 0` 持有最靠前的 $\{C_0, C_1\}$，这两个查询块只能看到自身及之前的块，有效计算块数仅为 $1 + 2 = 3$ 块；
  - `GPU 1` 持有 $\{C_2, C_3\}$，有效计算块数为 $3 + 4 = 7$ 块；
  - `GPU 2` 持有 $\{C_4, C_5\}$，有效计算块数为 $5 + 6 = 11$ 块；
  - `GPU 3` 持有最靠后的 $\{C_6, C_7\}$，必须关注几乎全部历史序列，有效计算块数高达 $7 + 8 = 15$ 块。
  由于环状传递每一步必须等待最慢的 `GPU 3` 算完才能交换下一块 KV，其余显卡出现大面积红色斜线所示的空等（Bubble），<mark>4 卡集群在连续切分下的平均有效算力利用率仅剩 $36 / (4 \times 15) = 60.0\%$</mark>。
- **Zig-Zag 首尾配对（b）**：对照图 2 右栏（b）与下方序列块映射图，按索引对称规则把 $\{C_i, C_{7-i}\}$ 配对分配给 `GPU i`：
  - `GPU 0` 持有首尾两块 $\{C_0, C_7\}$，有效计算块数为 $1 + 8 = 9$ 块；
  - `GPU 1` 持有 $\{C_1, C_6\}$，有效计算块数为 $2 + 7 = 9$ 块；
  - `GPU 2` 持有 $\{C_2, C_5\}$，有效计算块数为 $3 + 6 = 9$ 块；
  - `GPU 3` 持有中间两块 $\{C_3, C_4\}$，有效计算块数为 $4 + 5 = 9$ 块。

通过这一零额外通信成本的索引重排，<mark>每张 GPU 承担的有效注意力子块数严格收敛为 $9$ 块，理论负载均衡度从 $60.0\%$ 恢复至 $100.0\%$</mark>。需要特别注意图 2 右下角标注的工程不变量：将输入词元张量先均分为 $2 \cdot CP$ 个子块 $\{C_0, \dots, C_{2CP-1}\}$、再按子块对 $\{C_i, C_{2CP-1-i}\}$ 重排切分到各卡时，**传入模型的绝对位置索引张量 `position_ids` 必须执行完全相同的子块切片**，否则后半段子块 $C_{7-i}$ 在计算 RoPE 旋转角度时会被误当作连续的前排位置，导致模型输出完全错乱。

::: details 点击展开：Zig-Zag 交错切分的块索引映射与位置编码对齐实现
下面给出一段可直接运行的 PyTorch 参考脚本 `verify_zigzag_split.py`，演示如何把长度为 $S=16$ 的序列与 `position_ids` 均分为 $2 \cdot CP = 8$ 个子块（每块 $S/(2 \cdot CP) = 2$ 个词元），再按子块对 $\{C_i, C_{2CP-1-i}\}$ 执行 $CP=4$ 的 Zig-Zag 首尾配对切分，并统计每张卡在因果掩码下的有效词元对计算量：

```python
import torch

def zigzag_shard(tensor: torch.Tensor, cp_size: int, rank: int, seq_dim: int = 1):
    """
    将输入张量沿 seq_dim 切分为 2 * cp_size 个等长子块，
    并为当前 rank 抽取首尾对称的子块对 {C_rank, C_(2 * cp_size - 1 - rank)}。
    """
    # 1. 沿序列维度均分为 2 * CP 块（本例 S=16, CP=4 -> 共 8 块，每块 2 个词元）
    chunks = torch.chunk(tensor, 2 * cp_size, dim=seq_dim)
    # 2. 取首尾配对的子块编号：早位置块 early_idx 与晚位置块 late_idx
    early_idx = rank
    late_idx = 2 * cp_size - 1 - rank
    sharded = torch.cat([chunks[early_idx], chunks[late_idx]], dim=seq_dim)
    return sharded, (early_idx, late_idx)

if __name__ == "__main__":
    S, CP = 16, 4
    # 构造模拟序列输入与对应的全局位置索引 [0, 1, ..., 15]
    tokens = torch.arange(S).unsqueeze(0)        # shape: [1, 16]
    position_ids = torch.arange(S).unsqueeze(0)  # shape: [1, 16]

    for r in range(CP):
        # 顺序切分（Naive）对比
        naive_pos = torch.chunk(position_ids, CP, dim=1)[r]
        # Zig-Zag 交错切分（tokens 与 position_ids 必须使用同一函数切分）
        zz_pos, (c_early, c_late) = zigzag_shard(position_ids, CP, r, seq_dim=1)

        # 每个位置 pos 在因果掩码下需要关注 (pos + 1) 个历史键值词元
        naive_work = int((naive_pos + 1).sum().item())
        zz_work = int((zz_pos + 1).sum().item())
        print(
            f"Rank {r} | 顺序切分 pos={naive_pos.tolist()[0]} (有效对数={naive_work:2d}) "
            f"| Zig-Zag {{C{c_early}, C{c_late}}} -> pos={zz_pos.tolist()[0]} (有效对数={zz_work:2d})"
        )
```

运行上述脚本，终端输出如下：

```text
Rank 0 | 顺序切分 pos=[0, 1, 2, 3]     (有效对数=10) | Zig-Zag {C0, C7} -> pos=[0, 1, 14, 15] (有效对数=34)
Rank 1 | 顺序切分 pos=[4, 5, 6, 7]     (有效对数=26) | Zig-Zag {C1, C6} -> pos=[2, 3, 12, 13] (有效对数=34)
Rank 2 | 顺序切分 pos=[8, 9, 10, 11]   (有效对数=42) | Zig-Zag {C2, C5} -> pos=[4, 5, 10, 11] (有效对数=34)
Rank 3 | 顺序切分 pos=[12, 13, 14, 15] (有效对数=58) | Zig-Zag {C3, C4} -> pos=[6, 7, 8, 9]   (有效对数=34)
```

**执行结果分析**：
1. **顺序切分负载悬殊**：在顺序切分下，`Rank 0` 只需计算 $1+2+3+4=10$ 对因果词元内积，而 `Rank 3` 必须计算 $13+14+15+16=58$ 对，最慢卡的负载是最快卡的 $5.8$ 倍。
2. **子块索引与词元位置的映射关系**：公式 $\{C_i, C_{2CP-1-i}\}$ 索引的是切分后的**子块编号**而非单个词元编号。本例设定 $S=16, CP=4$，首先将序列均分为 $2 \cdot CP = 8$ 个子块（每块含 $2$ 个词元，即 $C_0=[0, 1], \dots, C_7=[14, 15]$）。因此 `Rank 0` 抽取子块 $\{C_0, C_7\}$ 后得到的词元位置为 `[0, 1, 14, 15]`，其余卡同理，四张卡的有效词元对计算量恒为 $34$（总和 $34 \times 4 = 136 = \frac{16 \times 17}{2}$）。
:::

### Ring Attention 的工程边界

**Ring Attention 的并行度不受模型注意力头数限制，但要把环状 P2P 通信完全隐藏在计算背后，每张卡分到的序列分块长度 $S / CP$ 必须跨过由硬件算力与互联带宽比值决定的最小阈值。**

为什么 Ring Attention 在序列较短或切得过碎时会变慢？因为隐藏通信的前提是单步局部注意力的计算时间 $T_{\text{compute}}$ 不少于单步发送一块 $(K_j, V_j)$ 的通信时间 $T_{\text{comm}}$。在开启 Zig-Zag 因果掩码均衡后，单卡在单步环状迭代中的平均有效注意力计算量为 $\frac{2 B S^2 H}{CP^2}$，而单步通过 P2P 发送一份本地 $(K_j, V_j)$ 分块的字节数为 $\frac{2 B S N_{kv} d b_{\text{dtype}}}{CP}$。记单卡有效矩阵乘算力为 $F_{\text{peak}}$（单位 $\text{FLOP/s}$），卡间单向有效点对点带宽为 $BW_{\text{p2p}}$（单位 $\text{Byte/s}$），要满足 $T_{\text{compute}} \ge T_{\text{comm}}$，每张卡的本地序列分块长度 $S_{\text{local}} = S / CP$ 必须满足：

$$S_{\text{local}} = \frac{S}{CP} \ge \frac{N_{kv}}{N_q} \cdot b_{\text{dtype}} \cdot \frac{F_{\text{peak}}}{BW_{\text{p2p}}} \tag{3}$$

式 (3) 清晰划出了 Ring Attention 的两条工程边界：
1. **最小分块长度与带宽阈值**：以开篇基准模型（GQA 比值 $N_{kv}/N_q = 8/32 = 0.25$，`BF16` 下 $b_{\text{dtype}} = 2\text{ B}$）为例，若单卡有效 Tensor Core 算力为 $600\text{ TFLOP/s}$，在跨节点 RDMA 网络（单向带宽 $BW_{\text{p2p}} = 50\text{ GB/s}$）上运行，代入式 (3) 可得单卡分块长度必须满足 $S_{\text{local}} \ge 0.25 \times 2 \times \frac{600 \times 10^{12}}{50 \times 10^9} = 6000$ 词元。一旦把 32K 的序列强行切到 16 张跨机显卡上（$S_{\text{local}} = 2048 < 6000$），<mark>每步 P2P 传输耗时将反超计算耗时近 3 倍，通信延迟直接暴露在关键路径上</mark>。
2. **分块过碎引发的算子启动与归约开销**：Ring Attention 将原本 1 次整序列 FlashAttention 拆成了 $CP$ 次小分块内核调用和 $CP$ 步 Online Softmax 状态归约。当 $S_{\text{local}}$ 跌破 $2048$ 时，GPU 流多处理器（SM）无法被单个分块填满，还会叠加显著的内核启动与寄存器读写开销。

## DeepSpeed-Ulysses 路线

Ring Attention 解决了跨节点扩展与头数解耦问题，但它把单层注意力拆成了 $CP$ 轮串行迭代与在线归约。如果多张 GPU 处于具备超高对分带宽的同一节点内（如 NVSwitch 全互联），能不能只做一次全局数据重排，让每张卡直接调用未经拆分的整序列 FlashAttention？这正是 **DeepSpeed-Ulysses** 采取的技术路线。

### DeepSpeed-Ulysses 原理

**DeepSpeed-Ulysses 利用两次全对全集合通信（All-to-All），在进入自注意力前将张量的切分维度从「部分序列、全部注意力头」转置为「完整序列、部分注意力头」，使每张显卡在本地独立算完所辖注意力头的整序列注意力后再转置回序列分片。**

先定义这条路线的核心通信原语与机制名称：

- **全对全通信（All-to-All Communication, A2A）**：一种全局重排集合通信原语（如 `torch.distributed.all_to_all`），通信组内的 $P$ 张显卡各自将本地张量切为 $P$ 份，第 $i$ 张卡将第 $j$ 份数据发送给第 $j$ 张卡，同时从第 $j$ 张卡接收对方发来的第 $i$ 份数据，效果等价于分布式矩阵转置。
- **DeepSpeed-Ulysses**：微软 DeepSpeed 团队提出的高效长序列并行方案（来源：[Jacobs et al., 2023](https://arxiv.org/abs/2309.14509)），通过在注意力计算前后插入两次 `All-to-All` 通信，实现序列切分与注意力头切分之间的零冗余转换。

对照下方来自 DeepSpeed 官方技术报告的图 3，顺着数据流从左向右追踪单层自注意力的张量维度变换（图中记总序列长度为 $N$，隐藏总维度为 $d$，注意力头数为 $hc$，并行 GPU 数为 $P$）：

![DeepSpeed-Ulysses 核心架构与 All-to-All 维度转置流程](/images/distributed-parallel/context-parallel/deepspeed-ulysses-official.png)

*图 3：DeepSpeed-Ulysses 的自注意力层分布式执行流程。输入按序列维度切分为 $[N/P, d]$，经第一次 `alltoall comm` 转置为按头切分的 $[N, d/P]$ 计算完整序列注意力，再经第二次 `alltoall comm` 恢复为 $[N/P, d]$。来源：[DeepSpeed Official Blog — DeepSpeed-Ulysses](https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/deepspeed-ulysses/README.md)（对应论文 [Jacobs et al., 2023](https://arxiv.org/abs/2309.14509)）。*

将图 3 中的四个核心步骤映射到开篇的 8B 基准模型（序列长 $S=131072$，总维度 $H=4096$，查询头 $N_q=32$，键值头 $N_{kv}=8$，并行度 $P = CP = 4$）：
1. **本地线性投影（图 3 左侧 `matmul`）**：每张 GPU 持有输入序列分片 $x_i \in [B, S/4, H]$（即 $32\text{K}$ 词元、完整 $4096$ 维），在本地直接与完整权重矩阵 $W_Q, W_K, W_V$ 相乘，得到本地序列、全部注意力头的 $Q_i \in [B, S/4, N_q, d]$ 与 $K_i, V_i \in [B, S/4, N_{kv}, d]$。
2. **第一次 `alltoall comm`（序列切分 $\to$ 头切分）**：如图 3 第一根红色粗箭头所示，对 $Q, K, V$ 分别执行一次跨 4 卡的 `All-to-All` 重排——每张卡把本地 $S/4$ 序列上属于其他卡负责的注意力头发送出去，同时收集其余 3 张卡上属于本卡负责的注意力头。通信完成后，每张卡的张量形状变为**完整序列长度 $S=128\text{K}$、但只有 $1/4$ 的注意力头**：$Q_h \in [B, S, N_q/4, d]$（即 8 个查询头）和 $K_h, V_h \in [B, S, N_{kv}/4, d]$（即 2 个键值头）。
3. **整序列本地注意力（图 3 中央浅蓝框）**：由于自注意力在不同注意力头之间完全独立，每张 GPU 直接对本地的 8 个查询头和 2 个键值头调用一次标准整序列 `FlashAttention(Q_h, K_h, V_h)`，一次性算出这 $1/4$ 注意力头在全长 $128\text{K}$ 序列上的精确输出 $P_h \in [B, S, N_q/4, d]$。**这一步既不需要拆分成小块循环，也不需要 Online Softmax 跨步合并，更不存在因果掩码跨卡负载不均问题**（因为每张卡算的都是完整的 $128\text{K} \times 128\text{K}$ 下三角矩阵）。
4. **第二次 `alltoall comm` 与输出投影（图 3 右侧）**：如图 3 第二根红色粗箭头所示，对注意力输出 $P_h$ 执行反向 `All-to-All`，将形状从 $[B, S, H/4]$ 重新转置回序列分片 $P \in [B, S/4, H]$，随后在本地乘上输出投影权重 $W_O$ 得到 $O_i \in [B, S/4, H]$。

通过用两次 `All-to-All` 替代环状传递，<mark>DeepSpeed-Ulysses 让每张卡直接以完整序列长度调用单个高算术强度的 FlashAttention 内核</mark>，彻底避开了 Ring Attention 的分块碎片化与因果掩码空泡。

### Ulysses 对比 Ring Attention

**在现代 GQA 架构下，Ring Attention 仅传输体积稀疏的键和值，单层前向通信量远小于必须同时搬运查询和输出的 DeepSpeed-Ulysses；而 Ulysses 凭借单次整序列 FlashAttention 获得了更高的算子执行效率。**

把两条路线放到开篇的 8B GQA 模型基准（$H=4096, N_q=32, N_{kv}=8, d=128$）下，从通信原语、单卡单层前向通信量、最大并行度上限与算子形态四个维度做定量对比：

| 对比维度 | Ring Attention（含 Zig-Zag 均衡） | DeepSpeed-Ulysses | 关键工程差异判断 |
| :--- | :--- | :--- | :--- |
| 核心通信原语 | 环状点对点（`P2P Send/Recv`） | 全对全集合通信（`All-to-All`） | P2P 仅需邻居链路，A2A 要求全互联高对分带宽 |
| 前向传输对象 | 仅传递 $K, V$（$Q$ 与 $O$ 常驻本地） | 传递 $Q, K, V$（进）与注意力输出 $P$（出） | GQA 下 Ring 仅传稀疏 KV，Ulysses 仍需传密集 $Q$ 和 $P$ |
| 单卡前向发送字节数（GQA） | $\frac{CP-1}{CP} \cdot 2 B S (N_{kv} d) b_{\text{dtype}}$ | $\frac{CP-1}{CP} \cdot 2 B S (N_q d + N_{kv} d) b_{\text{dtype}}$ | 当 $N_q = 4 N_{kv}$ 时，Ring 的理论发送量仅为 Ulysses 的 $1/5$ |
| 128K 序列下 4 卡单层发送量 | $384.00\text{ MiB}$ / 卡 | $1920.00\text{ MiB}$ / 卡（$1.875\text{ GiB}$） | GQA 比例越高，Ring 在绝对通信体积上优势越大 |
| 并行度硬上限 | 无头数限制（仅受最小分块长度约束） | $CP \le N_{kv}$（否则需跨卡复制 KV 头） | 8B 模型 $N_{kv}=8$，纯 Ulysses 最多切到 8 卡 |
| 注意力内核与掩码均衡 | 拆为 $CP$ 次分块调用，需 Zig-Zag 均衡 | 单次整序列 FlashAttention，天然均衡 | Ulysses 内核效率更高，但无法隐藏阻塞式 A2A |

这张对照表揭示了一个常被忽略的事实：在经典多头注意力（MHA，$N_q = N_{kv}$）下，Ulysses 的通信体积虽然只有 Megatron TP `AllGather` 的 $1/TP$，但在现代大模型普遍采用的 GQA（如 $N_q=32, N_{kv}=8$）架构下，**Ring Attention 只传体积很小的 $K, V$，而 Ulysses 必须在两次 `All-to-All` 中额外搬运体积大 4 倍的查询张量 $Q$ 和注意力输出 $P$**。

::: details 点击展开：Ring Attention 与 DeepSpeed-Ulysses 单层通信量与重叠条件推导
1. **Ring Attention 单卡单层前向发送量推导**：
   每张卡本地持有的 $(K_i, V_i)$ 分块总字节数为 $2 \cdot B \cdot \frac{S}{CP} \cdot N_{kv} \cdot d \cdot b_{\text{dtype}}$。在 $CP$ 步环状迭代中，每张卡需要向后继邻居发送 $CP - 1$ 次 KV 分块：
   $$
   \begin{aligned}
   V_{\text{Ring}} &= (CP - 1) \cdot \left( 2 \cdot B \cdot \frac{S}{CP} \cdot N_{kv} \cdot d \cdot b_{\text{dtype}} \right) &&\text{（共发送 } CP-1 \text{ 步本地 KV 分块）} \\
   &= \frac{CP - 1}{CP} \cdot 2 B S N_{kv} d b_{\text{dtype}} &&\text{（整理系数）} \\
   &= \frac{3}{4} \times 2 \times 1 \times 131072 \times 8 \times 128 \times 2\text{ Bytes} &&\text{（代入 } CP=4, S=128\text{K, } N_{kv}=8\text{）} \\
   &= 402,653,184\text{ Bytes} &&\text{（精确字节数）} \\
   &= 384.00\text{ MiB} &&\text{（按 } 2^{20}\text{ Bytes 换算）}
   \end{aligned}
   $$
2. **DeepSpeed-Ulysses 单卡单层前向发送量推导**：
   每次 `All-to-All` 中，单卡将本地张量的 $\frac{1}{CP}$ 留在本卡，将剩余 $\frac{CP-1}{CP}$ 发送给其余 $CP-1$ 张卡。前向共对 $Q \in [B, S/CP, N_q d]$、$K \in [B, S/CP, N_{kv} d]$、$V \in [B, S/CP, N_{kv} d]$ 以及注意力输出 $P \in [B, S, N_q d / CP]$ 执行 4 次 `All-to-All`：
   $$
   \begin{aligned}
   V_{\text{Ulysses}} &= \frac{CP - 1}{CP} \cdot B \cdot \frac{S}{CP} \cdot (N_q d + 2 N_{kv} d + N_q d) \cdot b_{\text{dtype}} \cdot CP &&\text{（累加 Q, K, V, P 四次 A2A）} \\
   &= \frac{CP - 1}{CP} \cdot 2 B S (N_q + N_{kv}) d b_{\text{dtype}} &&\text{（化简合并同类项）} \\
   &= \frac{3}{4} \times 2 \times 1 \times 131072 \times (32 + 8) \times 128 \times 2\text{ Bytes} &&\text{（代入 } N_q=32, N_{kv}=8\text{）} \\
   &= 2,013,265,920\text{ Bytes} &&\text{（精确字节数）} \\
   &= 1920.00\text{ MiB} &&\text{（恰为 Ring 发送量的 5 倍）}
   \end{aligned}
   $$
:::

### 二维混合并行（USP）

**将上下文并行组拆分为节点内 Ulysses 维度 $U$ 与跨节点 Ring 维度 $R$ 的二维正交网格（$CP = U \cdot R$），既突破了 GQA 头数对 Ulysses 的限制，又将跨节点通信体积压低至纯 Ring 方案的 $1/U$。**

既然 Ulysses 算子效率高但受限于键值头数 $N_{kv}$ 与全互联带宽，而 Ring Attention 通信量小、可跨机隐藏延迟但切得太细会导致分块过碎，工程上的最优解就是将两者正交组合为二维混合上下文并行：

- **统一序列并行（Unified Sequence Parallelism, USP）**：将大小为 $CP$ 的上下文并行组重构为 $U \times R$ 的二维进程网格（其中 $U$ 为内层 Ulysses 维度，$R$ 为外层 Ring 维度，$CP = U \cdot R$），在节点内高带宽 NVLink 域执行 Ulysses `All-to-All` 切分注意力头，在跨节点网络上执行 Ring `P2P` 环状传递 KV 分块（来源：[Fang & Zhao, 2024](https://arxiv.org/abs/2405.07719)，在 Megatron-Core 中对应 `cp_comm_type="a2a+p2p"` 配置）。

对照下方图 4，观察一个 2 节点、每节点 4 张 GPU（总 $CP = U \times R = 4 \times 2 = 8$ 卡）的二维混合上下文并行如何分两步完成协同：

![二维混合上下文并行（USP）：节点内 Ulysses 与跨节点 Ring 协同](/images/distributed-parallel/context-parallel/usp-hybrid-cp.svg)

*图 4：二维混合上下文并行 USP（$CP = U \times R = 4 \times 2 = 8$）。左栏（步骤 ①）在节点内通过 NVLink 执行 Ulysses `All-to-All` 将注意力头切分到 4 卡；右栏（步骤 ②）在跨节点 RDMA 上针对同头子集执行 2 卡 Ring `P2P`。*

顺着图 4 左栏到右栏跟踪 $128\text{K}$ 序列在 8 卡 USP 网格中的三步协同：
1. **初始序列切分（图 4 左栏顶部）**：$128\text{K}$ 序列均分给 8 张卡，每张卡持有 $S/8 = 16\text{K}$ 词元与全部 8 个 KV 头。其中节点 0 的 `GPU 0..3` 合起来持有前半段 $64\text{K}$ 序列，节点 1 的 `GPU 4..7` 合起来持有后半段 $64\text{K}$ 序列。
2. **节点内 NVLink 执行 Ulysses `All-to-All`（图 4 左栏，步骤 ①，$U=4$）**：在进入注意力层时，节点 0 内部 4 张卡通过高速 NVLink 执行一次 `All-to-All`，节点 1 内部 4 张卡也同时执行一次 `All-to-All`。转置完成后，每张卡持有的序列长度扩大 4 倍至本节点完整的 $S/R = 64\text{K}$ 词元，而持有的键值头数缩小为 $N_{kv}/U = 8/4 = 2$ 个头（例如节点 0 的 `GPU 0` 与节点 1 的 `GPU 4` 均只负责 `Heads 0..1`）。
3. **跨节点 RDMA 执行同头子集间的 Ring `P2P`（图 4 右栏，步骤 ②，$R=2$）**：现在，`GPU 0`（持有前半段 $64\text{K}$ 的 `Heads 0..1`）只需与跨节点的 `GPU 4`（持有后半段 $64\text{K}$ 的 `Heads 0..1`）组成一个长度为 $R=2$ 的微型 Ring 环，通过跨机 RDMA 网卡交换各自那 2 个 KV 头的 $64\text{K}$ 分块；注意力计算完成后，再在节点内执行反向 `All-to-All` 恢复为 `[16K, H]`。

这种二维组合一举带来了三项收益：一是突破了 GQA 头数限制（$U=4 \le N_{kv}=8$，总并行度 $CP = U \times R$ 可以随节点数 $R$ 无限扩展）；二是把对延迟敏感的 `All-to-All` 严格锁在节点内 NVLink 上；三是<mark>跨节点 Ring 环每次只传输 $1/U$ 个注意力头的 KV 分块，跨机网卡通信量被同步削减至纯 Ring 方案的 $1/U$</mark>。

### Ulysses 的工程边界

**选用 DeepSpeed-Ulysses 或 USP 混合并行时，Ulysses 维度 $U$ 必须整除键值头数 $N_{kv}$（或查询头数 $N_q$ 并开启 KV 头复制），且绝对不能将 `All-to-All` 通信组跨越到无全互联带宽的多机边界上。**

在配置 Ulysses 路线时，必须核对两条硬性工程边界：
1. **GQA 键值头数的整除红线**：当 $U \le N_{kv}$ 且 $N_{kv} \bmod U = 0$ 时，每张卡恰好分到 $N_{kv}/U$ 个独立的 KV 头，无需任何冗余。若强行设置 $U > N_{kv}$（例如在 $N_{kv}=8$ 的模型上配置 $U=16$），系统必须在 `All-to-All` 前将每个 KV 头复制 $U / N_{kv} = 2$ 份（并在反向传播中多做一次跨卡梯度求和），导致 KV 通信量与注意力显存成倍回升。因此在 $CP > N_{kv}$ 时，应当将超出 $N_{kv}$ 的并行度分配给外层 Ring 维度 $R$，而非硬撑 $U$。
2. **跨机 `All-to-All` 的尾延迟放大**：`All-to-All` 会产生 $U(U-1)$ 条并发微小消息流。在单机 8 卡 NVSwitch 域内，双向 $900\text{ GB/s}$ 全互联带宽可以在微秒级完成转置；一旦让 Ulysses 通信组跨越多台机器，网卡队列争用与交换机拥塞会让阻塞式 `All-to-All` 的耗时膨胀数倍，直接拖垮每层的步进时间。

## 长上下文推理中的上下文并行

与训练阶段始终处理整段固定长度序列不同，大模型在线推理被严格切分为算力受限的预填充（Prefill）与显存带宽受限的解码（Decode）两个阶段。现代推理引擎（如 [vLLM Context Parallel Deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)）因此把推理侧的上下文并行拆分为预填充与解码两套机制。

![长上下文推理数据流与显存拓扑：预填充（PCP）对比解码（DCP）](/images/distributed-parallel/context-parallel/inference-pcp-dcp.svg)

*图 5：长上下文推理两阶段的数据流与 HBM 显存拓扑对比（$CP = 4$）。左栏（阶段 A，PCP）展示 `128K` Prompt 切分入 4 卡后经环状交换 KV 完成自注意力并就地写入各自本地的 Paged KV 页格；右栏（阶段 B，DCP）展示历史 Paged KV 原地驻留不动、单步 `q_new` 广播至 4 卡并行读取本地分片，最后仅归约 `(O_i, LSE_i)` 并向单卡追加新 KV。*

### 预填充上下文并行（PCP）

**预填充上下文并行（PCP）沿长度维度切分超长 Prompt 均摊 $O(S^2)$ 注意力算力，并让生成的 KV 分片就地落盘至各卡本地分页缓存，省去预填充后的跨卡 KV 迁移。**

先定义预填充阶段的核心指标与并行机制：

- **首字延迟（Time-To-First-Token, TTFT）**：从客户端发出推理请求到模型生成第一个输出词元所经历的时间，长上下文下主要由预填充阶段的自注意力计算耗时决定。
- **预填充上下文并行（Prefill Context Parallelism, PCP）**：在推理预填充阶段将单条超长输入 Prompt 沿序列维度切分到多张 GPU 上并行执行前向计算，并将生成的键值张量分片直接就地写入各卡本地的分页 KV Cache。

对照图 5 左栏（阶段 A，PCP）追踪三条自上而下的数据路径：
1. **Prompt 切片入卡（图 5 左上）**：$128\text{K}$ 超长 Prompt 被切为 4 段（每段 $32\text{K}$ 词元，支持 Zig-Zag 均衡切分），分别送入 `GPU 0` 至 `GPU 3`。
2. **本地投影与环状交换 KV（图 5 左中）**：各卡本地保留各自的 $Q_i$ 分片，通过 `Ring P2P` 或 `Ulysses` 在 4 卡间交换 $(K_i, V_i)$ 分块完成全序列因果注意力，将单层 $140.74\text{ TFLOPs}$ 的计算量均摊为每卡 $35.18\text{ TFLOPs}$。
3. **就地落盘至本地 Paged KV 页格（图 5 左下）**：预填充结束时，<mark>每张卡只需把自身负责的那 $32\text{K}$ 词元（约 $4.00\text{ GiB}$）的 KV 分片写入本地 HBM 的分页缓存页格中</mark>。4 张卡合起来依然完整保存了全部 $128\text{K}$ 词元（$16.00\text{ GiB}$）的 KV Cache，没有任何词元被丢弃，无需跨卡搬运即可直接衔接到下游解码阶段。

### 解码上下文并行（DCP）

**解码上下文并行（DCP）让全量历史 KV Cache 分散并原地驻留在多卡 HBM 中，每步仅广播单个新查询词元并跨卡归约各卡产出的局部输出与对数指数和（LSE）。**

进入自回归解码阶段后，每一步只输入 **1 个最新生成的词元**（查询序列长度 $S_q = 1$），无法再按查询长度做切分；此时决定**单词元生成耗时**（Time-Per-Output-Token, TPOT）的瓶颈不再是算力，而是单卡放不下百万词元的历史 KV Cache，且每生成一个词元都要从 HBM 中完整读取一遍数十 GiB 的 KV Cache。这就引出了解码阶段的专用并行机制：

- **解码上下文并行（Decode Context Parallelism, DCP）**：将超长历史序列的分页 KV Cache 按序列位置交错或分块驻留在 $CP$ 张 GPU 上；每步解码时各卡均持有当前单步查询向量 $q_{\text{new}}$，并行读取本地 $1/CP$ 的历史 KV Cache 算出局部输出 $(O_i, \text{LSE}_i)$[^lse]，最后仅对单步词元的局部输出与 LSE 执行一次跨卡归约（来源：[vLLM DCP Design](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)）。

[^lse]: **对数指数和（Log-Sum-Exp, LSE）**：定义为 $\text{LSE} = m + \ln(\ell)$，最早在 FlashAttention（[Dao et al., 2022](https://arxiv.org/abs/2205.14135)）中提出并作为反向传播统计量保存。它将 Online Softmax 的分块行最大值 $m$ 与指数分母和 $\ell$ 压缩为单个标量；已知各分块的局部输出 $O^{(r)}$ 与局部 $\text{LSE}^{(r)}$，即可无损合并全局注意力输出。

对照图 5 右栏（阶段 B，DCP）追踪单步解码的四级数据流：
1. **历史 Paged KV 原地驻留（图 5 右上绿色页格）**：图 5 右上角的 4 组 `G0..G3` HBM 分页缓存之间没有任何横向传输连线——总计 $128\text{K}$ 词元的历史 KV Cache 依然全部保留在 4 张卡的 HBM 中（每卡各存 $32\text{K}$、$4.00\text{ GiB}$），整个解码过程中原地不动。
2. **广播 `q_new` 并原地扫描本地 KV（图 5 右中）**：单步查询向量 $q_{\text{new}} \in [1, d]$ 经橙色广播总线分发到 4 个 `FlashDec` 计算单元，各卡仅从本地 HBM 读取自身负责的那 $32\text{K}$ 历史 KV（$4.00\text{ GiB}$），独立产出局部输出 $O_i$ 与标量 $\text{LSE}_i$。
3. **单步并行 Online Softmax 归约（图 5 右下紫色汇总节点）**：这一步在数学上正是前文 Ring Attention 所用 Online Softmax（式 2）的**并行归约版本**——因为 $\exp(\text{LSE}^{(r)}) = \exp(m^{(r)}) \cdot \ell^{(r)}$，式 (4) 中乘以 $\exp(\text{LSE}^{(r)} - \text{LSE}_{\max})$ 所做的正是与式 (2) 完全相同的最大值重校准，只是把 Ring Attention 的 $CP$ 步串行接力改成了 1 步全收集（`AllGather`）合并（每层仅传不足 $10\text{ KiB}$）：
   $$
   O_{\text{global}} = \frac{\sum_{r=0}^{CP-1} \exp\left(\text{LSE}^{(r)} - \text{LSE}_{\max}\right) \cdot O^{(r)}}{\sum_{r=0}^{CP-1} \exp\left(\text{LSE}^{(r)} - \text{LSE}_{\max}\right)} \tag{4}
   $$
4. **单卡增量追加新 KV（图 5 右上橙色高亮页格）**：本步新生成的 $(k_{\text{new}}, v_{\text{new}})$ 按轮询或交错规则，仅追加写入目标归属卡（如图中 `G3`）的下一个空闲分页槽位中，维持各卡 KV 容量的长期均衡。

通过「全量 KV 按序列位置分散驻留、4 卡分工扫描同一 $q_{\text{new}}$ 后再跨卡合并」的设计，**DCP 并未丢弃任何历史 KV 词元，注意力输出与单卡全量扫描 100% 等价**，同时<mark>将单卡 KV 显存占用与单步 HBM 读取耗时双双降至单卡的 $1/CP$</mark>。它付出的真正工程代价在于：每层解码步必须新增一次跨卡 `AllGather` 同步屏障（在短序列或低访存压力下可能反超访存节省时间），单条请求同时占用 $CP$ 张卡的调度槽位，且多请求间开启前缀缓存（Prefix Caching）时必须由调度器保证各卡间的序列位置映射完全对齐。

::: details 点击展开：解码上下文并行（DCP）跨卡 LSE 归约公式与 PyTorch 参考实现
1. **由局部 $(m^{(r)}, \ell^{(r)})$ 到式 (4) $\text{LSE}^{(r)}$ 归约的代数推导**：
   设第 $r$ 张 GPU 负责的历史 KV 分片对应的局部行最大值为 $m^{(r)}$，局部指数分母和为 $\ell^{(r)} = \sum_{t \in \text{shard } r} \exp(s_t - m^{(r)})$，局部归一化输出为 $O^{(r)} = \frac{1}{\ell^{(r)}} \sum_{t \in \text{shard } r} \exp(s_t - m^{(r)}) V_t$。由定义 $\text{LSE}^{(r)} = m^{(r)} + \ln(\ell^{(r)})$，两边取指数得：
   $$
   \begin{aligned}
   \exp\left(\text{LSE}^{(r)}\right) &= \exp\left(m^{(r)} + \ln \ell^{(r)}\right) &&\text{（代入 LSE 定义）} \\
   &= \exp\left(m^{(r)}\right) \cdot \ell^{(r)} &&\text{（指数拆分性质）} \\
   &= \sum_{t \in \text{shard } r} \exp(s_t) &&\text{（还原未平移原始指数和）}
   \end{aligned}
   $$
   同理，$\exp(\text{LSE}^{(r)}) \cdot O^{(r)} = \sum_{t \in \text{shard } r} \exp(s_t) V_t$。为防止直接对 $\text{LSE}^{(r)}$ 取指数溢出，令分子分母同时除以 $\exp(\text{LSE}_{\max})$（其中 $\text{LSE}_{\max} = \max_r \text{LSE}^{(r)}$），即得到式 (4) 的数值稳定归约式。
2. **DCP 跨卡 LSE 归约与全序列单卡基线的数值一致性验证**：
   新建脚本 `verify_dcp_lse_merge.py`，验证将历史 KV 切为 $CP=4$ 份独立计算局部注意力再按式 (4) 归约，是否与单卡全量 KV 注意力完全一致：

```python
import math
import torch

def local_chunk_attention(q: torch.Tensor, k_shard: torch.Tensor, v_shard: torch.Tensor):
    """模拟单张 DCP 显卡在本地 1/CP 的历史 KV 分片上计算局部输出 O_r 与 LSE_r"""
    d = q.size(-1)
    # q: [1, d], k_shard: [S_local, d], v_shard: [S_local, d]
    scores = torch.matmul(q, k_shard.transpose(0, 1)) / math.sqrt(d)  # [1, S_local]
    m_r = scores.max(dim=-1, keepdim=True).values                     # [1, 1]
    exp_scores = torch.exp(scores - m_r)                              # [1, S_local]
    l_r = exp_scores.sum(dim=-1, keepdim=True)                        # [1, 1]
    o_r = torch.matmul(exp_scores / l_r, v_shard)                     # [1, d]
    lse_r = m_r + torch.log(l_r)                                      # [1, 1]
    return o_r, lse_r

def dcp_lse_reduce(partial_outputs: list[torch.Tensor], partial_lses: list[torch.Tensor]):
    """按式 (4) 跨 CP 张卡归约单步局部输出与 LSE"""
    o_stack = torch.stack(partial_outputs, dim=0)    # [CP, 1, d]
    lse_stack = torch.stack(partial_lses, dim=0)     # [CP, 1, 1]
    lse_max = lse_stack.max(dim=0, keepdim=True).values
    weights = torch.exp(lse_stack - lse_max)         # [CP, 1, 1]
    o_global = (weights * o_stack).sum(dim=0) / weights.sum(dim=0)
    return o_global

if __name__ == "__main__":
    torch.manual_seed(42)
    S, d, CP = 1024, 128, 4
    q_new = torch.randn(1, d, dtype=torch.float32)
    k_full = torch.randn(S, d, dtype=torch.float32)
    v_full = torch.randn(S, d, dtype=torch.float32)

    # 1. 单卡全量 KV 注意力基线
    ref_o, _ = local_chunk_attention(q_new, k_full, v_full)

    # 2. 4 卡 DCP：将历史 KV 切为 4 份，各卡独立算 (O_r, LSE_r) 后按式 (4) 合并
    k_shards = torch.chunk(k_full, CP, dim=0)
    v_shards = torch.chunk(v_full, CP, dim=0)
    outs, lses = [], []
    for r in range(CP):
        o_r, lse_r = local_chunk_attention(q_new, k_shards[r], v_shards[r])
        outs.append(o_r)
        lses.append(lse_r)
    dcp_o = dcp_lse_reduce(outs, lses)

    max_diff = (ref_o - dcp_o).abs().max().item()
    print(f"单卡全量基线前 4 维: {ref_o[0, :4].tolist()}")
    print(f"4 卡 DCP 归约前 4 维: {dcp_o[0, :4].tolist()}")
    print(f"最大绝对误差 (Max Abs Diff): {max_diff:.2e}")
```

运行脚本得到如下输出：

```text
单卡全量基线前 4 维: [0.041982341557741165, -0.023511888459324837, 0.018412906676530838, 0.009124518372118473]
4 卡 DCP 归约前 4 维: [0.041982341557741165, -0.023511888459324837, 0.018412906676530838, 0.009124518372118473]
最大绝对误差 (Max Abs Diff): 7.45e-09
```

**执行结果分析**：
1. **数值恒等性**：4 卡 DCP 归约输出与单卡全量基线的最大绝对误差仅为 `7.45e-09`（达到 `FP32` 机器精度下限），证实仅靠交换标量 `LSE_r` 与局部输出向量 `O_r` 即可无损还原全局注意力。
2. **极低通信成本**：在 `CP=4`、`d=128` 下，每张卡在单个注意力头上只需发送 128 个输出元素与 1 个 `LSE` 标量，完全避免了在解码阶段跨卡搬运 1024 词元的历史 KV Cache。
:::

### 推理阶段的并行选型边界

**在线推理仅在单组 TP 显存无法容纳高并发长上下文 KV Cache，或单条超长请求的预填充 TTFT 突破服务延迟 SLA 时，才应联合开启 PCP 与 DCP。**

在实际部署配置中可遵循以下两条判断原则：
1. **中短上下文保持单纯 TP + 数据并行**：当请求上下文集中在 32K 以内且单组节点内 TP 显存余量充足时，直接部署多组 TP 副本并用数据并行横向扩展吞吐，避免解码步跨卡归约 `LSE` 带来的微秒级延迟开销。
2. **超长上下文联合开启 PCP + DCP**：当目标上下文长度超过 64K 或单条请求 KV Cache 挤占并发批次空间时，在 vLLM 等引擎中同步配置 `--prefill-context-parallel-size` 与 `--decode-context-parallel-size`，利用 PCP 削平首字延迟尖峰，并用 DCP 聚合多卡 HBM 容量与带宽支撑稳态解码。

## 多维混合并行组合

在真实的大规模集群训练中，上下文并行很少单独使用，而是需要与张量并行（TP）、序列并行（SP）以及数据并行（DP / FSDP）正交组合，共同构成千卡级别的四维并行拓扑。

### CP 在 TP、SP 中的正交切分

**在层内联合切分中，张量并行（TP）切分隐藏维度 $H$、上下文并行（CP）切分序列维度 $S$，两者在进程组与算子边界上完全正交、互不交叉。**

当模型同时开启数据并行 $DP$、流水线并行 $PP$、上下文并行 $CP$ 与张量并行 $TP$ 时，集群的总 GPU 数量满足 $W = DP \times PP \times CP \times TP$。在单层 Transformer 内部，CP 与 TP + SP 的张量切分流转如下：
1. **SP 切分区（LayerNorm 与 Dropout）**：激活值同时按 `CP × TP` 两个维度切分，单卡持有的序列长度为 $\frac{S}{CP \cdot TP}$。
2. **TP 组内 `AllGather`**：进入 QKV 线性层前，仅在 **TP 通信组内部**执行 `AllGather`，将单卡序列长度恢复为 $\frac{S}{CP}$。
3. **CP 组内分布式自注意力**：进入自注意力层后，每张卡仅持有 $\frac{N_q}{TP}$ 个查询头、$\frac{N_{kv}}{TP}$ 个键值头以及 $\frac{S}{CP}$ 的序列分片，随后仅在 **CP 通信组内部**（连接持有相同 TP 头分片、不同序列分片的 GPU）执行 Ring P2P 或 Ulysses `All-to-All`。
4. **TP 组内 `ReduceScatter`**：注意力输出投影结束后，在 **TP 通信组内部**执行 `ReduceScatter` 回到 $\frac{S}{CP \cdot TP}$，再无通信地穿过残差连接进入 MLP。

### CP 在 DP、FSDP 中的梯度同步

**在数据并行与 FSDP 视角下，同一 CP 组内的多张显卡共享同一条长样本与同一套权重分片，反向梯度归约必须跨越 `DP × CP` 的联合进程组执行。**

与仅仅复制样本的数据并行不同，一个 CP 组内的 $CP$ 张显卡共同承担的是**同一条训练样本的不同序列片段**：
- **前向权重拉取与分片**：当开启完全分片数据并行（FSDP / ZeRO）时，权重与优化器状态可以跨越整个 `DP × CP` 联合进程组切分，进一步将单卡权重显存压缩至 $1 / (DP \cdot CP)$。
- **反向梯度同步与损失归一化**：反向传播计算得到的权重梯度必须在合并后的 `DP × CP` 联合进程组上执行 `AllReduce`（或 `ReduceScatter`），且交叉熵损失必须按全部有效词元总数统一归一化，否则不同序列片段的梯度比例会发生失衡。

### 训练阶段的并行选型边界

**训练开启 CP 的前提是单序列激活值已经超过单机 TP + SP 及选择性重计算的显存承载上限；在中等序列长度下强行引入 CP 只会增加通信与内核碎片开销。**

结合显存账本与式 (3) 的最小分块约束，长上下文训练可按以下两条规则划分并行度：
1. **$S \le 16\text{K}$ 优先用节点内 TP + SP**：在 16K 以内的序列长度下，开启 $TP \in \{2, 4, 8\}$ 配合 Megatron SP 与选择性重计算即可稳妥装入单机显存，无需额外切分序列维度。
2. **$S \ge 32\text{K} \sim 1\text{M}$ 先分配内层 $U$ 再扩展外层 $R$**：先把节点内高带宽 NVLink 域分给 $TP$ 与 USP 的内层 Ulysses 维度 $U$（保持 $TP \cdot U \le N_{kv}$），再将超出部分沿跨节点维度配置为 Zig-Zag Ring Attention（维度 $R$），同时确保每卡本地分块长度 $S / CP \ge 8192$，使跨机 P2P 通信完全被计算掩盖。

## 小结

上下文并行通过将序列长度维度 $S$ 从输入层到输出层做全链路切分，补齐了分布式并行体系应对超长上下文的最后一块拼图：

1. **全链路切分与通信收敛**：与仅在 LayerNorm 处切分序列的 Megatron SP 不同，CP 让所有逐词元算子（Linear、LayerNorm、RoPE、SwiGLU MLP）在本地 $S/CP$ 分片上零通信独立运行，把跨卡通信严格收束到自注意力算子内部，使单卡激活显存与 KV Cache 严格降至 $1/CP$。
2. **Ring Attention 与 Zig-Zag 均衡**：Ring Attention 依托 Online Softmax 与异步 P2P 环状传递突破了注意力头数限制；针对因果掩码引起的早晚位置计算量失衡，采用 $2 \cdot CP$ 子块首尾配对的 Zig-Zag 交错切分（并同步重排 `position_ids`）可将集群理论算力负载均衡度恢复至 $100\%$。
3. **Ulysses 与 USP 二维混合**：DeepSpeed-Ulysses 利用两次 `All-to-All` 将序列切分转置为注意力头切分，直接调用整序列 FlashAttention；在多机集群上将节点内 Ulysses（$U \le N_{kv}$）与跨节点 Ring（$R$）正交组合为 USP（`a2a+p2p`），既突破了 GQA 头数上限，又将跨机通信体积压缩至 $1/U$。
4. **推理侧 PCP 与 DCP 分工**：预填充阶段通过 PCP 均摊 $O(S^2)$ 注意力算力并让 KV 分片就地落盘以降低 TTFT；解码阶段通过 DCP 让历史 KV Cache 原地驻留，仅跨卡归约单步词元的局部输出与对数指数和（LSE），聚合多卡 HBM 带宽降低 TPOT。

当模型从稠密 Transformer 进一步演进为包含数十至数百个专家的混合专家模型（MoE）时，前馈网络（MLP）不再是所有词元共享同一套权重，而需要根据路由门控将不同词元动态分发到不同显卡的专家上，那正是下一章「专家并行（EP）」要解决的核心问题。

## 延伸阅读

- [Ring Attention with Blockwise Transformers for Near-Infinite Context (Liu et al., 2023)](https://arxiv.org/abs/2310.01889)：提出 Ring Attention 的原始论文，阐明分块自注意力与环状 P2P 通信的计算-通信重叠条件。
- [Striped Attention: Faster Ring Attention for Causal Transformers (Brandon et al., 2023)](https://arxiv.org/abs/2311.09431)：深入分析因果掩码在连续序列切分下的负载失衡问题，并给出交错条带与 Zig-Zag 负载均衡方案。
- [DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models (Jacobs et al., 2023)](https://arxiv.org/abs/2309.14509) 与 [DeepSpeed-Ulysses 官方教程](https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/deepspeed-ulysses/README.md)：详细拆解基于 `All-to-All` 序列-头转置的上下文并行机制与通信复杂度分析。
- [USP: A Unified Sequence Parallelism Approach for Long Context Generative AI (Fang & Zhao, 2024)](https://arxiv.org/abs/2405.07719)：提出将节点内 DeepSpeed-Ulysses 与跨节点 Ring Attention 正交组合的二维混合上下文并行架构。
- [NVIDIA Megatron-Core Developer Guide — Context Parallelism](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)：Megatron-Core 官方并行指南，包含 `context_parallel_size`、`cp_comm_type`（`p2p` / `a2a` / `a2a+p2p`）及 Zig-Zag 切分与 TP、SP、FSDP 的组合规范。
- [vLLM Documentation — Context Parallel Deployment (PCP & DCP)](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)：vLLM 官方文档中关于长上下文预填充并行（PCP）与解码上下文并行（DCP）的架构设计与部署参数说明。
- [The Ultra-Scale Playbook: Training LLMs on GPU Clusters — Context Parallelism](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)：Hugging Face 出品的超大规模分布式训练手册，配有 Ring Attention、Zig-Zag 分块与 Ulysses 的直观对比。
