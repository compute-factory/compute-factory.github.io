---
title: 单卡训练与显存账本
description: 拆解单卡大模型训练的核心闭环：前反向计算、样本供给、FP16 与 BF16 混合精度、16N 静态显存账本与激活膨胀、梯度累积、检查点恢复，以及基于 nanochat 的单卡实测对照。
---

# 单卡训练与显存账本

推理阶段只需要把模型权重装进显存并维护键值缓存，一旦进入训练阶段，同样规模的模型在单张 GPU 上却经常直接触发显存不足（Out-of-Memory, OOM）。背后的根因在于训练不是单向的前向推理，而是一个不断读入文本样本、计算预测误差、沿计算图反向求导、保存动量状态并原地更新参数的完整有状态闭环。

理解这个闭环，是后续学习单卡显存优化、算力测量与多卡分布式并行的共同地基。先以一个通用 $1\text{B}$（十亿参数）自回归语言模型建立清晰的心智模型与定量直觉，拆解训练步的数据流、混合精度的数值边界、显存四块账本、梯度累积策略与检查点构成，最后在极简开源训练项目 [nanochat](https://github.com/karpathy/nanochat) 上完成环境搭建、对照实测与断点恢复验证。

## 单步训练闭环

相比推理时权重只读的单向前向过程，单卡训练必须在每个优化步内闭环完成样本构造、误差评估、链式求导与参数改写。拆清这四步的张量流向以及数据如何进入 GPU，就能看清哪些张量瞬间释放、哪些张量长期驻留显存。

### 前向传播、反向求导及优化器

**单步训练是「前向暂存激活 $\to$ 交叉熵算损失 $\to$ 反向消费激活写出梯度 $\to$ 优化器读写动量更新权重」的四步闭环，任意一步张量生命周期判断失误都会导致显存泄漏或数值发散。**

以自回归大语言模型为例，一次完整的参数更新周期围绕四个核心动作展开（参考 [PyTorch Optimization Tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)）：

- **前向传播（Forward Pass）**：把形状为 `[B, T]`（微批次大小 $B$、序列长度 $T$）的整数词元序列送入模型，逐层完成嵌入查表、注意力与前馈网络矩阵乘法，最终输出词表概率映射 `logits`（形状 `[B, T, V]`，$V$ 为词表大小）。为了稍后能够反向求导，前向阶段必须把每一层的输入与中间张量作为**激活值**（Activations）暂存在显存中。
- **损失计算（Loss Computation）**：把 `logits` 与右移一位的目标标签 `targets` 对齐，计算逐词元交叉熵损失（Cross-Entropy Loss）并求均值得到标量 `loss`。
- **反向传播（Backward Pass）**：调用 `loss.backward()`，沿自动微分计算图从输出头逆序走回嵌入层，读取前向阶段暂存的激活值计算各层权重梯度 `p.grad`；每算完一层的梯度，该层不再被下游依赖的激活值即被释放。
- **优化器更新（Optimizer Step）与梯度清零**：调用 `optimizer.step()`，以 **AdamW**（Adam with Decoupled Weight Decay，即带解耦权重衰减的自适应矩估计优化器）为例，结合梯度 `p.grad` 更新一阶动量 $m_t$、二阶动量 $v_t$ 与主权重。随后必须调用 `zero_grad(set_to_none=True)`，因为 PyTorch 默认会把新一步梯度**累加**进现有 `p.grad` 张量而不是覆盖；传 `set_to_none=True` 会直接释放梯度张量缓冲，而不是原地填零占着显存。

![单卡训练单步闭环与张量生命周期](/images/training/single-gpu-training/single-gpu-training-loop.svg)

*图 1：单卡训练一个优化步的完整数据流与张量生命周期（左栏为 CPU 数据供给，中栏为 GPU 前反向循环，右栏为优化器状态更新及检查点落盘）。*

对照图 1 的三栏与步骤编号追踪张量流转：左栏在 CPU 侧把打包好的序列切分成 `inputs` 与 `targets`，经锁页内存一次性异步拷贝（`HtoD`）送入 GPU；中栏依次推进 **① 前向传播**（写出橙色胶囊标注的暂存激活）、**② 交叉熵损失** 与 **③ 反向传播**（消费激活并逐层释放，累加写出 `p.grad`）；当开启梯度累积并重复多轮微步后，梯度沿右侧 `Grads` 通道进入右栏 **④ 优化器更新**，结合常驻的 `FP32` 动量状态改写主权重，新权重再沿顶部蓝色虚线回流开启下一步，并按周期将模型、优化器与读取游标写入检查点。

<mark>训练与推理在计算路径上的分水岭在于：推理前向算完即可丢弃中间状态，而训练前向必须保留各层激活直到反向传播消费完毕，同时还要额外常驻梯度与优化器动量。</mark>

::: details 点击展开：自回归标签错位构造与 zero_grad(set_to_none=True) 内存差异
1. **标签右移一位的统一构造**：自回归语言模型的训练目标是「给定前 $t$ 个词元预测第 $t+1$ 个词元」。因此从数据读取器切出每一行时先申请长度为 $T + 1$ 的整数槽位 `row`，随后按切片切出输入与标签：
   ```python
   inputs = row[:, :-1]   # 取前 T 个位置 [0, 1, ..., T-1]，形状 (B, T)
   targets = row[:, 1:]   # 取右移一位的后 T 个位置 [1, 2, ..., T]，形状 (B, T)
   ```
   这样对模型第 $t$ 个输出位置而言，输入恰好看到截至 $x_t$ 的上下文，损失函数直接拿它去对齐目标 $x_{t+1}$，一次前向并行完成整行 $T$ 个预测点的监督信号计算。
2. **`zero_grad(set_to_none=True)` 的系统意义**：旧式 `optimizer.zero_grad()` 会对每个参数的 `p.grad` 张量调用原地清零 kernel，不仅耗费一次显存写入，还会让整块梯度显存一直保留到下一轮反向结束；设置 `set_to_none=True`（PyTorch 2.x 默认行为）直接把 `p.grad` 引用置为 `None`，交还给 CUDA 缓存分配器供后续前向激活复用，同时避免清零写带宽开销。
:::

### DataLoader 样本供给机制

**训练吞吐不仅取决于 GPU 矩阵算得有多快，还取决于 CPU 数据供给链路能否用锁页内存与定长打包消除 PCIe 等待空泡与填充浪费。**

如果文本数据集在磁盘上以零散长短不一的段落存放，直接送入模型会撞上两类基础工程问题：一是 CPU 读取、分词编码与 PCIe 搬运慢于 GPU 计算，导致显卡空等；二是把短句填充（Padding）到统一长度 $T$ 时，大量计算算力浪费在无意义的 `<pad>` 占位符上（参考 [PyTorch Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)）。

对应图 1 左栏，现代轻量训练代码通常用三项基础机制稳住样本供给：

| 机制 | 核心动作 | 解决的工程问题 |
| :--- | :--- | :--- |
| **文档拼接打包（Packing）** | 用 `<\|bos\|>` 分隔多篇文档并填满 `T+1` 槽位，不塞 `<pad>` | 消除短样本填充带来的无效算力与激活显存浪费 |
| **锁页缓冲（Pinned Memory）** | 在 CPU 侧预分配 `pin_memory=True` 连续缓冲区 | 允许 DMA 控制器直接通过 PCIe 异步搬运数据，跳过操作系统换页拷贝 |
| **单次批量传输（HtoD）** | 把 `inputs` 与 `targets` 拼在同一块 CPU 缓冲后单次 `copy_(..., non_blocking=True)` | 把两次小拷贝与多次 Python 列表构造压成一次异步设备拷贝 |

在实际项目中，如 `nanochat` 的 `dataloader.py` 会预分配一块连续的 `cpu_buffer` 存放 `[inputs | targets]` 与对应的 GPU 持久缓冲区 `gpu_buffer`，一边让 GPU 执行当前微步的前反向计算，一边在 CPU 端预取下一批词元张量。<mark>每个有效微批次在单卡上包含的词元数量等于 `device_batch_size × max_seq_len`，这也是后续核算激活显存与梯度累积步数的最小计算单元。</mark>

## 混合精度训练

既然 `FP32`（单精度浮点数）数值范围宽、精度高，全流程都用 `FP32` 看起来最稳妥；但单卡算力与显存容量极其有限，现代训练几乎全部转向半精度参与前向与反向计算。核心原因不仅是显存减半与硬件 Tensor Core 吞吐翻倍，更在于 `FP16` 与 `BF16` 截然不同的指数位宽决定了梯度是否会直接下溢归零。

### 混合精度训练原理

**混合精度训练通过「低精度执行前反向矩阵乘 + FP32 保留主权重与优化器累加」的分工，在不损失模型收敛精度的前提下将激活显存减半并释放硬件低精度矩阵算力。**

神经网络训练中之所以不能把所有张量一刀切地降成 16 位浮点数，是因为参数更新量（学习率 $\eta \times$ 梯度 $g_t$）往往远小于权重本身。当权重约为 $1.0$ 而更新量只有 $10^{-5}$ 量级时，在尾数精度较低的 16 位格式下直接做 `w - 1e-5` 会发生舍入吞没（即数值加减后权重纹丝不动）。

为此，**混合精度训练（Mixed-Precision Training）**（参考 [NVIDIA Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)）确立了两条分工规则：

1. **计算走半精度（`BF16` 或 `FP16`）**：占计算量绝大部分的线性层矩阵乘法（GEMM）与注意力前反向计算使用 2 字节半精度执行，激活张量占用直接减半，并触发 GPU Tensor Core 的高倍算力吞吐。
2. **状态更新回 `FP32`**：优化器内部维护一份 4 字节 `FP32` **主权重（Master Weights）** 副本与动量状态，每步先将半精度梯度转回 `FP32` 完成精确的参数更新，再把更新后的主权重截断或转换为半精度供下一步前向使用；同时 `Softmax` 与交叉熵损失等对累加精度敏感的归约算子也在 `FP32` 下完成。

![FP32、BF16 与 FP16 位宽及混合精度执行流](/images/training/single-gpu-training/precision-format-comparison.svg)

*图 2：FP32、BF16 与 FP16 三种浮点格式的比特分配对比（上方）及 BF16 与 FP16 两类混合精度执行路径差异（下方）。*

对照图 2 上半部分的比特位宽分配，三种格式都遵循 IEEE 754 符号位（Sign）、指数位（Exponent）与尾数位（Mantissa）三段编码：

| 浮点格式 | 总位宽（字节） | 位宽分配（符号 / 指数 / 尾数） | 数值动态范围 | 工程特性 |
| :--- | :---: | :---: | :---: | :--- |
| **FP32（单精度）** | 32 bit（4 B） | 1 / 8 / 23 | $\approx \pm 3.4 \times 10^{38}$ | 精度与范围兼备，担任主权重、Loss 与优化器状态基准 |
| **BF16（Brain Float 16）** | 16 bit（2 B） | 1 / 8 / 7 | $\approx \pm 3.4 \times 10^{38}$ | 保留完整 8 位指数，范围对齐 FP32，仅尾数缩为 7 位 |
| **FP16（IEEE 半精度）** | 16 bit（2 B） | 1 / 5 / 10 | 最大 $\pm 65504$，最小正规数 $6.1 \times 10^{-5}$ | 尾数较密但指数位仅 5 位，极易发生梯度下溢归零 |

<mark>决定训练是否稳定不崩溃的关键首先是指数位宽决定的动态范围，而非尾数位宽：BF16 宁可只留 7 位尾数也要保住 8 位指数，正是为了让深层网络的梯度不至于跌出表示下限。</mark>

### 典型精度格式及边界

**现代具备原生硬件支持的 GPU 优先采用 `BF16` 直通路径；仅在缺乏 `BF16` 算力单元的老架构显卡上才退回 `FP16` 并必须配合动态损失缩放。**

对应图 2 下半部分的两条执行流，工程上根据显卡代际与框架接口分两条路径实现混合精度：

#### FP16 梯度下溢及 Loss Scaling

在只具备 `FP16` Tensor Core 的老架构显卡上，虽然权重与激活参数很少超过 `65504`，但反向传播逐层相乘产生的梯度幅值常常跌破 `FP16` 的表示下限（正规数下限约 $6.1 \times 10^{-5}$，含非正规数极限约 $5.96 \times 10^{-8}$），导致大量梯度被硬件截断成精确的 `0.0`，模型停止收敛。

![FP16 激活梯度分布与可表示范围边界](/images/training/single-gpu-training/nvidia-fp16-gradients.png)

*图 3：典型模型反向传播中的激活梯度幅值对数分布与 FP16 可表示范围边界（左侧大量小梯度直接归零）。来源：[NVIDIA Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)。*

图 3 直观揭示了这一失效边界：横轴为梯度绝对值的 $\log_2$ 幅度，红线左侧（$< 2^{-24}$）在 `FP16` 中全部变成零，红线与蓝线之间落入精度稀疏的非正规数区。**损失缩放（Loss Scaling）** 的做法极其直接：如图 2 右下角轨道所示，在调用 `.backward()` 前先把标量 `loss` 乘以放大倍数 $S$（例如 $S = 65536$），根据链式法则线性性，反向传出的所有梯度也会同步放大 $S$ 倍并整体右移进 `FP16` 安全区间；进入 `optimizer.step()` 之前，再由 `GradScaler` 把梯度乘以 $1/S$ 还原到真实尺度（参考 [PyTorch Automatic Mixed Precision Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)）。若某一步因 $S$ 过大触发 `Inf` 或 `NaN` 溢出，`GradScaler` 会直接跳过本次参数更新并把 $S$ 减半，若连续多步稳定则再调大 $S$。

#### BF16 优势及框架实现

在 Ampere（SM 80）及更新架构的 GPU 上，`BF16` 拥有与 `FP32` 完全相同的 8 位指数，最小正规数低至 $\approx 1.18 \times 10^{-38}$，直接覆盖图 3 左侧全部分布区域。因此如图 2 左下角轨道所示，**`BF16` 混合精度完全不需要 Loss Scaling，也省去了 `GradScaler` 的反缩放与溢出扫描开销**。

在代码落地层面存在两种常见风格：
- **PyTorch 自动混合精度（AMP）**：通过 `with torch.autocast(device_type="cuda", dtype=torch.bfloat16):` 上下文管理器包裹前向与损失计算，由 PyTorch 按算子白名单自动决定矩阵乘走 `BF16`、规约/交叉熵走 `FP32`；参数本身以 `FP32` 存放。
- **显式精度控制（如 `nanochat`）**：不使用 `torch.autocast`，而是由全局常量 `COMPUTE_DTYPE`（SM 80+ 自动设为 `bfloat16`）显式控制。词嵌入层直接存成 `BF16` 省显存，而自定义 `Linear` 层把主权重保持为 `FP32`，在 `forward` 里显式执行 `F.linear(x, self.weight.to(dtype=x.dtype))`，最后把 `logits` 转回 `.float()` 算交叉熵；当强行切换为 `float16` 时，训练脚本仍会启用 `GradScaler`。

::: details 点击展开：PyTorch AMP 标准模板与 nanochat 显式混合精度实现对照
1. **PyTorch `autocast`（BF16，无需 GradScaler）**：
   ```python
   # 模型权重与 AdamW 优化器状态保持 FP32 主副本
   model = Model().cuda()
   optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

   for inputs, targets in loader:
       optimizer.zero_grad(set_to_none=True)
       # 仅在前向与损失计算区间开启 BF16 自动精度分配
       with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
           loss = model(inputs, targets)
       loss.backward()
       optimizer.step()
   ```
2. **PyTorch `autocast`（FP16，必须搭配 GradScaler）**：
   ```python
   scaler = torch.amp.GradScaler("cuda")
   for inputs, targets in loader:
       optimizer.zero_grad(set_to_none=True)
       with torch.autocast(device_type="cuda", dtype=torch.float16):
           loss = model(inputs, targets)
       scaler.scale(loss).backward()  # 放大损失避免 FP16 梯度下溢
       scaler.step(optimizer)         # 先 unscale_(1/S) 并检查 inf/nan，安全才更新
       scaler.update()                # 动态调整下一轮缩放因子 S
   ```
3. **`nanochat` 显式转换方式（`nanochat/gpt.py`）**：
   ```python
   class Linear(nn.Linear):
       def forward(self, x):
           # 主权重 self.weight 保留 FP32，前向乘法前按输入激活 x.dtype（如 bf16）临时转换
           return F.linear(x, self.weight.to(dtype=x.dtype))
   ```
   相比黑箱式上下文拦截，显式在 `Linear` 和 `logits.float()` 处写明数据类型转换更容易静态追踪每张张量的字节宽度，并可在不支持 `BF16` 的老卡上通过 `NANOCHAT_DTYPE=float16` 无缝开启 `GradScaler`。
:::

## 训练显存账本

很多初学者用「模型参数量 $\times 2$ 字节」去估算训练需要多大的显卡，结果一跑代码就立刻 OOM。这正是因为只算了权重本身，漏掉了另外三块往往远超权重容量的训练状态；只有把这四块账逐一拆清，才能在开跑前准确预判单卡能放多大批量、多大模型。

### 显存四块构成原理

**单卡训练峰值显存由「模型权重 + 反向梯度 + 优化器状态」三项静态基座，加上随批量与序列长度剧烈爬坡的「前向激活值」共同决定；且完整峰值通常出现在第 2 个训练步而非第 1 个前向。**

在单卡 GPU 显存中，除去 PyTorch CUDA 上下文与分配器本身预留的少量基础缓冲（通常数百 MB 至 1–2 GB，视驱动与 CUDA 版本而定）外，模型训练消耗的张量显存严格归入四个账本条目（参考 [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)）：

1. **模型权重（Weights）**：参与前反向计算的参数本体。
2. **反向梯度（Gradients）**：每个可训练参数对应一份同形状梯度张量，用于累加当前步的导数方向。
3. **优化器状态（Optimizer States）**：AdamW 为每个参数额外维护的一阶动量 $m_t$、二阶动量 $v_t$ 以及混合精度下的 `FP32` 主权重。
4. **前向激活值（Activations）**：前向经过每一层时必须缓存下来、供反向求导链式法则使用的中间输出张量。

![单卡训练显存四块构成与单步时间线水位](/images/training/single-gpu-training/training-memory-breakdown.svg)

*图 4：标准 AdamW 训练每参数字节构成（左栏）与前两个训练步的 GPU 显存水位演化（右栏）。*

观察图 4 右栏的显存时间线水位曲线，单卡训练有一个极易踩坑的运行规律：模型初始化完成后（`Init`），显存里只有权重；`Fwd1` 阶段激活迅速爬升至首步峰值；`Bwd1` 阶段随着反向传播逆序释放激活、同时生成梯度，水位先回落再平稳；进入 `Opt1` 时，PyTorch 的 `AdamW` 才会**懒初始化**（Lazy Initialization）分配一阶与二阶动量张量，将常驻水位瞬间抬高一大截！因此，<mark>第 1 步前向跑完哪怕没 OOM，到了第 2 步前向（`Fwd2`）将激活峰值叠加到已经常驻的优化器状态之上，才会触发真正的稳态显存最高峰。</mark>

### 静态模型状态 16N 拆账

**在主流混合精度 + AdamW 训练下，一个拥有 $N$ 个参数的模型仅静态模型状态就需要 $16N$ 字节显存（若以 FP32 存储梯度则升至 $18N$ 字节），相当于半精度权重的 8 至 9 倍。**

结合图 4 左栏的四个堆叠柱，按模型总参数量 $N$ 逐项核算三种典型训练配置与推理只读基线的静态字节数，并代入贯穿基准 **$1\text{B}$（$10^9$）参数量**换算为直观容量：

$$M_{\text{static}} = \underbrace{2N}_{\text{BF16 权重}} + \underbrace{2N}_{\text{BF16 梯度}} + \underbrace{4N}_{\text{FP32 主权重}} + \underbrace{8N}_{\text{AdamW } m_t, v_t} = 16N \text{ Bytes} \tag{1}$$

| 训练 / 运行模式 | 计算权重 | 梯度 | FP32 主权重 | 优化器动量 | 静态总字节 | $1\text{B}$ 模型理论占用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 推理只读（不含 KV）** | $2N$ | $0$ | $0$ | $0$ | $2N$ | $2.0\text{ GB}$（$1.86\text{ GiB}$） |
| **纯 FP32 AdamW** | $4N$ | $4N$ | 与计算权重共用 | $8N$ | $16N$ | $16.0\text{ GB}$（$14.90\text{ GiB}$） |
| **混合精度（BF16 梯度）** | $2N$ | $2N$ | $4N$ | $8N$ | $16N$ | $16.0\text{ GB}$（$14.90\text{ GiB}$） |
| **混合精度（FP32 梯度）** | $2N$ | $4N$ | $4N$ | $8N$ | $18N$ | $18.0\text{ GB}$（$16.76\text{ GiB}$） |

注：部分训练框架（如 PyTorch `autocast` 默认让梯度保持与 `FP32` 参数一致的 `4N`，或在工程实践中单独开辟 `FP32` 梯度累加缓冲区防止梯度精度损失）会形成 `18N` 或含双份权重+FP32梯度的 `20N` 配置；表内同时列出十进制 `GB`（$10^9$ 字节）与 GPU 实测使用的二进制 `GiB`（$2^{30}$ 字节）。

从式（1）与上表即可一眼看破「为什么 24 GB 显卡跑不动 7B 全量训练」：对 $7\text{B}$ 模型而言，半精度推理静态权重只要 $14\text{ GB}$，但标准混合精度 AdamW 训练的静态状态高达 $16 \times 7 \times 10^9 = 112\text{ GB}$，还没算激活值就已经超出一张 24 GB 显卡容量的 4 倍以上。<mark>其中优化器状态与主权重两项（$12N$）独自吞掉了静态显存的 $75\%$。</mark>

::: details 点击展开：1B 与 7B 静态显存一步一换行核算及 nanochat MuonAdamW 差异说明
1. **标准混合精度 AdamW（BF16 梯度，16N）代入 $N = 10^9$（1B）与 $N = 7 \times 10^9$（7B）**：
   $$
   \begin{aligned}
   M_{\text{static}}(1\text{B}) &= (2 + 2 + 4 + 8) \times 10^9 &&\text{（按 16N 逐项求和）} \\
   &= 16 \times 10^9\text{ Bytes} &&\text{（展开字节总量）} \\
   &= 16.0\text{ GB} &&\text{（换算十进制 GB）} \\
   &\approx 14.90\text{ GiB} &&\text{（除以 } 1024^3 \text{ 得 GiB）}
   \end{aligned}
   $$
   同理代入 $N = 7 \times 10^9$：
   $$
   \begin{aligned}
   M_{\text{static}}(7\text{B}) &= 16 \times 7 \times 10^9 &&\text{（代入 7B 参数量）} \\
   &= 112 \times 10^9\text{ Bytes} &&\text{（得到总字节数）} \\
   &= 112.0\text{ GB} &&\text{（换算十进制 GB）} \\
   &\approx 104.31\text{ GiB} &&\text{（除以 } 1024^3 \text{ 得 GiB）}
   \end{aligned}
   $$
2. **为什么 PyTorch `autocast` 下实测常见也是 `16N`**：当直接把 `FP32` 模型包在 `torch.autocast('cuda', dtype=torch.bfloat16)` 中并用 `torch.optim.AdamW` 更新时，参数和梯度均为 `FP32`（`4N + 4N = 8N`），优化器 `exp_avg` 与 `exp_avg_sq` 同为 `FP32`（`4N + 4N = 8N`），加起来刚好也是 **`16N`**，且无需额外保存单独的 `2N` 副本（`autocast` 在执行线性层乘法时临时转换后即销毁，与 `nanochat` 的 `Linear.forward` 相同）。
3. **`nanochat` 的 `MuonAdamW` 状态更轻**：在后续动手实战使用的 `nanochat` 中，词嵌入、输出头和标量参数走标准 `AdamW`，而 Transformer Block 内部的二维权重矩阵改走 **Muon** 优化器（`nanochat/optim.py`）。Muon 对每个矩阵只维护一份一阶动量 `momentum_buffer` 和一份按行/列均值压缩的因子化 `second_momentum_buffer`（向量级而非完整矩阵级），因此 `nanochat` 实测的优化器常驻显存与落盘文件体积都会小于全量 `16N` AdamW。
:::

### 动态激活值缩放规律

**静态模型状态仅由参数量 $N$ 锁死，而前向激活值显存直接随单卡微批次大小 $b$ 线性膨胀、随序列长度 $S$ 二次增长，是调大吞吐时触发 OOM 的首要变量。**

对给定模型结构，参数、梯度与优化器状态一旦选定精度就是固定常数；与之相反，前向传播期间保留下来的激活张量（各层输入的残差流 `x`、`Q/K/V` 投影、注意力得分图、MLP 中间隐状态等）的体积完全取决于本次送入多少条序列、每条有多长。设模型层数为 $L$、隐藏维度为 $d$、注意力头数为 $n_{\text{head}}$、单卡微批次样本数为 $b$、序列长度为 $S$，在标准半精度混合训练下，Transformer 激活总字节数遵循清晰的缩放趋势（具体层内系数推导见后续《显存与激活值优化》）：

$$M_{\text{act}} \propto L \cdot b \cdot S \cdot d \tag{2}$$

式（2）中的第一项告诉初学者两件最实用的排错直觉：
- 在序列长度 $S$ 固定（如 `512` 或 `2048`）时，**把单卡微批次 `device_batch_size` 放大 4 倍，激活显存就会成比例放大约 4 倍**（而注意力矩阵 `S × S` 项更会随序列长度平方增长）；
- 当显卡已经装得下静态权重与优化器状态（图 4 右栏的蓝绿底座），只要把单卡微批次 $b$ 调小（如从 `16` 降到 `4` 或 `1`），就能立刻把高耸的橙色激活尖峰压平进显存安全线以内。

至于当序列极长连 `b = 1` 都装不下时如何用重计算换显存、如何处理显存碎片，则将在后续《显存与激活值优化》专题展开。

## 梯度累积

把单卡微批次 `device_batch_size` 压小虽然能救下显存，却顺带把每次更新参数看到的样本数缩水了——过小的有效批次会让梯度噪声剧烈抖动，影响模型最终收敛质量。梯度累积正是用来把「单次物理前反向能装多少（显存上限）」和「优化器每更新一步看多少（训练数学效果）」解耦的基础机制。

### 梯度累积原理

**梯度累积通过连续跑完 $K$ 个小微批次的前向与反向并叠加梯度，使优化器每更新一次看到的等效全局批次扩大 $K$ 倍，同时显存峰值始终锁定在单个微批次水平。**

设每次送入 GPU 的单卡微批次包含 $b$ 条长度为 $S$ 的序列（单微步词元数 $b \cdot S$），目标每步更新需要处理 $B_{\text{total}}$ 个词元。**梯度累积（Gradient Accumulation）** 将一次完整的参数更新拆成连续 $K$ 个**微步**（Micro-Step）执行：

$$K = \frac{B_{\text{total}}}{b \cdot S} \tag{3}$$

![梯度累积原理：连续多轮前反向叠加进同一份梯度缓冲后再统一更新](/images/training/single-gpu-training/hf-grad-accumulation.png)

*图 5：梯度累积执行机制示意：3 组微批次依次走完前向与反向（蓝线与橙线），梯度持续累加到同一组红色梯度张量上，待全部微步结束后再统一执行一次优化器参数更新。来源：[Hugging Face — The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。*

对照图 5 从上至下的四层结构：
1. 在第 $1$ 至第 $K$ 个微步中，模型权重保持不变，每轮仅把 $b$ 条样本送入 GPU 完成前向传播并暂存对应这 $b$ 条样本的激活值，反向算完该微步梯度并累加进共享的红色梯度张量后，**该微步的激活值立刻释放**；
2. 这意味无论累积步数 $K$ 设为 $4$ 还是 $32$，GPU 同一时刻只需要装得下 $1$ 个微批次的激活值，多出来的只是 $K$ 轮串行计算时间；
3. 直到第 $K$ 个微步反向全部叠加完成，才执行一次绿色的 `optimizer.step()` 完成权重更新，并调用 `zero_grad(set_to_none=True)` 开启下一个大步。

<mark>梯度累积用线性增加的串行计算步骤，换取了单卡显存峰值不随目标大 Batch 膨胀的自由度。</mark>

### 损失平均及显存收益边界

**梯度累积必须在每次 `.backward()` 前将标量损失除以累积步数 $K$，否则等效学习率与梯度步长会被错误放大 $K$ 倍；同时梯度累积只压缩动态激活显存，无法减少一字节静态权重或优化器状态。**

在代码实现中，有两个初学者极易遗漏的细节与边界条件：

- **为什么要写 `loss = loss / grad_accum_steps`**：PyTorch 的 `F.cross_entropy(..., reduction='mean')` 返回的是单个微批次内 $b \cdot S$ 个词元的**局部平均损失**，而 `.backward()` 默认对多轮调用的梯度执行**直接相加**。如果不先除以 $K$，跑完 $K$ 个微步后 `p.grad` 里存放的梯度之和等价于把全局平均梯度放大了 $K$ 倍；只有先缩放损失再反向（`loss = loss / K; loss.backward()`），最终累加出的梯度才会与一次性跑完大批量 $K \cdot b$ 严格相等。
- **为什么不能用它救静态显存不足**：如图 4 与图 5 所示，权重、梯度和优化器状态（$16N$）一直常驻显存，哪怕把 `device_batch_size` 调到 `1`、把 $K$ 调得再大，静态基座依然纹丝不动；只有当静态基座已经放得下、仅剩动态激活把卡撑爆时，调小 $b$ 配合梯度累积才有效。

::: details 点击展开：算法 1（单卡混合精度与梯度累积标准训练步伪代码）
> **算法 1：单卡混合精度与梯度累积训练步**（参考 [PyTorch AMP Examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) 与 `nanochat/scripts/base_train.py`）
> - **输入**：模型参数 $\theta$，优化器 $\text{Opt}$，微批次大小 $b$，序列长度 $S$，累积步数 $K$，混合精度缩放器 $\text{Scaler}$（仅 `FP16` 时启用）
> - **输出**：完成一次全局批大小 $K \cdot b \cdot S$ 更新后的参数 $\theta$
>
> 1. $\text{Opt.zero\_grad}(\text{set\_to\_none}=\text{True})$
> 2. **for** $k = 1$ **to** $K$ **do**
> 3. &emsp;从 DataLoader 获取微批次 $(x_k, y_k)$，形状均为 $[b, S]$
> 4. &emsp;前向计算标量交叉熵平均损失 $\mathcal{L}_k \leftarrow \text{Loss}(f_\theta(x_k), y_k)$
> 5. &emsp;按累积步数归一化 $\tilde{\mathcal{L}}_k \leftarrow \mathcal{L}_k / K$
> 6. &emsp;**if** 使用 `FP16` **then** $\text{Scaler.scale}(\tilde{\mathcal{L}}_k).\text{backward}()$ **else** $\tilde{\mathcal{L}}_k.\text{backward}()$
> 7. **end for**
> 8. **if** 使用 `FP16` **then** $\text{Scaler.step}(\text{Opt})$ 并 $\text{Scaler.update}()$ **else** $\text{Opt.step}()$
:::

## 检查点恢复

大模型单卡训练动辄持续数小时到数天，如果只把模型权重单独存进磁盘，一旦训练中途断电或显存异常退出，重新拉起时丢失了优化器动量与数据读取进度，后续收敛轨迹与损失曲线就会出现剧烈跳变甚至重复训练同一批老数据。

### 训练检查点构成

**一个可无损续训的训练检查点（Checkpoint）必须至少同时持久化四类状态：模型权重、优化器内部状态、当前步数与调度器进度、以及数据加载器读取游标。**

很多新手在手写脚本时只保存 `model.state_dict()`，用于推理没问题，但用于**断点续训**（Resume Training）则远远不够（参考 [PyTorch Saving & Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)）。一次完整的训练检查点需要落盘三组互补文件（以 `nanochat/checkpoint_manager.py` 的实际目录组织为例）：

| 检查点组成部分 | 文件示例（`nanochat`） | 核心保存内容 | 缺少它恢复训练时的后果 |
| :--- | :--- | :--- | :--- |
| **模型权重与配置** | `model_000010.pt` | 所有层参数张量 `state_dict` | 无法恢复网络当前学到的参数值 |
| **优化器状态** | `optim_000010_rank0.pt` | AdamW `exp_avg`、`exp_avg_sq`、`step`（或 Muon 动量缓冲） | 动量清零导致前期更新方向突变、学习率偏差修正步数错乱 |
| **训练循环元数据** | `meta_000010.json` | `step`、模型结构 `model_config`、历史最优指标 `min_val_bpb`、EMA 平滑损失 | 恢复后无法知道学习率衰减走到哪一步，学习率重启飙高引发 Loss Spike |
| **数据加载器游标** | 嵌入 `meta_000010.json` 的 `dataloader_state_dict` | 数据集 `epoch`、文件分片下标 `pq_idx` 与行组下标 `rg_idx` | 从头重读第 0 个文件分片，对前面样本过拟合 |

观察文件体积比例也能直观印证前文显存账本：在单卡训练落盘时，`optim_000010_rank0.pt` 往往比 `model_000010.pt` 体积更大，因为里面装满了每个参数的高精度动量张量。

### 断点续训一致性机制

**从检查点恢复训练时，必须用 `strict=True` 完整核对权重键值、同步加载优化器状态与数据游标，并保持模型超参数与分词器词表大小严格一致。**

在工程实现中，恢复训练不能先随便初始化再跑两步然后覆盖，而要在进入训练循环前完成三步对齐：
1. **模型骨架与配置对齐**：先读取 `meta_<step>.json` 中的 `model_config`（包含 `n_layer`、`n_embd`、`vocab_size`、`sequence_len`）重建同结构模型，确认当前分词器词表大小与检查点完全匹配；
2. **权重与优化器零拷贝/高精度恢复**：调用 `load_checkpoint` 分别把模型参数载入 `model.load_state_dict(..., strict=True, assign=True)`、把优化器状态载入 `optimizer.load_state_dict(...)`；
3. **循环计数器与数据流接续**：把循环变量 `step`、`total_training_time` 设为检查点值，并把 `dataloader_state_dict` 传入数据加载器初始化参数 `resume_state_dict`，让数据指针直接跳过已学过的分片与行组，无缝接入第 `step` 步的验证与梯度更新。

<mark>判断是否真正实现无损断点续训的黄金标准，是恢复后在当前步立刻重测验证集指标（如 `val_bpb`）应与中断前完全一致，且学习率乘数 `lrm` 与数据游标连续向前推进。</mark>

## 入门动手实战

理解了前反向闭环、混合精度、显存四块账本、梯度累积与检查点恢复后，接下来直接动手跑通一个真实可复现的 LLM 单卡训练项目 [`nanochat`](https://github.com/karpathy/nanochat)。实战将从独立隔离环境与源码拉取开始，依次跑通精度模式对照、固定总批次改变微批次激活显存对照，以及第 10 步保存检查点并断点恢复验证。

### 环境搭建及数据准备

**实战仅假定读者本机已安装基础 Python（3.10+）与可用的 NVIDIA CUDA 驱动环境，通过独立目录与环境隔离完成 `nanochat` 拉取、少量 ClimbMix 分片下载及分词器准备。**

先在工作目录创建独立实验空间，避免污染全局 Python 环境：

```bash
mkdir -p ~/compute_factory_lab
cd ~/compute_factory_lab
```

- **目录隔离说明**：请将 `~/compute_factory_lab` 替换为本机实际存放实验代码与数据的路径，后续清理时直接删除该目录即可。

接着克隆 `nanochat` 仓库并进入项目根目录：

```bash
git clone https://github.com/karpathy/nanochat.git
cd nanochat
```

- **仓库说明**：`nanochat` 是极简自包含的 LLM 全流程训练实验框架，预训练核心入口为 `scripts/base_train.py`，模型定义位于 `nanochat/gpt.py`。

然后配置包管理工具 `uv` 并创建虚拟环境安装 GPU 依赖（若本机尚未安装 `uv`，首行命令会自动安装）：

```bash
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv
uv sync --extra gpu
source .venv/bin/activate
```

- **依赖同步要点**：`uv sync --extra gpu` 会依据 `pyproject.toml` 与 `uv.lock` 自动配置 PyTorch 与 CUDA 运行环境；若本机显卡驱动较新且手动配置过对应 CUDA 版本的 PyTorch（如 CUDA 13 轮子），请保留已有 `.venv` 环境不要重复执行 `uv sync` 覆盖。

为避免不同实验缓存混杂，设置独立的缓存目录 `NANOCHAT_BASE_DIR` 与离线下载保护变量：

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-single-card"
mkdir -p "$NANOCHAT_BASE_DIR"
export HF_HUB_OFFLINE=1
```

- **环境变量解读**：
  - `NANOCHAT_BASE_DIR` 控制数据集分片、分词器与模型检查点的落盘根目录；
  - `HF_HUB_OFFLINE=1` 用于在非 Hopper 架构（或无法原生使用 Flash Attention 3 的环境）跳过首次导入 `nanochat.flash_attention` 时自动拉取大型预编译 kernel 包的阻塞过程，直接回退到内置 PyTorch SDPA 注意力后端（该变量不影响后续 `nanochat.dataset` 下载 Parquet 数据）。

随后快速确认 PyTorch 与 GPU 就绪状态：

```bash
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

- **检查要点**：确认输出 `cuda: True`；若在 Ampere（SM 80）及以上架构显卡运行，`bf16:` 会显示 `True`。

接着下载最小训练与验证数据分片（1 个训练分片 + 1 个固定验证分片，共约 180 MB），并训练一个词表大小为 `4096` 的轻量 BPE 分词器用于单卡快速验证：

```bash
python -m nanochat.dataset -n 1
python -m scripts.tok_train --max-chars=20000000 --vocab-size=4096
```

- **数据与分词器说明**：`-n 1` 表示只拉取第 0 号训练分片 `shard_00000.parquet` 以及固定末位验证分片 `shard_06542.parquet`；`tok_train` 会在几十秒内基于前 `2000` 万字符训练出 `tokenizer.pkl` 写入 `$NANOCHAT_BASE_DIR/tokenizer/`。

### 单卡训练对照实验

**通过保持模型深度（6 层，约 1848 万参数）、序列长度（512）与全局批大小（8192 tokens）不变，仅切换微批次大小、计算精度与断点参数，即可在单张消费级显卡上直观复现显存四块账本与梯度累积全部核心规律。**

先运行**基线配置（`bfloat16`、`device_batch_size=4`、`grad_accum_steps=4`）**，并在第 10 步保存一次完整检查点以供后续续训验证：

```bash
python -m scripts.base_train \
  --depth=6 \
  --head-dim=64 \
  --window-pattern=L \
  --max-seq-len=512 \
  --device-batch-size=4 \
  --total-batch-size=8192 \
  --eval-every=10 \
  --eval-tokens=8192 \
  --core-metric-every=-1 \
  --sample-every=-1 \
  --save-every=10 \
  --num-iterations=20 \
  --model-tag=lab-d6-bf16-dbs4 \
  --run=dummy
```

- **关键参数解读**：
  - `--depth=6 --head-dim=64`：构造 6 层、隐藏维度 `384`、6 个注意力头的轻量 GPT（共 `18,481,406` 参数）；
  - `--window-pattern=L`：全上下文因果注意力，保证回退到 PyTorch SDPA 时维持正常计算效率；
  - `--device-batch-size=4 --max-seq-len=512`：单卡单微步处理 `4 × 512 = 2,048` 个词元；配合 `--total-batch-size=8192`，脚本自动推算出 `grad_accum_steps = 4`；
  - `--save-every=10 --num-iterations=20`：在第 10 步与末尾第 20 步分别保存完整检查点；`--run=dummy` 关闭在线 wandb 上报。

接着执行**微批次膨胀对照实验**：保持总批大小 `8192` 不变，把 `--device-batch-size` 放大 4 倍至 `16`（使梯度累积自动降至 `1` 步），观察激活显存膨胀对峰值显存的影响：

```bash
python -m scripts.base_train \
  --depth=6 \
  --head-dim=64 \
  --window-pattern=L \
  --max-seq-len=512 \
  --device-batch-size=16 \
  --total-batch-size=8192 \
  --eval-every=-1 \
  --core-metric-every=-1 \
  --sample-every=-1 \
  --save-every=-1 \
  --num-iterations=20 \
  --model-tag=lab-d6-bf16-dbs16 \
  --run=dummy
```

- **变量控制说明**：此时 `16 × 512 = 8,192`，单微步即覆盖全部全局批次，模型参数、优化器状态与每步更新的词元总量与基线完全相同，唯一变化的是单次前向留存的激活张量放大为原来的 4 倍。

再执行**数值精度对照实验**：切回 `--device-batch-size=4`，分别通过环境变量强制使用 `float32` 全单精度与 `float16`（触发 `GradScaler`）运行对照：

```bash
NANOCHAT_DTYPE=float32 python -m scripts.base_train \
  --depth=6 \
  --head-dim=64 \
  --window-pattern=L \
  --max-seq-len=512 \
  --device-batch-size=4 \
  --total-batch-size=8192 \
  --eval-every=-1 \
  --core-metric-every=-1 \
  --sample-every=-1 \
  --save-every=-1 \
  --num-iterations=20 \
  --model-tag=lab-d6-fp32-dbs4 \
  --run=dummy
```

- **FP16 补充验证**：若想同时观察 `GradScaler` 日志路径，可将开头环境变量换为 `NANOCHAT_DTYPE=float16` 运行同一命令。

最后验证**检查点文件构成与第 10 步断点恢复**。先查看基线实验落盘的检查点目录文件大小，再通过 `--resume-from-step=10` 恢复执行至第 20 步：

```bash
ls -lh "$NANOCHAT_BASE_DIR/base_checkpoints/lab-d6-bf16-dbs4"
python -m scripts.base_train \
  --depth=6 \
  --head-dim=64 \
  --window-pattern=L \
  --max-seq-len=512 \
  --device-batch-size=4 \
  --total-batch-size=8192 \
  --eval-every=10 \
  --eval-tokens=8192 \
  --core-metric-every=-1 \
  --sample-every=-1 \
  --save-every=-1 \
  --resume-from-step=10 \
  --num-iterations=20 \
  --model-tag=lab-d6-bf16-dbs4 \
  --run=dummy
```

- **恢复核对目标**：观察输出日志是否显示 `Resuming optimization from step 10`、第 10 步验证集 `Validation bpb` 是否与基线完全吻合、学习率乘数 `lrm` 是否直接从 `0.28` 接续，以及数据游标是否从 `epoch: 1 pq: 0 rg: 3` 继续向前推进。

### 实测输出及账本分析

**以下实测采集自单卡 NVIDIA GeForce RTX 5070（12 GiB 显存、Driver 595.99.02、CUDA 13.0、PyTorch 2.9.1+cu130、Python 3.11.16），显存观测口径为 PyTorch CUDA 分配器统计的 `torch.cuda.max_memory_allocated()`（对应脚本输出的 `Peak memory usage`）。**

基线实验（`bfloat16, dbs=4, grad_accum_steps=4`）与断点续训实验的关键原始终端输出如下（`...` 省略启动横幅与编译器重复告警）：

```text
Autodetected device type: cuda
COMPUTE_DTYPE: torch.bfloat16 (auto-detected: CUDA SM 120 (bf16 supported))
...
Vocab size: 4,096
Parameter counts:
wte                     : 1,572,864
value_embeds            : 4,718,592
lm_head                 : 1,572,864
transformer_matrices    : 10,617,048
scalars                 : 38
total                   : 18,481,406
...
Tokens / micro-batch / rank: 4 x 512 = 2,048
Total batch size 8,192 => gradient accumulation steps: 4
Step 00000 | Validation bpb: 3.367695
step 00000/00020 (0.00%) | loss: 8.318115 | lrm: 0.03 | dt: 16781.50ms | tok/sec: 488 | epoch: 1 pq: 0 rg: 1
step 00001/00020 (5.00%) | loss: 8.317985 | lrm: 0.05 | dt: 25.21ms | tok/sec: 324,899 | epoch: 1 pq: 0 rg: 1
...
Step 00010 | Validation bpb: 3.342849
step 00010/00020 (50.00%) | loss: 8.289470 | lrm: 0.28 | dt: 24.06ms | tok/sec: 340,451 | epoch: 1 pq: 0 rg: 1
...
step 00019/00020 (95.00%) | loss: 8.140851 | lrm: 0.50 | dt: 23.35ms | tok/sec: 350,842 | epoch: 1 pq: 0 rg: 1
Step 00020 | Validation bpb: 3.470134
Peak memory usage: 437.95MiB
```

查看第 10 步检查点落盘体积与从第 10 步断点恢复的输出截选：

```text
$ ls -lh .../base_checkpoints/lab-d6-bf16-dbs4
-rw-rw-r-- 1 user user 1.3K ... meta_000010.json
-rw-rw-r-- 1 user user  59M ... model_000010.pt
-rw-rw-r-- 1 user user  77M ... optim_000010_rank0.pt

...
Resuming optimization from step 10
...
Step 00010 | Validation bpb: 3.342849
step 00010/00020 (50.00%) | loss: 8.288938 | lrm: 0.28 | dt: 1454.99ms | tok/sec: 5,630 | epoch: 1 pq: 0 rg: 3
step 00011/00020 (55.00%) | loss: 8.282193 | lrm: 0.30 | dt: 24.18ms | tok/sec: 338,796 | epoch: 1 pq: 0 rg: 3
...
step 00019/00020 (95.00%) | loss: 8.135238 | lrm: 0.50 | dt: 23.07ms | tok/sec: 355,073 | epoch: 1 pq: 0 rg: 3
Step 00020 | Validation bpb: 3.470686
Peak memory usage: 438.45MiB
```

**执行结果分析**：
1. **首步编译与稳态耗时分化**：第 0 步耗时 `16781.50 ms`（断点恢复时首步 `1454.99 ms`），主要来自 `torch.compile` 首次图编译与内核缓存构建；第 1 步进入稳态后单步耗时立刻落到约 `23.0–24.2 ms`（`340k–355k tok/sec`）。
2. **检查点体积构成**：仅有 `18.48M` 参数的 `d6` 模型权重文件 `model_000010.pt` 占 `59 MiB`，而 `optim_000010_rank0.pt` 占 `77 MiB`，印证了优化器状态（即便 `Muon` 对矩阵二阶矩做了压缩）仍大于模型权重本身。
3. **断点恢复一致性**：从第 10 步恢复后，`Step 00010 | Validation bpb` 精确复现 **`3.342849`**（小数点后 6 位完全一致），且 `lrm` 直接从 `0.28` 接续上升至 `0.50`（注：由于 `dataloader_state_dict` 按 Parquet row-group 粒度记录位置 `rg_idx`，恢复时从下一组 `rg: 3` 开始读取，因此第 20 步终态训练损失 `8.135` 与连续训练 `8.141` 存在极细微采样波动）。

为了更直观地验证跨尺度激活膨胀与标准 PyTorch `AdamW` 四块账本理论值，下表汇总了同台测试机上 `d6`（`18.48M`）、`d12`（`110.10M`）与不同精度/微批次配置下的实测对照组：

| 实验配置 | 总参数量 | `device_batch_size` | 梯度累积步数 | 实测稳态单步耗时（不含首步编译） | 实测峰值显存（`max_memory_allocated`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`d6` · `bfloat16`（基线）** | `18.48M` | `4` | `4` | ~`23.3 ms` | `437.95 MiB` |
| **`d6` · `bfloat16`（4× 微批）** | `18.48M` | `16` | `1` | ~`19.7 ms` | `943.75 MiB`（**+115.5%**） |
| **`d6` · `float16` + `GradScaler`** | `18.48M` | `4` | `4` | ~`25.2 ms` | `485.05 MiB`（**+10.8%**） |
| **`d6` · `float32`（全单精度）** | `18.48M` | `4` | `4` | ~`45.5 ms`（**2.0× 慢**） | `655.35 MiB`（**+49.6%**） |
| **`d12` · `bfloat16`（小微批）** | `110.10M` | `4` | `4` | ~`135.9 ms` | `2193.39 MiB` |
| **`d12` · `bfloat16`（4× 微批）** | `110.10M` | `16` | `1` | ~`129.2 ms` | `3804.80 MiB`（**+1611.41 MiB**） |

对照表中数据与前文原理形成三点定量闭环：
1. **激活显存只听微批次大小**：保持总批次 `8192` 不变，仅把 `device_batch_size` 从 `4` 放大到 `16`，`d6` 峰值显存从 `437.95 MiB` 翻倍跃升至 `943.75 MiB`，`d12` 更是直接暴增 `1.57 GiB` 达到 `3804.80 MiB`；而稳态单步耗时仅缩短约 `5%–15%`。
2. **`bfloat16` 相对于 `float32` 与 `float16` 的工程优势**：`float32` 全精度不仅把激活与词嵌入体积推高至 `655.35 MiB`，还因脱离 Tensor Core 半精度路径导致稳态耗时翻倍（`45.5 ms` vs `23.3 ms`）；而 `float16` 因需要保住 `FP32` 词嵌入表配合 `GradScaler` 反缩放，显存（`485.05 MiB`）与耗时（`25.2 ms`）均略高于直接原生支持 `bfloat16` 的路径。
3. **跨规模的静态底账放大**：从 `d6`（`18.48M`）跨到 `d12`（`110.10M`），参数量增长 `5.96` 倍；即便保持同一小微批 `device_batch_size=4`，权重、梯度与优化器状态底座仍将峰值显存从 `437.95 MiB` 推高至 `2193.39 MiB`（约 `5.01` 倍）。

::: details 点击展开：标准 PyTorch AdamW 四块显存逐阶段实测对账（91.35M 模型）
为了直接验证前文图 4 右栏的「四块显存时间线」与 `16N` 理论公式，在同台机器上用标准 `nn.TransformerEncoder`（总参数 `91,345,920`，配置 `vocab=4096, d=768, L=12, B=4, T=512`）配合 `torch.autocast('cuda', dtype=torch.bfloat16)` 与 `torch.optim.AdamW` 逐阶段打印 `torch.cuda.memory_allocated()`：

```python
# 核心探针逻辑：在 init / step1_fwd / step1_bwd / step1_opt / zero_grad / step2_fwd 各点采样
# 理论计算：4N = 348.46 MiB，8N = 696.91 MiB，16N = 1393.83 MiB
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = model(x, y)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

实测关键采样输出如下：

```text
n_params: 91,345,920
Theory 4N (FP32 weights):  348.46 MiB
Theory 8N (+FP32 grads):   696.91 MiB
Theory 16N (+AdamW m,v):   1393.83 MiB
Measured init alloc:       348.46 MiB
Measured step1 fwd alloc:  1351.63 MiB (peak=1373.78 MiB)
Measured step1 bwd alloc:  724.20 MiB (peak=1383.63 MiB)
Measured step1 opt alloc:  1429.61 MiB (peak=1778.07 MiB)
Measured zero_grad alloc:  1071.15 MiB
Measured step2 fwd alloc:  2069.17 MiB
Measured step2 bwd alloc:  1427.24 MiB
Measured step2 peak alloc: 2101.17 MiB
```

**输出逐项核对**：
1. `Measured init alloc = 348.46 MiB` 与理论 `4N = 348.46 MiB` 精确到小数点后两位完全一致。
2. `step1 fwd` 骤增至 `1351.63 MiB`，多出的 `1003.17 MiB` 全部为 `[4, 512]` 微批次的中间激活；`step1 bwd` 完成后激活立即释放，回落到 `724.20 MiB`（对应 `8N = 696.91 MiB` 权重+梯度以及约 `27 MiB` 辅助缓冲）。
3. `step1 opt` 首次执行 `optimizer.step()` 懒分配 AdamW 一/二阶动量，常驻水位跃升至 `1429.61 MiB`（贴合 `16N = 1393.83 MiB`）；调用 `zero_grad(set_to_none=True)` 释放 `348.46 MiB` 梯度后回落到 `1071.15 MiB`。
4. 进入 `step2 fwd` 时，在 `1071.15 MiB`（权重+动量）底座上叠加 `998.02 MiB` 前向激活，总峰值冲高到 **`2101.17 MiB`**，远高于第 1 步峰值 `1778.07 MiB`——精确复现了图 4 右栏所示的「第 2 步才出现真峰值」现象。
:::

## 小结

单卡训练的底层逻辑与工程折中可以收束为四条系统因果关系：

1. **计算闭环决定生命周期**：单步训练执行「前向暂存激活 $\to$ 交叉熵算损失 $\to$ 反向消费激活写梯度 $\to$ 优化器读写状态改权重 $\to$ 释放梯度」闭环；推理只需装权重与 KV Cache，训练则必须同时容纳四类张量。
2. **指数位宽决定混合精度路径**：`FP16` 只有 5 位指数，梯度极易下溢归零，必须搭配 `GradScaler` 做损失放大；`BF16` 保留与 `FP32` 相同的 8 位指数，无需损失缩放即可安全完成前反向计算并由 `FP32` 主权重承接微小更新。
3. **静动态账本各自受不同变量支配**：混合精度 AdamW 静态状态高达 $16N$–$18N$ 字节（`75%` 来自 `FP32` 主权重与一/二阶动量），只随参数量 $N$ 固定；动态激活值则随微批次 `device_batch_size` 线性增长，且在第 2 步叠加上优化器状态后才出现真实显存峰值。
4. **梯度累积与完整检查点保证受限单卡的可持续训练**：通过 `loss / K` 与 $K$ 次微步叠加把单卡激活峰值与目标全局批大小解耦，再配合同时持久化权重、优化器状态、步数及数据加载器游标的检查点实现无损续训。

当单卡在调整完微批次并打开梯度累积后依然面临训练吞吐过低（不知瓶颈卡在算力、访存还是数据读取）或长序列激活依然超出单卡显存容量时，下一步便可以顺着 [训练测量与瓶颈定位](/guide/training/training-profiling) 与 [显存与激活值优化](/guide/training/memory-optimization) 继续深入。

## 延伸阅读

- [PyTorch Learn the Basics — Datasets, Optimization & Save/Load](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)：PyTorch 官方基础教程，涵盖 DataLoader 迭代、反向求导与模型检查点保存核心 API。
- [PyTorch Automatic Mixed Precision Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)：PyTorch 官方 `torch.autocast` 与 `GradScaler` 混合精度训练规范及梯度累积配合示例。
- [NVIDIA — Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)：NVIDIA 官方混合精度原理手册，详述 FP16 动态范围、Loss Scaling 与 FP32 主权重数值依据。
- [Hugging Face — The Ultra-Scale Playbook (First Steps: Training on One GPU)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：梳理单卡训练显存时间线、16N 静态账本与梯度累积机理的开源实战教材。
- [karpathy/nanochat](https://github.com/karpathy/nanochat)：极简全流程 LLM 单机训练实验仓库，阅读 `scripts/base_train.py`、`nanochat/dataloader.py` 与 `nanochat/checkpoint_manager.py` 可对照本篇全部工程细节。
- [Stanford CS336 — Assignment 1: Language Modeling from Scratch](https://github.com/stanford-cs336/assignment1-basics)：从零实现分词器、Transformer 训练循环、混合精度与检查点保存的经典课程作业。
