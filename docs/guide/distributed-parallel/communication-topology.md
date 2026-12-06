---
title: 通信原语与硬件拓扑
description: 多卡协同的物理与通信底座，从进程组抽象、集合通信原语、NCCL 拓扑算法到节点内外硬件互联与带宽核算。
---

# 通信原语与硬件拓扑

把单个大模型切分到多张 GPU 上之后，计算只是成败的一半。无论是数据并行在反向传播时同步梯度、张量并行在每一层内拼合激活值，还是专家并行在不同设备间分发词元（Token），被切开的张量最终都必须跨过物理铜线或光纤完成汇合。一旦跨卡数据搬运的耗时超过计算本身，再昂贵的算力集群也会陷入等待数据的空转状态。

理解分布式系统的底层逻辑，需要同时建立两套坐标系：一套是面向框架代码的**逻辑通信视图**，回答「哪些进程在同一个组、用什么通信原语交换什么形状的张量、单卡到底收发了多少字节」；另一套是面向硬件集群的**物理拓扑视图**，回答「张量分块沿着环还是树走、底层经过了 PCIe、NVLink 还是跨机网卡、跑满了多少物理总线带宽」。

为了把这两套视图贯穿到底，全文使用同一个最小可追踪示例：**$N = 4$ 张 GPU（`Rank 0, 1, 2, 3`）协同处理一个完整体积 $S = 16\text{ MB}$ 的 FP16 张量**（对应 $8 \times 10^6$ 个半精度浮点数，按卡数等分为 $N = 4$ 个大小均为 $S / N = 4\text{ MB}$ 的连续分块），从进程身份绑定一路追踪到每一个通信原语的分块变化与物理链路上的耗时账本。

## 分布式通信域与进程组织

多张 GPU 在物理上各自拥有独立的显存与流多处理器（Streaming Multiprocessor, SM），默认状态下彼此无法直接感知对方的存在。分布式框架在启动多卡任务时，首先需要在操作系统进程与物理设备之间建立一一对应的身份坐标，并划定每次协同通信的作用范围。

### 通信域基本概念与身份标识

**单进程单卡（One Process Per GPU）是现代深度学习框架组织多卡任务的标准运行模式，每个进程通过全局序号与本地序号双重坐标唯一定位自身归属。**

在 [PyTorch `torch.distributed`](https://docs.pytorch.org/docs/stable/distributed.html) 或结合 [NVIDIA 集合通信库（NVIDIA Collective Communications Library, NCCL）](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) 的运行时中，避免多线程争抢 GIL（全局解释器锁）和 CUDA 上下文锁的标准做法是为每张 GPU 启动一个独立的 Python 进程。描述这一组协同进程的核心术语有四个：

- **通信组（Process Group，又称通信域 Communicator）**：参与同一场协同通信的进程集合。所有集合通信调用都必须在指定的通信组内由全体成员共同发起。
- **全局进程总数（World Size）**：全局默认通信组中包含的独立进程总数，在单进程单卡模式下等于参与任务的 GPU 总张数。
- **全局进程号（Global Rank，简称 Rank）**：进程在指定通信组内的唯一整数编号，取值范围为 $0$ 到 $\text{World Size} - 1$，用于决定该进程负责哪一份数据分片或模型切块。
- **本地进程号（Local Rank）**：进程在当前物理服务器节点（Node）内部的相对序号，取值范围为 $0$ 到 $G - 1$（$G$ 为单节点搭载的 GPU 数量），直接用于调用 `torch.cuda.set_device(local_rank)` 绑定本机物理显卡。

假设集群由 $2$ 台物理节点组成，每台节点搭载 $G = 4$ 张 GPU，则全局进程总数 $\text{World Size} = 8$。第 `node_rank` 号节点（取值为 $0$ 或 $1$）上的第 `local_rank` 号进程，其全局 `rank` 由线性映射唯一定位：

$$\text{rank} = \text{node\_rank} \times G + \text{local\_rank} \tag{1}$$

反之，任意进程拿到自身的全局 `rank` 后，通过整除运算 $\lfloor \text{rank} / G \rfloor$ 即可得知所在机器编号，通过取模运算 $\text{rank} \bmod G$ 即可定位本机物理 GPU 索引。混淆 `rank` 与 `local_rank` 是多机任务最常见的启动错误：若在第二台机器（`node_rank = 1`）上误用全局 `rank = 4` 调用 `torch.cuda.set_device(4)`，由于本机只有 `cuda:0` 至 `cuda:3` 四张物理卡，程序会立即抛出 `invalid device ordinal` 越界异常。

### 正交进程组划分与同步边界

**当训练或推理同时启用多维混合并行时，全局通信域会被切分为多个相互正交的子进程组（Sub-ProcessGroup），且组内所有成员必须严格按相同顺序发起调用。**

在只使用单一并行策略（例如纯数据并行）时，所有进程只需在全局默认组（Default Process Group）内同步梯度即可。但当模型规模扩大、需要同时组合张量并行（Tensor Parallelism, TP）与数据并行（Data Parallelism, DP）时，不同并行维度所需的通信对象完全不同。

![分布式进程标识与正交通信子组映射](/images/distributed-parallel/communication-topology/process-group-hierarchy.svg)
*图 1：2 节点 × 4 GPU（World Size = 8）下的全局身份坐标（Rank / Local Rank）与二维正交进程子组（TP Group × DP Group）映射关系。*

对照图 1 的区域 A 与区域 B，将 $8$ 张 GPU 按行（节点内 $4$ 卡）和列（跨节点 $2$ 卡）排成 $2 \times 4$ 的二维网格（在 PyTorch 2.x 中由 [`DeviceMesh`](https://docs.pytorch.org/docs/stable/distributed.tensor.html) 抽象管理）：

1. **横向张量并行组（TP Group）**：沿图 1 黄色水平框划分，产生 `TP Group 0`（包含 `Ranks [0, 1, 2, 3]`）与 `TP Group 1`（包含 `Ranks [4, 5, 6, 7]`）。同一 TP 组内的 $4$ 张卡共同拼成一层完整的 Transformer 权重，在前向与反向传播的每一层内高频交换激活值，因此<mark>必须严格限制在单机内部的高速互联域中</mark>。
2. **纵向数据并行组（DP Group）**：沿图 1 蓝色垂直虚线框划分，将两台机器上持有相同权重分片位置的进程配对，产生 $4$ 个独立的二维子组：`[0, 4]`、`[1, 5]`、`[2, 6]` 与 `[3, 7]`。例如 `Rank 1` 与 `Rank 5` 均持有各自副本的第 $1$ 号模型列分片，反向传播结束时只需在 `DP Group 1` 内部执行梯度求平均，无需与其他列发生梯度通信。

在生命周期管理上，进程组从初始化到执行通信受三条硬性同步边界约束：
- **TCP Store 握手与 NCCL 延迟分配**：调用 `dist.init_process_group` 时，所有进程先连接主节点（`MASTER_ADDR:MASTER_PORT`）上的 TCP Store 交换网络地址与唯一标识 `ncclUniqueId`。子进程组通过 `new_group` 或 `DeviceMesh` 创建时仅完成主机侧登记，底层 NCCL 通信通道与显存缓冲区是在该组**首次执行集合通信算子**时才真正分配的。
- **全员参与和顺序一致性**：同一个 `ProcessGroup` 内的全体进程必须以完全相同的次序发起集合通信。若 `TP Group 0` 中的 `Rank 0, 1, 2` 调用了 `all_reduce`，而 `Rank 3` 因分支判断跳过了该调用，前三个进程的 CUDA 流会无限期阻塞等待 `Rank 3` 的握手信号，直至触发 `Watchdog` 超时崩溃。
- **CPU 异步入队与显式流同步**：NCCL 通信调用在 CPU 侧是异步返回的——函数返回仅代表通信内核（Kernel）已被推入当前 CUDA 流（Stream），并不代表数据传输完毕。在测量通信耗时或跨流读取接收缓冲区前，必须调用 `torch.cuda.synchronize()` 或插入 CUDA 事件等待流上内核真正执行结束。

::: details 点击展开：PyTorch 分布式环境初始化与 DeviceMesh 正交子组构建代码
```python
import os
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

def setup_orthogonal_groups():
    # 1. 从 torchrun 注入的环境变量中读取全局与本地坐标
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # 2. 必须先使用 local_rank 绑定当前进程专属的本机物理 GPU，防止多进程挤在 cuda:0
    torch.cuda.set_device(local_rank)

    # 3. 初始化全局默认进程组，GPU 间通信固定选用 nccl 后端
    dist.init_process_group(backend="nccl", init_method="env://")

    # 4. 在 World Size = 8 上构建 2(DP) x 4(TP) 的二维正交设备网格
    mesh_2d = init_device_mesh("cuda", (2, 4), mesh_dim_names=("dp", "tp"))

    # 5. 提取当前进程所属的横向 TP 子组与纵向 DP 子组句柄
    tp_group = mesh_2d.get_group("tp")
    dp_group = mesh_2d.get_group("dp")

    if rank in (0, 5):
        print(
            f"[Rank {rank}] local_rank={local_rank}, "
            f"TP_coord={mesh_2d.get_local_rank('tp')}, "
            f"DP_coord={mesh_2d.get_local_rank('dp')}"
        )

    dist.destroy_process_group()

if __name__ == "__main__":
    setup_orthogonal_groups()
```

使用 `torchrun --nnodes=2 --nproc_per_node=4` 在两台 4 卡节点上启动该脚本后，`Rank 0` 与 `Rank 5` 的关键输出如下：

```text
[Rank 0] local_rank=0, TP_coord=0, DP_coord=0
[Rank 5] local_rank=1, TP_coord=1, DP_coord=1
```

从输出结果可以直接印证图 1 的二维坐标映射：
- `Rank 0` 位于 0 号节点首卡（`local_rank=0`），在 `TP Group 0` 中排第 0 位（`TP_coord=0`），在 `DP Group 0` 中也排第 0 位（`DP_coord=0`）。
- `Rank 5` 位于 1 号节点第二张卡（`local_rank=1`），在 `TP Group 1` 中排第 1 位（`TP_coord=1`），同时在跨越两台机器的 `DP Group 1`（成员 `[1, 5]`）中排第 1 位（`DP_coord=1`）。
:::

## 点对点与集合通信原语

划定好进程组之后，组内成员需要按照严格的数据形状契约交换张量。如果由业务代码直接用裸套接字或显存指针去拼凑多卡同步逻辑，不仅极易出错，还会丧失针对底层硬件拓扑做链路调度的能力。因此通信库将所有跨卡数据交换抽象为一套标准化的**通信原语（Communication Primitives）**。

### 通信原语分类与数据契约

**分布式通信原语按参与方数量分为点对点通信与集合通信两大类，两者的核心区别在于是由一对进程单独收发，还是由通信组全体成员按对称契约协同变换张量。**

- **点对点通信（Point-to-Point Communication, P2P）**：仅涉及一个发送进程（Sender）与一个接收进程（Receiver）的成对数据传输，对应原语为 `Send`（阻塞发送）与 `Recv`（阻塞接收），以及异步非阻塞版本 `ISend` 与 `IRecv`。点对点通信主要服务于流水线并行（Pipeline Parallelism, PP）：当微批次（Micro-batch）在层间切分的模型中推进时，上一个流水线阶段（Stage）的末层进程调用 `ISend` 将输出激活张量（体积记为 $S$）直接投递给下一个阶段的首层进程，此时发送卡发出流量与接收卡接收流量均为 $V_{\text{P2P}} = S$。
- **集合通信（Collective Communication）**：规定通信组（含 $N$ 个进程）内的**全体成员**必须同时参与，按照预定义的拓扑路由完成数据分发、收集、归约（Reduction，即跨卡逐元素求和、求最大值、求最小值或求积）或跨卡分块重排。

为了将每一个集合通信原语的具体动作和通信量彻底算清，统一设定贯穿本节的基准算例：
- **进程规模**：通信组内共有 $N = 4$ 张 GPU，编号为 `Rank 0`、`Rank 1`、`Rank 2`、`Rank 3`；
- **张量与分块尺寸**：完整张量体积为 $S = 16\text{ MB}$，沿第 0 维等分为 $N = 4$ 个连续分块（Chunk $0 \dots 3$），**每个分块体积固定为 $S / N = 4\text{ MB}$**；
- **符号约定**：记第 $r$ 号卡（$r \in \{0, 1, 2, 3\}$）在通信前的输入缓冲区为 $x_r$（其第 $k$ 个 $4\text{ MB}$ 分块记为 $x_r[k]$），通信完成后的输出缓冲区为 $y_r$（其第 $k$ 个 $4\text{ MB}$ 分块记为 $y_r[k]$）；
- **通信量核算指标**：对每个原语分别核算三个物理量——**单卡发出流量 $V_{\text{send}}$**（单张 GPU 向物理链路发出的字节数）、**单卡接收流量 $V_{\text{recv}}$**（单张 GPU 从物理链路接收的字节数），以及**全网总物理流量 $V_{\text{total}}$**（全组 $N$ 张卡在所有物理有向边上累计搬运的总字节数）。

### 核心集合通信原语机制

**全部集合通信原语均可按「一对多、多对一、多对多」的数据流向，拆解为 Broadcast、Reduce、AllGather、ReduceScatter、AllReduce 与 AllToAll 六种标准操作。**

下面依据 [NVIDIA NCCL 官方集合通信规范](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)，用「一张图 + 一个具体数值算例 + 一套一步一换行的通信量推导」逐一剖析这六种核心原语。

#### Broadcast（广播）

**Broadcast 是「一对多」的全量复制操作：它将指定根节点（`root`）上的完整张量 $S$ 原样拷贝到通信组内所有进程的接收缓冲区，单卡瓶颈通信量恒为 $S$。**

![Broadcast 原语全步进拆解与通信量核算](/images/distributed-parallel/communication-topology/primitive-broadcast.svg)
*图 2：`Broadcast`（`root = Rank 0`, $N=4, S=16\text{ MB}$）从初始状态（① Step 0）经 $N-1 = 3$ 步顺时针链式接力（② Step 1 $\to$ ③ Step 2 $\to$ ④ Step 3）将 $16\text{ MB}$ 全量张量复制至全组的逐跳过程与通信量核算。*

1. **具体操作与三步链式接力算例追踪（对照图 2 面板 ① $\to$ ④）**：
   - **① 初始状态（Step 0）**：指定 `root = Rank 0`。只有 `R0` 的输入缓冲区持有完整的 $S = 16\text{ MB}$ 有效张量（其 $4$ 个 $4\text{ MB}$ 分块的值依次为 $x_0 = [10, 20, 30, 40]$）。其余三张非根卡（`R1, R2, R3`）的接收缓冲区仅预留了 $16\text{ MB}$ 显存空间，尚未填充有效数据（图中标为虚线空槽 `·`）。
   - **② 第 1 步（Step 1，`R0` $\to$ `R1` 传输 $16\text{ MB}$）**：根节点 `R0` 将本地 $16\text{ MB}$ 张量 $[10, 20, 30, 40]$ 发送给顺时针下一跳 `R1`（图 2 面板 ② 中 `R1` 整列带 `+` 号的加粗框），此时 `R0` 与 `R1` 两张卡持有全量数据。
   - **③ 第 2 步（Step 2，`R1` $\to$ `R2` 接力转发 $16\text{ MB}$）**：不再由根节点 `R0` 重复发送，而是由 `R1` 把收到的 $[10, 20, 30, 40]$ 直接顺时针接力转发给 `R2`（图 2 面板 ③ 中 `R2` 整列加粗框），此时 `R0`、`R1`、`R2` 三张卡持有全量数据。
   - **④ 第 3 步完成（Step 3，`R2` $\to$ `R3` 完成末跳 $16\text{ MB}$）**：由 `R2` 继续向末跳 `R3` 接力转发 $[10, 20, 30, 40]$（图 2 面板 ④ 中 `R3` 整列加粗框）。至此经历 $N - 1 = 3$ 步链式接力后，全部 $4$ 张卡的缓冲区均持有完全相同的 $16\text{ MB}$ 张量 $[10, 20, 30, 40]$：

$$y_r[k] = x_{\text{root}}[k], \quad \forall r \in \{0, \dots, N-1\},\ \forall k \in \{0, \dots, N-1\} \tag{2}$$

   在分布式系统中，`Broadcast` 常用于在训练启动时由主卡向所有工作卡同步初始化模型权重，或在张量并行（TP）推理解码后将主卡采样出的下一个 Token ID 广播给同组其余显卡。

2. **通信量推导与核算（对照图 2 底部核算栏）**：
   - 初学者容易误以为 `Broadcast` 是由 `Rank 0` 分别向 `Rank 1, 2, 3` 单独发送 $3$ 份 $16\text{ MB}$ 数据（那会导致 `Rank 0` 发出 $(N-1)S = 48\text{ MB}$，使根节点成为严重瓶颈）。实际上，对照图 2 面板 ① $\to$ ④ 的接力方向，NCCL 会将 $16\text{ MB}$ 张量切分为微块，沿逻辑链 `R0` $\to$ `R1` $\to$ `R2` $\to$ `R3`（或双二叉树）做**链式微块接力**：`R0` 只向 `R1` 发送 $1$ 份 $16\text{ MB}$，`R1` 边写入自身显存边把微块转发给 `R2`，`R2` 再转发给 `R3`。
   - 由此可精确推导出 `Broadcast` 的三项通信量指标并代入 $N = 4, S = 16\text{ MB}$：

$$
\begin{aligned}
V_{\text{send}}(\text{root}) &= S &&\text{（根节点仅向下一跳发 1 份全量）} \\
&= 16\text{ MB} &&\text{（代入 S = 16 MB）} \\
V_{\text{recv}}(\text{non-root}) &= S &&\text{（每张非根卡接收 1 份全量）} \\
&= 16\text{ MB} &&\text{（代入 S = 16 MB）} \\
V_{\text{total}} &= (N - 1) \cdot S &&\text{（全网共经 N-1 条有向接力边）} \\
&= (4 - 1) \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 48\text{ MB} &&\text{（全网链路总搬运流量）}
\end{aligned}
$$

   - 因为在链式微块并发接力下，所有参与链路同时工作，单张 GPU 在发送方向或接收方向上承担的最大物理流量（即**单卡瓶颈通信量**）严格等于 $1.0 \times S = 16\text{ MB}$，与卡数 $N$ 无关。

#### Reduce（归约）

**Reduce 是与 Broadcast 方向相反的「多对一」聚合操作：它将全组 $N$ 张卡的输入张量按相同位置逐元素执行算术归约（如求和），且仅将最终的 $S$ 字节结果写入根节点 `root`。**

![Reduce 原语全步进拆解与通信量核算](/images/distributed-parallel/communication-topology/primitive-reduce.svg)
*图 3：`Reduce`（`op = SUM`, `root = Rank 0`, $N=4, S=16\text{ MB}$）从初始状态（① Step 0）经 $N-1 = 3$ 步逆向链式在途累加（② Step 1: `R3→R2` $\to$ ③ Step 2: `R2→R1` $\to$ ④ Step 3: `R1→R0`）汇总至根节点的逐跳过程与通信量核算。*

1. **具体操作与三步在途累加算例追踪（对照图 3 面板 ① $\to$ ④）**：
   - **① 初始状态（Step 0）**：$4$ 张卡各自持有一份独立的 $S = 16\text{ MB}$ 输入张量（每块 $4\text{ MB}$）——`R0` 为 $[1, 2, 3, 4]$，`R1` 为 $[10, 20, 30, 40]$，`R2` 为 $[100, 200, 300, 400]$，`R3` 为 $[1000, 2000, 3000, 4000]$。全组 $4$ 张卡输入数据总和为 $4 \times 16\text{ MB} = 64\text{ MB}$。
   - **② 第 1 步（Step 1，`R3` $\to$ `R2` 发送 $16\text{ MB}$ 并就地累加）**：链尾 `R3` 将 $[1000, 2000, 3000, 4000]$（$16\text{ MB}$）发给 `R2`，`R2` 的 GPU 线程在片上寄存器中将其与本地 $[100, 200, 300, 400]$ 逐块相加，得到两卡部分和 $[1100, 2200, 3300, 4400]$（图 3 面板 ② 中 `R2` 整列加粗框）。
   - **③ 第 2 步（Step 2，`R2` $\to$ `R1` 发送 $16\text{ MB}$ 两卡部分和并累加）**：`R2` 将刚算出的两卡部分和 $[1100, 2200, 3300, 4400]$（体积仍为 $16\text{ MB}$）发给 `R1`，`R1` 加上自身 $[10, 20, 30, 40]$ 得到三卡部分和 $[1110, 2220, 3330, 4440]$（图 3 面板 ③ 中 `R1` 整列加粗框）。
   - **④ 第 3 步完成（Step 3，`R1` $\to$ `R0` 汇入根节点得四卡总和）**：`R1` 将三卡部分和 $[1110, 2220, 3330, 4440]$（$16\text{ MB}$）发给根节点 `R0`，`R0` 加上自身 $[1, 2, 3, 4]$ 完成最后一次累加，在 `R0` 的输出缓冲区写入最终四卡完整归约结果 $[1111, 2222, 3333, 4444]$（图 3 面板 ④ 中 `R0` 整列绿色加粗框）：

$$y_{\text{root}}[k] = \sum_{r=0}^{N-1} x_r[k], \quad \forall k \in \{0, \dots, N-1\} \tag{3}$$

   其余非根卡（`R1, R2, R3`）不保存最终归约结果。`Reduce` 常用于将多卡局部计算的损失标量（Loss）或评估统计量汇总到 `Rank 0` 统一打印日志。

2. **通信量推导与核算（对照图 3 底部核算栏）**：
   - 对照图 3 面板 ① $\to$ ④，如果让 `R1, R2, R3` 把各自的 $16\text{ MB}$ 直接发给 `R0`，`R0` 就必须接收 $3 \times 16 = 48\text{ MB}$ 并独自做三次加法。NCCL 采用**链式在途累加**（In-Flight Reduction）后，每一跳传输的数据体积始终保持为 $1$ 份 $S = 16\text{ MB}$，通信量核算与 `Broadcast` 严格对称：

$$
\begin{aligned}
V_{\text{send}}(\text{non-root}) &= S &&\text{（每张非根卡向下一跳发 1 份 S）} \\
&= 16\text{ MB} &&\text{（代入 S = 16 MB）} \\
V_{\text{recv}}(\text{root}) &= S &&\text{（根节点仅接收最后 1 份部分和）} \\
&= 16\text{ MB} &&\text{（代入 S = 16 MB）} \\
V_{\text{total}} &= (N - 1) \cdot S &&\text{（全网共经 N-1 条有向归约边）} \\
&= (4 - 1) \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 48\text{ MB} &&\text{（全网链路总搬运流量）}
\end{aligned}
$$

   - 单张 GPU 承担的瓶颈通信量同样恒为 $V_{\text{max}} = S = 16\text{ MB}$。如果先对全组做一次 `Reduce(root=0)` 再紧接着做一次 `Broadcast(root=0)`，所有卡虽然也能拿到归约总和，但根节点需要串行承接两轮通信，且无法把归约后的状态切分驻留到各卡——为了用更均衡的并发分块流实现全员收集与归约分散，必须引入接下来的一对分片原语：`AllGather` 与 `ReduceScatter`。

#### AllGather（全收集）

**AllGather 是将分布式碎块拼回完整张量的「多对多」拼接操作：每张卡仅输入 $S/N$ 的本地分片，执行后每张卡均获得按 Rank 顺序拼接而成的完整 $S$ 字节张量，单卡收发通信量均为 $\frac{N-1}{N}S$。**

![AllGather 原语全步进拆解与通信量核算](/images/distributed-parallel/communication-topology/primitive-allgather.svg)
*图 4：`AllGather`（$N=4$，单卡输入分片 $S/N = 4\text{ MB} \to$ 单卡输出全量 $S = 16\text{ MB}$）从初始状态（① Step 0）经 $N-1 = 3$ 步顺时针接力（② Step 1 $\to$ ③ Step 2 $\to$ ④ Step 3）拼齐全部 4 块的完整过程与通信量核算。*

1. **具体操作与三步接力算例追踪（对照图 4 面板 ① $\to$ ④）**：
   - **① 初始状态（Step 0）**：完整张量 $S = 16\text{ MB}$ 已被切分为 $4$ 份，每张卡的输入缓冲区**只持有一块大小为 $S / N = 4\text{ MB}$ 的本地分片**——`R0` 仅持第 $0$ 块 `[10]`，`R1` 仅持第 $1$ 块 `[20]`，`R2` 仅持第 $2$ 块 `[30]`，`R3` 仅持第 $3$ 块 `[40]`。
   - **② 第 1 步（Step 1，各发本地块，+4 MB/卡）**：每张卡将自己的本地分块顺时针发给右邻 $(r+1)\bmod 4$（`R0` 发 `10` $\to$ `R1`，`R1` 发 `20` $\to$ `R2`，`R2` 发 `30` $\to$ `R3`，`R3` 发 `40` $\to$ `R0`）。各卡把收到的分块填入对应行槽位（图 4 面板 ② 中带 `+` 号的加粗框），此时每张卡拥有 $2$ 块分片（$8\text{ MB}$）。
   - **③ 第 2 步（Step 2，转发上步新收块，+4 MB/卡）**：每张卡把在 Step 1 中刚收到的那一块继续顺时针转发给右邻（`R0` 转发 `40` $\to$ `R1`，`R1` 转发 `10` $\to$ `R2`，`R2` 转发 `20` $\to$ `R3`，`R3` 转发 `30` $\to$ `R0`），此时每张卡拥有 $3$ 块分片（$12\text{ MB}$）。
   - **④ 第 3 步完成（Step 3，最后一块就位，+4 MB/卡）**：每张卡把在 Step 2 中刚收到的分块再顺时针转发一跳（`R0` 转发 `30` $\to$ `R1`，`R1` 转发 `40` $\to$ `R2`，`R2` 转发 `10` $\to$ `R3`，`R3` 转发 `20` $\to$ `R0`）。至此经历 $N - 1 = 3$ 步后，全部 $4$ 张卡的输出缓冲区均拼齐了完整的 $16\text{ MB}$ 张量 $[10, 20, 30, 40]$：

$$y_r[k] = x_k, \quad \forall r \in \{0, \dots, N-1\},\ \forall k \in \{0, \dots, N-1\} \tag{4}$$

   在 AI Infra 中，<mark>ZeRO-3 与 PyTorch FSDP 在前向与反向计算每一层前按需收集被分片的模型权重、以及张量并行（TP）列并行层拼合完整输出时，调用的核心原语正是 `AllGather`</mark>。

2. **通信量推导与核算（对照图 4 底部核算栏）**：
   - 为什么 `AllGather` 输出了 $S = 16\text{ MB}$ 的完整张量，单卡通信量却不是 $16\text{ MB}$？对照图 4 底部左栏：因为每张卡在通信开始前，**自己手里本来就已经持有了属于自己的那 $1$ 块本地分片（体积为 $S / N = 4\text{ MB}$）**，这一块只需在本地显存内保留，根本不需要跨过外部通信总线！
   - 每张卡真正欠缺的，只是另外 $N - 1 = 3$ 张卡手里的那 $3$ 块分片。在 $N$ 卡单向环（Ring）上，每一步每张卡向下一跳发送 $1$ 块（$S/N = 4\text{ MB}$）、同时从上一跳接收 $1$ 块（$S/N = 4\text{ MB}$），只需走完 $N - 1 = 3$ 步，每张卡就能收齐其余 $3$ 张卡的分片：

$$
\begin{aligned}
V_{\text{send}} &= (N - 1) \cdot \frac{S}{N} &&\text{（共走 N-1 步，每步发出 1 块 S/N）} \\
&= \frac{4 - 1}{4} \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 0.75 \times 16\text{ MB} &&\text{（折算系数 (N-1)/N = 0.75）} \\
&= 12\text{ MB} &&\text{（单卡实际发出 12 MB）} \\
V_{\text{recv}} &= \frac{N - 1}{N} \cdot S &&\text{（收齐其余 N-1 张卡的分片）} \\
&= 12\text{ MB} &&\text{（单卡实际接收 12 MB）} \\
V_{\text{total}} &= N \cdot V_{\text{send}} &&\text{（全组 N 张卡并发发送流量之和）} \\
&= (N - 1) \cdot S &&\text{（约去分母 N）} \\
&= 3 \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 48\text{ MB} &&\text{（全网链路总搬运流量）}
\end{aligned}
$$

#### ReduceScatter（归约分散）

**ReduceScatter 是 AllGather 的逆向对偶操作：每张卡输入完整的 $S$ 字节张量，通信库对跨卡同位置分块执行求和归约后，将第 $k$ 块归约结果只分散给第 $k$ 号卡保存，使单卡输出显存直接压缩至 $S/N$，单卡收发通信量同样为 $\frac{N-1}{N}S$。**

![ReduceScatter 原语全步进拆解与通信量核算](/images/distributed-parallel/communication-topology/primitive-reducescatter.svg)
*图 5：`ReduceScatter`（`op = SUM`, $N=4$，单卡输入全量 $S = 16\text{ MB} \to$ 单卡输出归约分片 $S/N = 4\text{ MB}$）从初始状态（① Step 0）经 $N-1 = 3$ 步顺时针滚动累加（② Step 1 $\to$ ③ Step 2 $\to$ ④ Step 3）使每张卡各得 1 块完整归约和的逐跳过程与通信量核算。*

1. **具体操作与三步滚动累加算例追踪（对照图 5 面板 ① $\to$ ④）**：
   - **① 初始状态（Step 0）**：与 `Reduce` 相同，$4$ 张卡各自输入一份完整的 $S = 16\text{ MB}$ 张量（切为 $4$ 个 $4\text{ MB}$ 分块）——`R0` 为 $[1, 2, 3, 4]$，`R1` 为 $[10, 20, 30, 40]$，`R2` 为 $[100, 200, 300, 400]$，`R3` 为 $[1000, 2000, 3000, 4000]$。
   - **② 第 1 步（Step 1，各发 1 块，+4 MB/卡，得 2 项部分和）**：4 张卡同时沿环顺时针向右邻发送 1 个 $4\text{ MB}$ 分块并就地相加——`R1` 发块 0（`10`）$\to$ `R2` 得 $10+100=110$，`R2` 发块 1（`200`）$\to$ `R3` 得 $200+2000=2200$，`R3` 发块 2（`3000`）$\to$ `R0` 得 $3000+3=3003$，`R0` 发块 3（`4`）$\to$ `R1` 得 $4+40=44$（图 5 面板 ② 中 4 个加粗彩色框）。
   - **③ 第 2 步（Step 2，转发 2 项部分和，+4 MB/卡，得 3 项部分和）**：各卡将 Step 1 算出的 2 项部分和继续顺时针发给右邻累加——`R2` 发块 0（`110`）$\to$ `R3` 得 $110+1000=1110$，`R3` 发块 1（`2200`）$\to$ `R0` 得 $2200+2=2202$，`R0` 发块 2（`3003`）$\to$ `R1` 得 $3003+30=3033$，`R1` 发块 3（`44`）$\to$ `R2` 得 $44+400=444$（图 5 面板 ③ 中 4 个加粗彩色框）。
   - **④ 第 3 步完成（Step 3，末跳累加，+4 MB/卡，各卡各得 1 块完整归约和）**：各卡将 Step 2 的 3 项部分和发给最后一跳目标卡——`R3` 发块 0（`1110`）$\to$ `R0` 得块 0 四卡完整和 `[1111]`，`R0` 发块 1（`2202`）$\to$ `R1` 得块 1 四卡完整和 `[2222]`，`R1` 发块 2（`3033`）$\to$ `R2` 得块 2 四卡完整和 `[3333]`，`R2` 发块 3（`444`）$\to$ `R3` 得块 3 四卡完整和 `[4444]`：

$$y_k = \sum_{r=0}^{N-1} x_r[k], \quad \forall k \in \{0, \dots, N-1\} \tag{5}$$

   至此每张卡的输出体积缩小为输入的 $1 / N$（从 $16\text{ MB}$ 缩减为 $4\text{ MB}$ 对角归约分块）。在分布式训练中，**ZeRO-2/3 与 FSDP 在反向传播算出完整梯度后，立刻调用 `ReduceScatter` 将梯度归约并切分到各卡**，让每张卡只更新自己负责的 $1/N$ 参数，从而省去了 $(N-1)/N$ 的梯度与优化器状态显存。

2. **通信量推导与核算（对照图 5 底部核算栏）**：
   - 底层执行 `ReduceScatter` 时，绝不会先在某张卡上算出 $16\text{ MB}$ 全量总和再切开分发。对照图 5 面板 ① $\to$ ④，因为每张卡最开始已经在本地持有归属自己的那 $1$ 块（$4\text{ MB}$）初始分量，只需让其余 $N-1 = 3$ 张卡上的同名分块沿环滚动 $3$ 步（每步单卡收发 $S/N = 4\text{ MB}$）汇入本卡即可。其通信量算式与 `AllGather` 完全一致：

$$
\begin{aligned}
V_{\text{send}} &= (N - 1) \cdot \frac{S}{N} &&\text{（共走 N-1 步，每步发出 1 块 S/N）} \\
&= \frac{4 - 1}{4} \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 12\text{ MB} &&\text{（单卡实际发出 12 MB）} \\
V_{\text{recv}} &= \frac{N - 1}{N} \cdot S &&\text{（共走 N-1 步，每步接收并累加 1 块）} \\
&= 12\text{ MB} &&\text{（单卡实际接收 12 MB）} \\
V_{\text{total}} &= N \cdot V_{\text{send}} &&\text{（全组 N 张卡并发发送流量之和）} \\
&= (N - 1) \cdot S &&\text{（化简得全网总流量通式）} \\
&= 48\text{ MB} &&\text{（4 卡累计在环上搬运 48 MB）}
\end{aligned}
$$

#### AllReduce（全归约）

**AllReduce 是分布式训练与张量并行中最核心的「多对多」归约同步原语：它将全组所有进程的 $S$ 字节张量逐元素求和，并使每一张卡都获得完整的 $S$ 字节归约结果；在数学与物理实现上，一次 AllReduce 严格等价于一次 ReduceScatter 紧接一次 AllGather，单卡收发通信量翻倍为 $2\frac{N-1}{N}S$。**

![AllReduce 原语全步进拆解与通信量核算](/images/distributed-parallel/communication-topology/primitive-allreduce.svg)
*图 6：`AllReduce`（`op = SUM`, $N=4, S=16\text{ MB}$）完整七态逐跳拆解：从纯初始输入（① Step 0）出发，经阶段一 ReduceScatter 三步（② Step 1 $\to$ ③ Step 2 $\to$ ④ Step 3 得对角完整和），再经阶段二 AllGather 三步（⑤ Step 4 $\to$ ⑥ Step 5 $\to$ ⑦ Step 6 全组拼齐 $16\text{ MB}$）与通信量核算。*

1. **具体操作与七态两阶段逐跳追踪（对照图 6 面板 ① $\to$ ⑦）**：
   - **① 初始状态（Step 0，纯输入未做加法，累计 0 MB/卡）**：$4$ 张卡各自持有 $S = 16\text{ MB}$ 独立输入张量（每块 $4\text{ MB}$）——`R0` 为 $[1, 2, 3, 4]$，`R1` 为 $[10, 20, 30, 40]$，`R2` 为 $[100, 200, 300, 400]$，`R3` 为 $[1000, 2000, 3000, 4000]$。图中带粗框的 4 个对角分块（`R0:1`、`R1:20`、`R2:300`、`R3:4000`）准备在 Step 1 顺时针发给右邻。
   - **② 第 1 步（Step 1，阶段一第 1 跳，累计 4 MB/卡）**：每张卡 $r$ 将第 $r$ 块顺时针发给右邻就地相加——`R1[0]` 算出 $1+10=11$，`R2[1]` 算出 $20+200=220$，`R3[2]` 算出 $300+3000=3300$，`R0[3]` 算出 $4000+4=4004$（形成 2 卡部分和）。
   - **③ 第 2 步（Step 2，阶段一第 2 跳，累计 8 MB/卡）**：各卡把 Step 1 算出的 2 卡部分和继续顺时针发给右邻累加——`R2[0]` 算出 $11+100=111$，`R3[1]` 算出 $220+2000=2220$，`R0[2]` 算出 $3300+3=3303$，`R1[3]` 算出 $4004+40=4044$（形成 3 卡部分和）。
   - **④ 第 3 步（Step 3，阶段一 ReduceScatter 完成，累计 12 MB/卡）**：各卡把 3 卡部分和再顺时针传一跳并相加——`R3[0]` 算出 $111+1000=1111$，`R0[1]` 算出 $2220+2=2222$，`R1[2]` 算出 $3303+30=3333$，`R2[3]` 算出 $4044+400=4444$（图 6 面板 ④ 中红字粗框）。至此阶段一结束，每张卡恰好攒齐 $1$ 个 $4\text{ MB}$ 的四卡完整归约分块。
   - **⑤ 第 4 步（Step 4，阶段二 AllGather 第 1 跳，累计 16 MB/卡）**：进入阶段二后不再做加法，各卡把刚攒齐的那 1 块完整归约和顺时针发给右邻直接覆盖写入——`R0[0]←+1111`、`R1[1]←+2222`、`R2[2]←+3333`、`R3[3]←+4444`，每张卡已持有 $2$ 块完整归约和。
   - **⑥ 第 5 步（Step 5，阶段二 AllGather 第 2 跳，累计 20 MB/卡）**：各卡将 Step 4 新收到的完整和继续顺时针覆盖转发给右邻——`R1[0]←+1111`、`R2[1]←+2222`、`R3[2]←+3333`、`R0[3]←+4444`，每张卡已持有 $3$ 块完整归约和。
   - **⑦ 第 6 步完成（Step 6，阶段二 AllGather 末跳，累计 24 MB/卡）**：各卡将最后 1 块完整和再顺时针转发一跳——`R2[0]←+1111`、`R3[1]←+2222`、`R0[2]←+3333`、`R1[3]←+4444`。至此全部 $4$ 张卡均获得一模一样的 $16\text{ MB}$ 完整归约张量 $[1111, 2222, 3333, 4444]$。由此得到一条贯穿分布式系统设计的**代数对偶恒等式**：

$$\operatorname{AllReduce}(x_0, \dots, x_{N-1}) \equiv \operatorname{AllGather}\!\left(\operatorname{ReduceScatter}(x_0, \dots, x_{N-1})\right) \tag{6}$$

2. **通信量推导与核算（对照图 6 右下角核算栏）**：
   - 既然 `AllReduce` 在底层就是先跑一遍 `ReduceScatter`（走 $N-1 = 3$ 步，单卡发出 $\frac{N-1}{N}S = 12\text{ MB}$），再跑一遍 `AllGather`（再走 $N-1 = 3$ 步，单卡又发出 $\frac{N-1}{N}S = 12\text{ MB}$），那么<mark>`AllReduce` 的总步数与总通信量就严格等于这两个分片原语的直接相加</mark>：

$$
\begin{aligned}
V_{\text{send}} &= V_{\text{send}}(\text{ReduceScatter}) + V_{\text{send}}(\text{AllGather}) &&\text{（两阶段单卡发出流量相加）} \\
&= \frac{N - 1}{N} \cdot S + \frac{N - 1}{N} \cdot S &&\text{（代入各自的单卡流量式）} \\
&= 2 \cdot \frac{N - 1}{N} \cdot S &&\text{（合并得 AllReduce 流量通式）} \\
&= 2 \times \frac{4 - 1}{4} \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 1.5 \times 16\text{ MB} &&\text{（4 卡时通信倍率为 1.5 倍）} \\
&= 24\text{ MB} &&\text{（单卡实际发出 24 MB）} \\
V_{\text{recv}} &= 2 \cdot \frac{N - 1}{N} \cdot S &&\text{（每步收发对称，接收量相同）} \\
&= 24\text{ MB} &&\text{（单卡实际接收 24 MB）} \\
V_{\text{total}} &= N \cdot V_{\text{send}} &&\text{（全组 N 张卡总发出物理流量）} \\
&= 2(N - 1) \cdot S &&\text{（约去分母 N）} \\
&= 2 \times (4 - 1) \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 96\text{ MB} &&\text{（全网链路总搬运流量）}
\end{aligned}
$$

   - 请特别留意系数 $2\frac{N-1}{N}$ 的物理意义：当 $N=2$ 卡时系数为 $1.0$（单卡发 $16\text{ MB}$），当 $N=4$ 卡时系数为 $1.5$（单卡发 $24\text{ MB}$），当 $N=8$ 卡时系数为 $1.75$（单卡发 $28\text{ MB}$），当卡数无限扩大时系数渐近收敛于 $2.0$（单卡发 $2S = 32\text{ MB}$）。也就是说，**无论集群扩展到多少张 GPU，完成一次 `AllReduce` 时单张显卡需要发出的物理字节数永远不会超过张量自身体积的 $2$ 倍**！

#### AllToAll（全互换）

**AllToAll 是唯一不做元素求和、专职跨卡数据重排的「多对多」矩阵转置原语：每张卡将本地张量切分为 $N$ 块，将第 $k$ 块精准投递给 `Rank k`，并从 `Rank k` 接收对方的第 $r$ 块；因对角线分块留存本地，单卡跨卡收发通信量均为 $\frac{N-1}{N}S$。**

![AllToAll 原语全步进拆解与通信量核算](/images/distributed-parallel/communication-topology/primitive-alltoall.svg)
*图 7：`AllToAll`（$N=4, S=16\text{ MB}$）从初始对角块自留（① Step 0, $d=0$）经 $N-1 = 3$ 步按位移跨距逐跳互换（② Step 1: $d=+1 \to$ ③ Step 2: $d=+2 \to$ ④ Step 3: $d=+3$）完成 $4\times 4$ 分块矩阵全局转置的逐跳过程与通信量核算。*

1. **具体操作与三步跨距交换算例追踪（对照图 7 面板 ① $\to$ ④）**：
   - **① 初始状态（Step 0，偏移 $d=0$ 对角块自留）**：$4$ 张卡各自持有一份 $S = 16\text{ MB}$ 的输入张量，按**目标去向卡号**切分为 $4$ 个 $4\text{ MB}$ 分块——`R0` 持有 $[A_0, A_1, A_2, A_3]$（下标 $0..3$ 代表该分块要发往的目标 Rank 号），`R1` 持有 $[B_0, B_1, B_2, B_3]$，`R2` 持有 $[C_0, C_1, C_2, C_3]$，`R3` 持有 $[D_0, D_1, D_2, D_3]$。其中主对角线上的 4 块（`R0:A0`、`R1:B1`、`R2:C2`、`R3:D3`）目标去向本身就是本卡（偏移 $d=0$），直接留存本地显存（图 7 面板 ① 中标有「自留」的实线框），其余非对角块分 3 步按位移跨距 $d = +1, +2, +3$ 依次投递。
   - **② 第 1 步（Step 1，向跨距 $d=+1$ 的右邻卡发送，+4 MB/卡）**：每张卡 $i$ 将发往目标 $(i+1)\bmod 4$ 的分块投递出去，并存入目标卡的第 $i$ 号行槽位——`R0` 发 $A_1 \to \text{R1}[0]$，`R1` 发 $B_2 \to \text{R2}[1]$，`R2` 发 $C_3 \to \text{R3}[2]$，`R3` 发 $D_0 \to \text{R0}[3]$（图 7 面板 ② 中 `+A1, +B2, +C3, +D0` 加粗框），此时每张卡已就位 $2$ 个转置分块（$8\text{ MB}$）。
   - **③ 第 2 步（Step 2，向跨距 $d=+2$ 的对角卡互换，+4 MB/卡）**：每张卡 $i$ 与目标 $(i+2)\bmod 4$ 成对互换分块——`R0` 与 `R2` 互换 $A_2 \leftrightarrow C_0$，`R1` 与 `R3` 互换 $B_3 \leftrightarrow D_1$（图 7 面板 ③ 中 `+C0, +D1, +A2, +B3` 加粗框），此时每张卡已就位 $3$ 个转置分块（$12\text{ MB}$）。
   - **④ 第 3 步完成（Step 3，向跨距 $d=+3$ 的左邻卡发送，+4 MB/卡）**：每张卡 $i$ 向最后一个目标 $(i+3)\bmod 4$ 投递剩余的最后 1 块分片——`R0` 发 $A_3 \to \text{R3}[0]$，`R1` 发 $B_0 \to \text{R0}[1]$，`R2` 发 $C_1 \to \text{R1}[2]$，`R3` 发 $D_2 \to \text{R2}[3]$（图 7 面板 ④ 中 `+B0, +C1, +D2, +A3` 加粗框）。走完 $N - 1 = 3$ 步后，整张 $4 \times 4$ 分块矩阵完成了标准的**行列转置**——`R0` 汇集了 $[A_0, B_0, C_0, D_0]$，`R1` 汇集了 $[A_1, B_1, C_1, D_1]$，`R2` 汇集了 $[A_2, B_2, C_2, D_2]$，`R3` 汇集了 $[A_3, B_3, C_3, D_3]$：

$$y_r[k] = x_k[r], \quad \forall r, k \in \{0, \dots, N-1\} \tag{7}$$

   在混合专家模型（MoE）的专家并行（EP）中，门控网络算出每个 Token 该去哪张卡的专家后，正是靠一次 `AllToAll` 将 Token 精准路由到目标 GPU，算完专家 FFN 后再靠第二次逆向 `AllToAll` 把 Token 送回原卡。

2. **通信量推导与核算（对照图 7 底部核算栏）**：
   - 对照图 7 面板 ①，主对角线分块（$A_0, B_1, C_2, D_3$，每卡 $1$ 块，大小为 $S / N = 4\text{ MB}$）直接留在本地显存，**不产生任何跨卡网络流量**。每张卡在 Step 1、Step 2、Step 3 中各向外发出 $1$ 块非对角线分块（共 $N - 1 = 3$ 块）、并各接收 $1$ 块：

$$
\begin{aligned}
V_{\text{send}} &= (N - 1) \cdot \frac{S}{N} &&\text{（排除 1 块本地对角块，3 步共发 N-1 块）} \\
&= \frac{4 - 1}{4} \times 16\text{ MB} &&\text{（代入 N = 4, S = 16 MB）} \\
&= 12\text{ MB} &&\text{（单卡实际跨卡发出 12 MB）} \\
V_{\text{recv}} &= (N - 1) \cdot \frac{S}{N} &&\text{（3 步从其余 N-1 张卡各接收 1 块 S/N）} \\
&= 12\text{ MB} &&\text{（单卡实际跨卡接收 12 MB）} \\
V_{\text{total}} &= N(N - 1) \cdot \frac{S}{N} &&\text{（全网共 N(N-1) 条有向点对点流）} \\
&= (N - 1) \cdot S &&\text{（约去分母 N）} \\
&= 48\text{ MB} &&\text{（全网链路总搬运流量）}
\end{aligned}
$$

   - 需要注意，虽然在理想均匀切分下 `AllToAll` 的单卡通信量公式与 `AllGather` / `ReduceScatter` 相同（均为 $\frac{N-1}{N}S = 12\text{ MB}$），但在底层硬件行为上两者截然不同：`AllGather` 全程只需与环上相邻的两张卡通信，而 `AllToAll` 的 $N-1$ 步需要每张卡依次与全组其余所有卡建立跨距连接，且在 MoE 动态路由下各分块大小往往不均匀（通过 `all_to_all_single` 的 `input_split_sizes` 指定），极易受最慢那条跨机链路或热门专家卡拥塞的拖累。

### 并行策略中的原语选型边界

**不同并行策略对通信原语的选型，本质上是在「通信后是否立即需要全量张量」与「能否将分片驻留以节省显存」之间做工程折中。**

将上述六种集合通信原语与点对点通信在 $N=4, S=16\text{ MB}$ 基准算例下的形状契约、单卡发出流量、全网总流量及典型并行落点汇总于表 1：

| 通信原语 | 单卡输入体积 | 单卡输出体积 | 单卡发出流量 $V_{\text{send}}$ 通式 | $N=4, S=16\text{ MB}$ 单卡发出量 | $N=4, S=16\text{ MB}$ 全网总流量 | 典型 AI Infra 并行场景 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Send / Recv** | $S$（仅发送卡） | $S$（仅接收卡） | $S$（仅发送卡） | $16\text{ MB}$ | $16\text{ MB}$ | 流水线并行（PP）相邻 Stage 间传递微批次激活与梯度 |
| **Broadcast** | $S$（仅 root） | $S$（全组） | $S$（root 瓶颈） | $16\text{ MB}$ | $48\text{ MB}$ | 初始权重同步、TP 组内采样 Token ID 广播 |
| **Reduce** | $S$（全组） | $S$（仅 root） | $S$（非 root） | $16\text{ MB}$ | $48\text{ MB}$ | 单主卡汇总局部 Loss 或评估统计指标 |
| **AllGather** | $S / N$ | $S$ | $\displaystyle \frac{N-1}{N} S$ | $12\text{ MB}$ | $48\text{ MB}$ | ZeRO-3 / FSDP 前反向按需收集完整参数、TP+SP 列并行前向激活拼合 |
| **ReduceScatter** | $S$ | $S / N$ | $\displaystyle \frac{N-1}{N} S$ | $12\text{ MB}$ | $48\text{ MB}$ | ZeRO-2/3 与 FSDP 反向梯度归约分片、TP+SP 行并行输出切分 |
| **AllReduce** | $S$ | $S$ | $\displaystyle 2 \frac{N-1}{N} S$ | $24\text{ MB}$ | $96\text{ MB}$ | 标准 DDP 反向梯度同步、传统 Megatron TP 前反向激活聚合 |
| **AllToAll** | $S$ | $S$ | $\displaystyle \frac{N-1}{N} S$ | $12\text{ MB}$ | $48\text{ MB}$ | MoE 专家并行（EP）的 Token 路由分发与回收、Ulysses 序列并行维度转置 |

对照表 1 的量化账本，可以彻底想通现代大模型并行架构的两项核心演进：
1. **为什么 ZeRO / FSDP 与序列并行（SP）要把 `AllReduce` 拆开？** 对照表 1 的第 4、5、6 行：一次 `AllReduce` 的单卡发出流量（$24\text{ MB}$）本来就一分不差地等于一次 `ReduceScatter`（$12\text{ MB}$）加上一次 `AllGather`（$12\text{ MB}$）。把 `AllReduce` 拆成这两步，**在网络总通信量上没有任何额外代价**，却允许系统在 `ReduceScatter` 之后、`AllGather` 之前，让每张卡只驻留 $S/N = 4\text{ MB}$ 的分片状态（无论是梯度、优化器状态还是 LayerNorm/Dropout 的中间激活），从而零通信代价地把显存占用削减为原来的 $1/N$。
2. **为什么 DeepSeek-V3 / Mixtral 等 MoE 架构必须为专家并行（EP）单独规划高带宽网络域？** 因为 `AllToAll` 虽然单卡发送量也是 $\frac{N-1}{N}S = 12\text{ MB}$，但它无法像 `AllReduce` 那样通过简单的单向环把流量限制在相邻两卡之间，而是产生 $N(N-1) = 12$ 条全互联并发流，对交换机背板的无阻塞全双工转发能力提出了极高要求。

## NCCL 架构与通信拓扑算法

集合通信原语规定了输入输出契约与理论最小通信量，而底层如何把这些分块调度到多卡链路上而不发生拥塞，则是通信库的核心职责。如果让所有进程同时向同一张卡发送大包，接收端链路会立刻成为瓶颈；通信库必须将逻辑原语映射为与物理拓扑匹配的步进算法。

### NCCL 通信执行原理

**NCCL 的核心设计是将集合通信包装成运行在 GPU 流多处理器（SM）上的持久化 CUDA 内核，由 GPU 线程直接驱动显存读写、分块归约与链路转发。**

在早期的 CPU 驱动型 MPI 实现中，每次跨卡通信都需要 CPU 主线程介入调度显存拷贝与网络发包，频繁的主机-设备同步会带来数十微秒的调度空泡。[NVIDIA NCCL](https://github.com/NVIDIA/nccl) 通过三项底层机制实现了接近硬件极限的吞吐：

1. **拓扑自动探测与图匹配**：在通信域初始化阶段，NCCL 会读取操作系统的 `/sys` PCIe 设备树、NVML（NVIDIA 管理库）的 NVLink 连接信息以及 InfiniBand Verbs 网卡属性，构建一张包含所有 GPU、PCIe Switch、CPU NUMA 节点与网卡的加权有向图，并在图上自动搜索带宽最大的环（Ring）与树（Tree）路径。
2. **SM 内核融合归约与搬运**：调用 `ncclAllReduce` 时，NCCL 会在传入的 `cudaStream_t` 上发射一个专用的 CUDA Kernel（占用少量 SM，通常为 4 到 32 个 Thread Block，每个 Block 对应一个通信通道 Channel）。这些 GPU 线程不仅负责从接收缓冲区搬运数据、向下一跳发送缓冲区写入数据，还在**片上寄存器中顺带完成了求和归约运算**，省去了额外启动独立计算算子读写 HBM 显存的往返开销。
3. **微块流式并发（Chunk Streaming）**：NCCL 不会等整个 $4\text{ MB}$ 分块收齐才转发给下一跳，而是将分块进一步切分为几百 KB 的微块（Slice），利用片上共享内存与环形 FIFO 队列实现「上游边写、本地边加、下游边发」的流式并发。

### 典型逻辑拓扑算法

**NCCL 主要依赖 Ring 环状算法与 Double Binary Tree 双二叉树算法：前者是恒定打满带宽的吞吐主力，后者则将大规模集群的通信延迟从线性级降至对数级。**

#### Ring 环状步进算法

**Ring 环状步进算法将 $N$ 张 GPU 排成单向逻辑闭环，通过 $N-1$ 步 ReduceScatter 与 $N-1$ 步 AllGather 的确定性下标移位，在 $2(N-1)$ 步内无拥塞地跑满全部物理链路。**

![Ring AllReduce 标准公式与 4 卡 6 步全状态数值追踪](/images/distributed-parallel/communication-topology/ring-allreduce-pipeline.svg)
*图 8：Ring 环状步进算法的单向逻辑环与通用步进公式（区域 A），以及 $N=4$ 卡算例从纯初始状态（Step 0）经两阶段共 $2(N-1)=6$ 步的全状态数值演进与代价验算（区域 B）。*

**（一）标准公式与通用步进步骤**

设通信组共有 $N$ 个进程（$r \in \{0, 1, \dots, N-1\}$），沿顺时针方向首尾相连组成单向逻辑环（对照图 8 区域 A）。任意进程 $r$ 的上游接收邻居（左邻）与下游发送邻居（右邻）由取模运算唯一确定：

$$p_{\text{prev}} = (r - 1 + N) \bmod N, \quad p_{\text{next}} = (r + 1) \bmod N \tag{8}$$

每张卡的输入张量总体积为 $S$，沿第 0 维等分为 $N$ 个连续分块，单块体积为 $\Delta S = S / N$。记进程 $r$ 在第 $t$ 步结束时的本地缓冲区状态为 $B_r^{(t)}[0 \dots N-1]$，初始状态（$t = 0$）满足 $B_r^{(0)}[k] = x_r[k]$。整个 Ring AllReduce 严格按以下三个标准公式步骤推进：

1. **阶段一：Ring ReduceScatter 步进公式（共 $N - 1$ 步，步数 $t = 1, 2, \dots, N - 1$）**：
   - 在第 $t$ 步中，每个进程 $r$ 同时向顺时针右邻 $p_{\text{next}}$ 发送 $1$ 个分块，并从逆时针左邻 $p_{\text{prev}}$ 接收 $1$ 个分块。发送分块下标 $k_{\text{send}}^{(t)}$ 与接收累加分块下标 $k_{\text{recv}}^{(t)}$ 的标准移位公式为：

$$k_{\text{send}}^{(t)} = (r - t + 1 + N) \bmod N, \quad k_{\text{recv}}^{(t)} = (r - t + N) \bmod N \tag{9}$$

   - 进程 $r$ 将从左邻收到的分块与本地第 $k_{\text{recv}}^{(t)}$ 号槽位**就地相加**（其余未接收槽位保持上一拍数值不变）：

$$B_r^{(t)}\!\left[k_{\text{recv}}^{(t)}\right] = B_r^{(t-1)}\!\left[k_{\text{recv}}^{(t)}\right] + B_{p_{\text{prev}}}^{(t-1)}\!\left[k_{\text{recv}}^{(t)}\right] \tag{10}$$

   - **阶段一收敛不变量**：当第 $t = N - 1$ 步结束时，代入公式 $(9)$ 可得 $k_{\text{recv}}^{(N-1)} = (r - (N - 1) + N) \bmod N = (r + 1) \bmod N$。此时每个进程 $r$ 的第 $k_r^* = (r + 1) \bmod N$ 号槽位恰好沿环走遍了全部 $N$ 张卡，攒齐了全组 $N$ 卡的完整归约总和：

$$B_r^{(N-1)}\!\left[(r + 1) \bmod N\right] = \sum_{i=0}^{N-1} x_i\!\left[(r + 1) \bmod N\right] \tag{11}$$

2. **阶段二：Ring AllGather 步进公式（共 $N - 1$ 步，步数 $t = 1, 2, \dots, N - 1$）**：
   - 阶段二从每张卡已在阶段一攒齐的那块完整归约和 $k_r^* = (r + 1) \bmod N$ 出发，沿同一个顺时针环接力广播。在阶段二的第 $t$ 步（对应全局第 $N - 1 + t$ 步）中，发送下标 $k_{\text{send}}^{\prime(t)}$ 与接收写入下标 $k_{\text{recv}}^{\prime(t)}$ 的标准移位公式为：

$$k_{\text{send}}^{\prime(t)} = (r - t + 2 + N) \bmod N, \quad k_{\text{recv}}^{\prime(t)} = (r - t + 1 + N) \bmod N \tag{12}$$

   - 因为传递的已经是四卡完整归约和，接收端**不再做加法，而是直接覆盖写入**本地第 $k_{\text{recv}}^{\prime(t)}$ 号槽位：

$$B_r^{(N-1+t)}\!\left[k_{\text{recv}}^{\prime(t)}\right] = B_{p_{\text{prev}}}^{(N-2+t)}\!\left[k_{\text{recv}}^{\prime(t)}\right] \tag{13}$$

3. **总跳数、单卡流量与端到端耗时公式**：
   - 记单次跨卡跳步的固定启动延迟为 $\alpha_{\text{hop}}$，物理链路单向带宽为 $B_{\text{bus}}$，将两阶段的串行步数与每步单块体积 $\Delta S = S / N$ 合成为标准代价方程：

$$
\begin{aligned}
H_{\text{Ring}} &= (N - 1) + (N - 1) &&\text{（阶段一与阶段二各走 N-1 步）} \\
&= 2(N - 1) &&\text{（Ring 总串行跳数）} \\
V_{\text{Ring}} &= H_{\text{Ring}} \cdot \Delta S &&\text{（总步数乘每步单块体积 S/N）} \\
&= 2 \cdot \frac{N - 1}{N} \cdot S &&\text{（Ring 单卡总收发流量）} \\
T_{\text{Ring}}(S, N) &= 2(N - 1)\alpha_{\text{hop}} + 2\frac{N - 1}{N} \cdot \frac{S}{B_{\text{bus}}} &&\text{（Ring 端到端理论耗时公式）}
\end{aligned}
$$

**（二）4 卡简单数据例子全程手算验证**

为了把上述公式对应到具体数字，取 $N = 4$ 张 GPU（`Rank 0..3`），完整张量体积 $S = 16\text{ MB}$，切为 $4$ 个分块（每块 $\Delta S = S/N = 4\text{ MB}$）。令 $t = 0$ 时四张卡的初始缓冲区数值分别为：
- `Rank 0`：$B_0^{(0)} = [1,\ 2,\ 3,\ 4]$
- `Rank 1`：$B_1^{(0)} = [10,\ 20,\ 30,\ 40]$
- `Rank 2`：$B_2^{(0)} = [100,\ 200,\ 300,\ 400]$
- `Rank 3`：$B_3^{(0)} = [1000,\ 2000,\ 3000,\ 4000]$

对照图 8 区域 B，直接代入公式 $(9) \sim (13)$ 手算全部 $2(4-1) = 6$ 步的每一步动作与缓冲区结果（下方表格中**加粗**的数字代表该步刚刚被更新的槽位）：

1. **阶段一（Ring ReduceScatter，前 $3$ 步，边传边累加）**：
   - **Step 1（$t = 1$）**：由公式 $(9)$ 算得发送下标为 $r$（每张卡发第 $r$ 块：$\text{R0}$ 发块 $0$ 值 $1 \to \text{R1}$，$\text{R1}$ 发块 $1$ 值 $20 \to \text{R2}$，$\text{R2}$ 发块 $2$ 值 $300 \to \text{R3}$，$\text{R3}$ 发块 $3$ 值 $4000 \to \text{R0}$），接收并相加下标为 $(r - 1 + 4) \bmod 4$。执行公式 $(10)$ 后，$\text{R0}$ 的块 $3$ 变为 $4 + 4000 = \mathbf{4004}$，$\text{R1}$ 的块 $0$ 变为 $10 + 1 = \mathbf{11}$，$\text{R2}$ 的块 $1$ 变为 $200 + 20 = \mathbf{220}$，$\text{R3}$ 的块 $2$ 变为 $3000 + 300 = \mathbf{3300}$。
   - **Step 2（$t = 2$）**：每张卡把上一步刚加出来的两卡部分和继续发给右邻（发送下标为 $(r - 1 + 4) \bmod 4$），同时在槽位 $(r - 2 + 4) \bmod 4$ 接收左邻发来的两卡部分和并加上自身分量：$\text{R0}$ 的块 $2$ 变为 $3 + 3300 = \mathbf{3303}$，$\text{R1}$ 的块 $3$ 变为 $40 + 4004 = \mathbf{4044}$，$\text{R2}$ 的块 $0$ 变为 $100 + 11 = \mathbf{111}$，$\text{R3}$ 的块 $1$ 变为 $2000 + 220 = \mathbf{2220}$。
   - **Step 3（$t = 3$）**：在槽位 $(r - 3 + 4) \bmod 4 = (r + 1) \bmod 4$ 完成最后一次累加！此时 `Rank 0` 在槽位 $1$ 算出 $2 + 2220 = \mathbf{2222}$，`Rank 1` 在槽位 $2$ 算出 $30 + 3303 = \mathbf{3333}$，`Rank 2` 在槽位 $3$ 算出 $400 + 4044 = \mathbf{4444}$，`Rank 3` 在槽位 $0$ 算出 $1000 + 111 = \mathbf{1111}$。至此 `ReduceScatter` 阶段结束，每张卡恰好持有 $1$ 块完整的四卡总和（各占 $4\text{ MB}$）。

2. **阶段二（Ring AllGather，后 $3$ 步，只覆盖不累加）**：
   - **Step 4（阶段二 $t = 1$）**：由公式 $(12)$ 算得各卡将刚攒齐的第 $(r+1)\bmod 4$ 号完整块发给右邻，覆盖写入右邻的第 $r$ 号槽位：$\text{R3}$ 把 $\mathbf{1111}$ 覆盖写入 $\text{R0}[0]$，$\text{R0}$ 把 $\mathbf{2222}$ 覆盖写入 $\text{R1}[1]$，$\text{R1}$ 把 $\mathbf{3333}$ 覆盖写入 $\text{R2}[2]$，$\text{R2}$ 把 $\mathbf{4444}$ 覆盖写入 $\text{R3}[3]$（每卡拥有 $2$ 块完整结果）。
   - **Step 5（阶段二 $t = 2$）**：继续将刚收到的完整块向右接力一步：$\text{R0}[3] \leftarrow \mathbf{4444}$，$\text{R1}[0] \leftarrow \mathbf{1111}$，$\text{R2}[1] \leftarrow \mathbf{2222}$，$\text{R3}[2] \leftarrow \mathbf{3333}$（每卡拥有 $3$ 块完整结果）。
   - **Step 6（阶段二 $t = 3$）**：走完最后一跳，$\text{R0}[2] \leftarrow \mathbf{3333}$，$\text{R1}[3] \leftarrow \mathbf{4444}$，$\text{R2}[0] \leftarrow \mathbf{1111}$，$\text{R3}[1] \leftarrow \mathbf{2222}$。全部 $4$ 张卡的缓冲区均变为完整的 $[1111,\ 2222,\ 3333,\ 4444]$！

| 演进阶段与步数 | 本步发送槽位 $k_{\text{send}}$ | 本步更新槽位 $k_{\text{recv}}$ | `Rank 0` 缓冲区状态 | `Rank 1` 缓冲区状态 | `Rank 2` 缓冲区状态 | `Rank 3` 缓冲区状态 | 单卡累计发出量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **初始 ($t=0$)** | — | — | $[1, 2, 3, 4]$ | $[10, 20, 30, 40]$ | $[100, 200, 300, 400]$ | $[1000, 2000, 3000, 4000]$ | $0\text{ MB}$ |
| **Step 1 (RS $t=1$)** | $r$ | $(r-1)\bmod 4$ | $[1, 2, 3, \mathbf{4004}]$ | $[\mathbf{11}, 20, 30, 40]$ | $[100, \mathbf{220}, 300, 400]$ | $[1000, 2000, \mathbf{3300}, 4000]$ | $4\text{ MB}$ |
| **Step 2 (RS $t=2$)** | $(r-1)\bmod 4$ | $(r-2)\bmod 4$ | $[1, 2, \mathbf{3303}, 4004]$ | $[11, 20, 30, \mathbf{4044}]$ | $[\mathbf{111}, 220, 300, 400]$ | $[1000, \mathbf{2220}, 3300, 4000]$ | $8\text{ MB}$ |
| **Step 3 (RS $t=3$)** | $(r-2)\bmod 4$ | $(r+1)\bmod 4$ | $[1, \mathbf{2222}, 3303, 4004]$ | $[11, 20, \mathbf{3333}, 4044]$ | $[111, 220, 300, \mathbf{4444}]$ | $[\mathbf{1111}, 2220, 3300, 4000]$ | $12\text{ MB}$ |
| **Step 4 (AG $t=1$)** | $(r+1)\bmod 4$ | $r$ | $[\mathbf{1111}, 2222, 3303, 4004]$ | $[11, \mathbf{2222}, 3333, 4044]$ | $[111, 220, \mathbf{3333}, 4444]$ | $[1111, 2220, 3300, \mathbf{4444}]$ | $16\text{ MB}$ |
| **Step 5 (AG $t=2$)** | $r$ | $(r-1)\bmod 4$ | $[1111, 2222, 3303, \mathbf{4444}]$ | $[\mathbf{1111}, 2222, 3333, 4044]$ | $[111, \mathbf{2222}, 3333, 4444]$ | $[1111, 2220, \mathbf{3333}, 4444]$ | $20\text{ MB}$ |
| **Step 6 (AG $t=3$)** | $(r-1)\bmod 4$ | $(r-2)\bmod 4$ | $[1111, 2222, \mathbf{3333}, 4444]$ | $[1111, 2222, 3333, \mathbf{4444}]$ | $[\mathbf{1111}, 2222, 3333, 4444]$ | $[1111, \mathbf{2222}, 3333, 4444]$ | **$24\text{ MB}$** |

最后代入端到端耗时公式验算：设节点内单跳延迟 $\alpha_{\text{hop}} = 2\text{ }\mu\text{s}$，物理链路单向带宽 $B_{\text{bus}} = 100\text{ GB/s}$，则 $4$ 卡同步 $S = 16\text{ MB}$（$0.016\text{ GB}$）的总跳数为 $H_{\text{Ring}} = 6$ 跳，单卡发送量为 $V_{\text{Ring}} = 24\text{ MB}$（$0.024\text{ GB}$），端到端总耗时一步一换行计算如下：

$$
\begin{aligned}
T_{\text{Ring}} &= 6 \times 2\text{ }\mu\text{s} + \frac{0.024\text{ GB}}{100\text{ GB/s}} &&\text{（代入 6 跳延迟与 24 MB 传输项）} \\
&= 12\text{ }\mu\text{s} + 240\text{ }\mu\text{s} &&\text{（分别算出延迟项与带宽项）} \\
&= 252\text{ }\mu\text{s} &&\text{（折合 0.252 ms）}
\end{aligned}
$$

#### Tree 与双二叉树算法

**双二叉树（Double Binary Tree）算法通过构造两棵「奇偶角色互换」的互补二叉树，将张量对半切分后并发执行上行归约与下行广播，在保持 $100\%$ 全双工带宽利用率的同时将串行跳数从线性级 $2(N-1)$ 压缩至对数级 $2\log_2 N$。**

**（一）标准公式与通用步进步骤**

尽管 Ring 算法的带宽利用率极高，但它的串行跳数 $H_{\text{Ring}} = 2(N-1)$ 随卡数 $N$ 呈线性增长。当集群规模扩大到数百上千张 GPU 时，线性增长的延迟项 $2(N-1)\alpha_{\text{hop}}$ 会成为绝对瓶颈。为了把跳数降到对数级，[NCCL 自 2.4 版本起引入了双二叉树（Double Binary Trees）算法](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)，其标准数学构造与步进步骤如下：

1. **单棵满二叉树（Simple Binary Tree）的步进规则与半带宽瓶颈**：
   - 将 $N$ 个进程排成一棵高度为 $d = \log_2 N$ 的二叉树。对于树中任意内部节点 $p$，记其左、右子节点分别为 $c_L(p)$ 与 $c_R(p)$，父节点为 $\text{parent}(p)$。
   - **上行归约阶段（Up-Tree Reduce，共 $\log_2 N$ 步）**：从底层叶子节点开始逐层向上汇合，每个节点 $p$ 收到左右子节点的子树归约和 $u_{c_L}$、$u_{c_R}$ 后，与自身输入张量 $x_p$ 相加并继续向父节点 $\text{parent}(p)$ 发送：

$$u_p = x_p + u_{c_L(p)} + u_{c_R(p)} \tag{14}$$

   - **下行广播阶段（Down-Tree Broadcast，共 $\log_2 N$ 步）**：树根 `root` 在第 $\log_2 N$ 步算出全局总和 $y = u_{\text{root}} = \sum_{r=0}^{N-1} x_r$ 后，沿原树边反向逐层向下复制给左右子节点 $c_L(p)$ 与 $c_R(p)$，再经 $\log_2 N$ 步使全组所有节点获得 $y$。
   - **单树的物理瓶颈公式**：单棵二叉树虽然将串行跳数降到了 $H_{\text{Tree}} = 2\log_2 N$，但在一棵满二叉树中，内部节点有 $2$ 个子节点（上行收 $2$ 份发 $1$ 份、下行收 $1$ 份发 $2$ 份，双向流量为 $2S$），而占总数恰好一半（$N/2$ 个）的底层叶子节点**没有任何子节点**（上行只发 $1$ 份 $S$、下行只收 $1$ 份 $S$，一半的收发通道空置）。因此单棵二叉树的最大物理带宽利用率被锁死在 $50\%$。

![NCCL 32 卡双二叉树互补拓扑结构](/images/distributed-parallel/communication-topology/nccl-double-binary-tree.png)
*图 9：NCCL 在 32 个 Rank 上构建的两棵互补二叉树（左：Tree 1 实线树，偶数号为内部节点、奇数号为叶子；右：Tree 2 虚线树，奇数号为内部节点、偶数号为叶子）。来源：[NVIDIA Technical Blog — Massively Scale Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)。*

2. **双二叉树（Double Binary Tree）的互补角色翻转与数据对半切分公式**：
   - 为了填满叶子节点闲置的那 $50\%$ 带宽，NCCL 在同一组 $N$ 张 GPU 上同时构造两棵角色互补的二叉树 $\mathcal{T}_1$ 与 $\mathcal{T}_2$（对照图 9 左右两棵树），并将每张卡的输入张量 $x_r$（总体积 $S$）沿元素维对半切分为前半块 $x_r^{(A)}$（体积 $S_A = S/2$）与后半块 $x_r^{(B)}$（体积 $S_B = S/2$）：
     - **第一棵树 $\mathcal{T}_1$（负责归约并广播前半块 $x_r^{(A)}$，大小 $S/2$）**：所有**偶数号进程**（$r \bmod 2 = 0$）充当内部节点，所有**奇数号进程**（$r \bmod 2 = 1$）充当底层叶子节点；
     - **第二棵树 $\mathcal{T}_2$（负责归约并广播后半块 $x_r^{(B)}$，大小 $S/2$）**：将角色完全镜像翻转，使所有**奇数号进程**（$r \bmod 2 = 1$）充当 $\mathcal{T}_2$ 的内部节点，所有**偶数号进程**（$r \bmod 2 = 0$）退居为 $\mathcal{T}_2$ 的底层叶子节点。
   - **单卡链路负载均衡不变量**：把 $\mathcal{T}_1$ 与 $\mathcal{T}_2$ 叠加后，任意进程 $r$ 在一棵树中是内部节点（连接 $1$ 父 $2$ 子，就 $S/2$ 数据收发 $3 \times (S/2)$），在另一棵树中是叶子节点（仅连接 $1$ 父，就另一半 $S/2$ 数据收发 $1 \times (S/2)$）。两棵树合计在每张卡上恰好构成「$2$ 条入边 + $2$ 条出边」的对称负载。

3. **总跳数、单卡流量与端到端耗时公式**：
   - 在微块流水稳态下，$\mathcal{T}_1$ 与 $\mathcal{T}_2$ 同时并发执行「上行 Reduce + 下行 Broadcast」，每张卡在每棵树上就 $S/2$ 的数据各发出 $2 \times (S/2) = S$（上行阶段与下行阶段合计）、接收 $2 \times (S/2) = S$，两棵树叠加的标准代价方程为：

$$
\begin{aligned}
H_{\text{DBTree}} &= \log_2 N + \log_2 N &&\text{（上行归约与下行广播各 log2(N) 跳）} \\
&= 2 \log_2 N &&\text{（双二叉树对数级总跳数）} \\
V_{\text{DBTree}} &= V(\mathcal{T}_1) + V(\mathcal{T}_2) &&\text{（两棵互补树单卡流量叠加）} \\
&= 2 \cdot \frac{S}{2} + 2 \cdot \frac{S}{2} &&\text{（每棵树上下行各传 S/2）} \\
&= 2S &&\text{（双二叉树单卡稳态通信量恒为 2S）} \\
T_{\text{DBTree}}(S, N) &= (2 \log_2 N)\alpha_{\text{hop}} + \frac{2S}{B_{\text{bus}}} &&\text{（双二叉树端到端理论耗时公式）}
\end{aligned}
$$

**（二）4 卡数据对半切分算例与 64 卡耗时对比算例**

下面先用与前文完全相同的 4 卡数据例子手算一遍双二叉树的数据合成过程，再用 64 卡集群算例对比它与 Ring 的耗时差异。

![双二叉树 4 卡数据切分并发归约广播算例与 64 卡耗时对比](/images/distributed-parallel/communication-topology/double-binary-tree-example.svg)
*图 10：双二叉树在 $N=4, S=16\text{ MB}$ 算例下的完整演进（① Step 0 初始对半切分 $\to$ ② 树 $\mathcal{T}_1$ 并发同步前半块 $A = 8\text{ MB}$ 与 ③ 树 $\mathcal{T}_2$ 并发同步后半块 $B = 8\text{ MB}$ $\to$ ④ 终态本地拼合）与 64 卡集群耗时对比（区域 C）。*

1. **算例一：4 卡（$N=4, S=16\text{ MB}$）双二叉树分块归约与广播手算（对照图 10 区域 A 与区域 B）**：
   - **步骤 0（张量对半切分）**：将每张卡的 $16\text{ MB}$ 输入张量切为前半块 $A_r$（含前 2 个分块，共 $S/2 = 8\text{ MB}$）和后半块 $B_r$（含后 2 个分块，共 $S/2 = 8\text{ MB}$）：
     - `Rank 0`：$A_0 = [1,\ 2]$，$B_0 = [3,\ 4]$
     - `Rank 1`：$A_1 = [10,\ 20]$，$B_1 = [30,\ 40]$
     - `Rank 2`：$A_2 = [100,\ 200]$，$B_2 = [300,\ 400]$
     - `Rank 3`：$A_3 = [1000,\ 2000]$，$B_3 = [3000,\ 4000]$
   - **树 $\mathcal{T}_1$ 并发通道（处理前半块 $A$，偶数 `0, 2` 作内部节点，奇数 `1, 3` 作叶子，对照图 10 区域 A）**：
     - **上行第 1 跳**：两个奇数叶子节点 `Rank 1` 与 `Rank 3` 将各自的 $8\text{ MB}$ 前半块发给父节点 `Rank 2`，`Rank 2` 代入公式 $(14)$ 与自身的前半块相加，算得子树归约和 $u_2^{(A)} = [1110,\ 2220]$（即 $[100, 200] + [10, 20] + [1000, 2000]$）。
     - **上行第 2 跳**：`Rank 2` 将 $u_2^{(A)} = [1110, 2220]$ 发给 $\mathcal{T}_1$ 根节点 `Rank 0`，`Rank 0` 加上自身的 $A_0 = [1, 2]$，算出完整的前半块四卡总和 $y^{(A)} = [1111,\ 2222]$（$8\text{ MB}$）。
     - **下行广播（2 跳）**：`Rank 0` 将 $y^{(A)} = [1111, 2222]$ 下发给 `Rank 2`，`Rank 2` 再分别下发给叶子 `Rank 1` 与 `Rank 3`。
   - **树 $\mathcal{T}_2$ 并发通道（处理后半块 $B$，角色反转：奇数 `3, 1` 作内部节点，偶数 `0, 2` 作叶子，对照图 10 区域 B）**：
     - **上行第 1 跳**：两个偶数叶子节点 `Rank 0` 与 `Rank 2` 将各自的 $8\text{ MB}$ 后半块发给父节点 `Rank 1`，`Rank 1` 与自身的后半块相加，算得子树归约和 $u_1^{(B)} = [333,\ 444]$（即 $[30, 40] + [3, 4] + [300, 400]$）。
     - **上行第 2 跳**：`Rank 1` 将 $u_1^{(B)} = [333, 444]$ 发给 $\mathcal{T}_2$ 根节点 `Rank 3`，`Rank 3` 加上自身的 $B_3 = [3000, 4000]$，算出完整的后半块四卡总和 $y^{(B)} = [3333,\ 4444]$（$8\text{ MB}$）。
     - **下行广播（2 跳）**：`Rank 3` 将 $y^{(B)} = [3333, 4444]$ 下发给 `Rank 1`，`Rank 1` 再分别下发给叶子 `Rank 0` 与 `Rank 2`。
   - **最终拼合**：因为 $\mathcal{T}_1$ 与 $\mathcal{T}_2$ 在物理链路上同时跑，当两棵树的下行广播结束时，全部 $4$ 张卡都同时收齐了前半块 $y^{(A)} = [1111, 2222]$（$8\text{ MB}$）与后半块 $y^{(B)} = [3333, 4444]$（$8\text{ MB}$），在本地显存中直接拼成完整的 $16\text{ MB}$ 结果 $[1111,\ 2222,\ 3333,\ 4444]$。

2. **算例二：64 卡集群（$N=64$）下 Ring 与双二叉树的耗时定量对比（对照图 10 区域 C）**：
   - 设集群规模扩大到 $N = 64$ 张 GPU，跨机单跳延迟 $\alpha_{\text{hop}} = 5\text{ }\mu\text{s}$，单卡跨机网卡单向带宽 $B_{\text{bus}} = 25\text{ GB/s}$，需要执行一次 $S = 1\text{ MB}$（$0.001\text{ GB}$）的中小张量 AllReduce。分别代入 `Ring` 与 `DBTree` 的标准耗时公式：
   - **若采用 Ring 算法**：
     - 串行跳数：$H_{\text{Ring}} = 126$ 跳（由 $2 \times (64 - 1)$ 算得）。
     - 启动延迟项：$T_{\text{lat}} = 0.630\text{ ms}$（由 $126 \times 5\text{ }\mu\text{s} = 630\text{ }\mu\text{s}$ 算得）。
     - 带宽传输项：$T_{\text{bw}} \approx 0.079\text{ ms}$（由 $\frac{126}{64} \times 0.001\text{ GB} / 25\text{ GB/s}$ 算得）。
     - 端到端总耗时：$T_{\text{Ring}} = 0.630\text{ ms} + 0.079\text{ ms} = \mathbf{0.709\text{ ms}}$（延迟项占了总耗时的 $88.9\%$）。
   - **若采用双二叉树算法**：
     - 串行跳数：$H_{\text{DBTree}} = 12$ 跳（由 $2 \times \log_2 64 = 2 \times 6$ 算得，跳数仅为 Ring 的 $1/10.5$）。
     - 启动延迟项：$T_{\text{lat}} = 0.060\text{ ms}$（由 $12 \times 5\text{ }\mu\text{s} = 60\text{ }\mu\text{s}$ 算得）。
     - 带宽传输项：$T_{\text{bw}} = 0.080\text{ ms}$（由 $2 \times 0.001\text{ GB} / 25\text{ GB/s}$ 算得）。
     - 端到端总耗时：$T_{\text{DBTree}} = 0.060\text{ ms} + 0.080\text{ ms} = \mathbf{0.140\text{ ms}}$。
   - 对比可见，<mark>在 64 卡同步 1 MB 张量时，双二叉树（$0.140\text{ ms}$）比 Ring（$0.709\text{ ms}$）快了整整 $5$ 倍</mark>；反之，若在单机 4 卡（$N=4$）上同步数百 MB 的超大张量，此时延迟项可忽略，而 Ring 的单卡流量系数 $2(N-1)/N = 1.5S$ 小于双二叉树的 $2.0S$，Ring 的带宽传输耗时反而比双二叉树省 $25\%$。这正是 NCCL 在小包与大集群下自动选 `Tree`、在单机或大包下自动选 `Ring` 的数学依据。

### 通信协议与延迟带宽边界

**单次集合通信究竟该选 Ring 还是 Tree，以及底层采用哪种握手协议，取决于单步传输块大小与链路启动延迟的比值。**

除了在 Ring 与 Tree 拓扑算法（可通过环境变量 `NCCL_ALGO=Ring,Tree` 控制）之间动态切换外，NCCL 还在底层实现了三种具有不同延迟与有效载荷（Payload）开销比的**传输协议（Protocol，对应 `NCCL_PROTO`）**：

| NCCL 协议名称 | 每次同步的校验粒度 | 有效带宽占峰值比例 | 启动延迟特征 | 适用消息规模与场景边界 |
| :--- | :---: | :---: | :---: | :--- |
| **LL（Low Latency）** | 每 $8\text{ B}$ 附带 $4\text{ B}$ 数据 + $4\text{ B}$ 标志位 | 约 $50\%$（一半带宽用于传标志） | 极低（约 $1\text{ }\mu\text{s}$ 级，寄存器轮询即发） | 极小包（几 KB 至数十 KB），如推理 Decode 阶段 batch=1 的跨卡同步 |
| **LL128** | 每 $128\text{ B}$ 缓存行用 $120\text{ B}$ 存数据 + $8\text{ B}$ 存标志 | 约 $93.75\%$（$120 / 128$） | 低（利用 NVLink 128B 原子写特性） | 中小包（数十 KB 至数 MB），依赖支持 128B 原子事务的硬件链路 |
| **Simple** | 整个大块（数百 KB）传完后仅发一次内存屏障（Fence） | 接近 $100\%$ 硬件极限 | 较高（需等待整块 DMA 落盘与显存屏障） | 大包（数 MB 以上），如训练反向传播的梯度分桶同步与大批量 Prefill |

在工程实践中，NCCL 内置了基于硬件拓扑和消息大小的代价模型（Cost Model）：当张量很小时自动选用 `Tree + LL/LL128` 压低首字节延迟；当张量增长到数 MB 至数百 MB 时自动切换到 `Ring + Simple` 榨干物理链路带宽。除非在特定异构网络下做针对性调优，生产环境中应保持 NCCL 的自动选择策略，避免强行锁死 `NCCL_PROTO=LL` 导致大张量通信带宽腰斩。

## 节点内外物理互联拓扑

本章内容较杂，开始建立基本印象即可，以后做实验之前可以先运行 `nvidia-smi topo -m` 来检查硬件拓扑。

无论是 Ring 的 $2(N-1)$ 步环路，还是双二叉树的对数级分支，最终都要落在服务器主板的铜线走线与机架间的光纤上。如果逻辑环上相邻的两个 Rank 在物理上恰好跨越了慢速总线，整条环路的吞吐就会被这一条最慢的短板卡死。要看懂多卡服务器的真实通信路径，需要按照「**单机主板 PCIe 总线层级 $\to$ 节点内 NVLink/NVSwitch 专用互联 $\to$ 跨节点 RDMA 与 GPUDirect 零拷贝网络 $\to$ `nvidia-smi topo -m` 拓扑矩阵诊断**」的自底向上顺序，先把每一个硬件组件的定义与边界立住。

### 单机主板总线层级与 PCIe 树

**单台多卡服务器的通用通信底座由双路 CPU 的 NUMA 内存域与分级挂载的 PCIe 总线树共同构成，所有未配置专用互连线的设备都必须沿着这棵树寻址与传输数据。**

**（一）服务器主板存储与总线的七个核心硬件概念**

在追踪 GPU 之间的数据流向之前，先把一台标准数据中心多卡服务器主板上的七个基础硬件组件逐一定义清楚：

1. **主机内存（Host RAM / 系统内存）与高带宽显存（High Bandwidth Memory, HBM）**：主机内存是插在主板 CPU 插槽旁边的 DDR4/DDR5 内存条，由 CPU 直接管理，单机容量可达数百 GB 至数 TB，但单路 CPU 的内存带宽通常仅为 $100 \sim 300\text{ GB/s}$。高带宽显存（HBM，消费级显卡则采用 GDDR6/GDDR7）是与 GPU 计算核心封装在同一块基板上的专用显存，单卡显存带宽高达 $1.5 \sim 8.0\text{ TB/s}$，但默认只能由该卡自身的 GPU 线程直接读写。
2. **直接内存访问（Direct Memory Access, DMA）**：集成在 GPU 与网卡内部的专用硬件数据搬运引擎。若没有 DMA，在内存与显存之间搬运数据需要 CPU 核心逐条执行读写指令；有了 DMA 引擎后，CPU 只需下发一条包含「源地址、目的地址、传输字节数」的指令描述符，GPU 或网卡上的 DMA 引擎就能在后台独立完成大块数据的跨总线搬运，全程无需占用 CPU 计算周期。
3. **外围组件互连高速总线（Peripheral Component Interconnect Express, PCIe）**：服务器主板上连接 CPU、GPU 与网卡的标准通用高速串行总线。一条物理 PCIe 插槽由若干条全双工串行通道（Lane，每条通道含独立的发送差分线与接收差分线）并排组成；GPU 与高速网卡通常使用满配的 **16 条通道（记作 `x16`）**。PCIe 协议每升级一代，单通道速率翻一倍，常见代数的 `x16` 单向峰值带宽与双向总带宽（全双工同时收发之和）如下：
   - **`PCIe Gen3 x16`**：单向理论峰值约 $15.8\text{ GB/s}$，双向合计约 $31.5\text{ GB/s}$；
   - **`PCIe Gen4 x16`**：单向理论峰值约 $31.5\text{ GB/s}$，双向合计约 $63.0\text{ GB/s}$；
   - **`PCIe Gen5 x16`**：单向理论峰值约 $63.0\text{ GB/s}$，双向合计约 $126.0\text{ GB/s}$；
   - **`PCIe Gen6 x16`**：单向理论峰值约 $126.0\text{ GB/s}$，双向合计约 $252.0\text{ GB/s}$。
4. **物理 CPU 插槽（Socket）与非一致性内存访问（Non-Uniform Memory Access, NUMA）**：个人电脑主板上只安装 $1$ 颗 CPU，而数据中心多卡服务器需要同时挂载 $4 \sim 8$ 张 GPU 与多张高速网卡，单颗 CPU 引出的 PCIe 通道数不够分配，因此主板上普遍安装 **$2$ 颗独立的物理 CPU 芯片**（记为 `Socket 0` 与 `Socket 1`）。每颗 CPU 直接管理插在自己旁边的那一半内存条（本地内存）和挂在自己名下的那一半 PCIe 设备，各自形成一个独立的硬件亲和域，称为一个 **NUMA 节点（`NUMA Node 0` 与 `NUMA Node 1`）**。所谓「非一致性」，是指 CPU 或 GPU 访问**同一个 NUMA 节点内**的内存与设备时路径最短、延迟最低；一旦跨越节点去访问另一颗 CPU 名下的远端内存或远端 PCIe 设备，延迟就会显著升高、带宽大幅衰减。
5. **跨路互连总线（Intel QPI / UPI 或 AMD Infinity Fabric）**：主板上专门用来连接两颗独立物理 CPU 芯片（即连接 `NUMA Node 0` 与 `NUMA Node 1`）的高速点对点内部总线（早期 Intel 至强架构称为 **QPI**，QuickPath Interconnect；现行 Intel 至强架构称为 **UPI**，Ultra Path Interconnect；AMD EPYC 架构称为 **Infinity Fabric**）。任何在 `NUMA 0` 与 `NUMA 1` 之间跨界流动的数据都必须穿过这座总桥。
6. **PCIe 根复合体（CPU Root Complex）与主机桥（PCIe Host Bridge / Root Port）**：集成在每颗 CPU 芯片内部的 PCIe 总控枢纽，负责将 CPU 核心、内存控制器与外部 PCIe 总线树连接起来。一颗物理 CPU 的根复合体内部通常还划分为多个独立的分支端口，每个分支端口称为一个 **PCIe 主机桥（Host Bridge 或 Root Port）**，各自向下引出一支独立的 PCIe 总线子树。
7. **PCIe 交换芯片（PCIe Switch）**：焊接在服务器主板上的专用 PCIe 通道扩展与硬件交换芯片（ASIC）。它向上通过一条 `x16` 上联通道接入某颗 CPU 的 Host Bridge，向下像树枝分叉一样提供多个 `x16` 下联端口，同时挂载 $2 \sim 4$ 张 GPU 或网卡。挂载在**同一颗 PCIe Switch 芯片下方**的两个设备互相通信时，数据包直接在这颗 PCIe Switch 芯片内部折返，**完全不需要向上进入 CPU 的 Root Complex**。

**（二）PCIe 树上的多卡通信：主机内存中转 vs PCIe P2P 直通**

当两张 GPU 均挂载在主板的 PCIe 层级树上（且没有下文将介绍的 NVLink 专用连线）时，它们之间交换张量有两种截然不同的方式：

- **传统主机内存中转（Host Staging）**：若未开启硬件直通，`GPU 0` 不能直接读写 `GPU 1` 的显存。`GPU 0` 的 DMA 引擎必须先通过 PCIe 总线把数据拷贝到 CPU 的主机内存（Host RAM），再由 `GPU 1` 的 DMA 引擎通过 PCIe 总线从主机内存把数据读入 `GPU 1` 的 HBM 显存，相当于同一份数据在主机内存中落地倒手了一次。
- **基地址寄存器（Base Address Register, BAR）与点对点直接内存访问（Peer-to-Peer DMA, 简称 PCIe P2P）**：为了消除主机内存中转，PCIe 规范允许每个设备（如 GPU）在系统启动时向主板申请一段称为 **BAR 空间（Base Address Register）** 的物理地址映射窗口，将自己的一部分或全部 HBM 显存直接映射到主板的全局物理地址空间中。开启 **PCIe P2P** 后，`GPU 0` 的 DMA 引擎（或 SM 线程）可以直接顺着 PCIe 总线向 `GPU 1` 的 BAR 物理地址写入数据，**全程绕过主机内存（Host RAM）与 CPU 核心**。

即便开启了 PCIe P2P，两张 GPU 在主板 PCIe 树上的相对挂载位置也会造成巨大的真实性能落差（可对照下文图 13 区域 A 上半部的 PCIe 层级树）：
1. **同级 PCIe Switch 下直通（如 `GPU 0` 与 `GPU 1` 同挂在 `PCIe Switch 0` 下）**：两张卡的 P2P 流量直接在 `PCIe Switch 0` 芯片内部完成硬件转发，不占用任何 CPU 总线资源，实测单向带宽可逼近 PCIe Gen4/Gen5 的物理线速上限。
2. **跨 PCIe Switch / 跨 NUMA 节点绕行（如 `GPU 0` 挂在 `NUMA 0` 的 `PCIe Switch 0` 下，而 `GPU 2` 挂在 `NUMA 1` 的 `PCIe Switch 1` 下）**：数据必须先从 `PCIe Switch 0` 上行进入 `CPU 0 Root Complex`，再穿过两颗 CPU 之间的 `QPI / UPI 跨路互连总线` 进入 `CPU 1 Root Complex`，最后下行到 `PCIe Switch 1`。在多路服务器上，<mark>一旦 PCIe P2P 流量被迫穿越 CPU Root Complex 与跨路 UPI 总线，不仅受制于根复合体内部狭小的信用缓存（Credit Buffer）导致有效带宽跌落至同级直连的 $30\% \sim 50\%$</mark>，在许多主板上甚至会被根复合体直接禁止跨路 P2P，被迫退回最慢的主机内存拷贝。

### 节点内专用高速互联：NVLink、NVSwitch 与封装形态

**为了彻底摆脱 PCIe 总线的带宽天花板与跨 NUMA 绕行瓶颈，高端数据中心 GPU 在 PCIe 之外单独开辟了 NVLink 高速串行通道，并通过主板级 NVSwitch 交换芯片将机箱内全部 GPU 连成无阻塞全互联网络。**

**（一）NVLink 总线、NVSwitch 交换芯片与两种 GPU 封装形态**

在阅读硬件拓扑图与选型表前，先厘清四个成对出现的节点内专用互联概念：

1. **NVLink（NVIDIA 高速点对点串行互连总线）**：NVIDIA 在 GPU 核心边缘专门设计的私有高速差分串行通信总线。它完全独立于主板的 PCIe 树，专门用于 GPU 与 GPU 显存之间的高带宽点对点直读直写。一张 GPU 芯片上通常集成了多条（如 $6$ 条、$8$ 条、$12$ 条或 $18$ 条）可并行绑定的 NVLink 通道（在 `nvidia-smi` 中简记为 `NV6`、`NV8`、`NV12`、`NV18`），单卡可用 NVLink 带宽等于开启的通道数乘以单通道速率。
2. **NVSwitch（无阻塞全交叉交换芯片，Non-Blocking Crossbar ASIC）**：如果只靠 GPU 之间的点对点连线，要把单机 $8$ 张 GPU 做到任意两两直连，走线会极其复杂且每对卡只能分到一两根通道。为此，NVIDIA 设计了专门为 NVLink 转发流量的硬件交换芯片 **NVSwitch**（如图 11 所示）。在 8 卡旗舰服务器中，主板底层集成了多颗 NVSwitch 芯片，每张 GPU 的全部 NVLink 通道都统一连入 NVSwitch 背板。由此构成一个**无阻塞全交叉开关矩阵（Non-Blocking Crossbar Fabric）**——机箱内**任意两张 GPU 之间都具备相等的一跳全速直连能力**，无论通信库在上面构造何种顺序的 Ring、Tree 还是 `AllToAll` 全网格并发流，既不会发生内部链路争用，也完全不经过 PCIe 与 CPU。

![NVIDIA NVLink Switch 硬件模组与 NVSwitch 交换芯片实物](/images/distributed-parallel/communication-topology/nvidia-nvlink-chimera.jpg)
*图 11：NVIDIA NVLink Switch 硬件模组实物图。右侧金色发光区域为 4 颗高密度 NVSwitch 交叉交换芯片（ASIC），背板通过高速差分通道连接机箱或机柜内的各张 GPU，提供无阻塞点对点直通交换。来源：[NVIDIA Data Center — NVLink & NVSwitch](https://www.nvidia.com/en-us/data-center/nvlink/)。*

3. **SXM 模组封装（Server PCI Express Module）与 HGX 加速基板**：数据中心旗舰 GPU 的高密度插座式封装形态（如 `SXM4`、`SXM5`）。采用 SXM 封装的 GPU 没有传统显卡侧边的金手指，而是像 CPU 一样垂直扣接在一块集成了 $4 \sim 6$ 颗 NVSwitch 芯片的服务器专用加速底板（称为 **HGX 基板**）上。只有这种 **SXM 模组 + HGX NVSwitch 基板** 的组合，才能在单机 $8$ 张 GPU 之间实现真正的全互联。
4. **PCIe 插卡封装与 NVLink 桥接器（NVLink Bridge）**：与普通独立显卡外形相同的标准双槽插卡形态，直接插在通用服务器主板的 PCIe x16 插槽中。因为通用主板没有集成 NVSwitch 交换芯片，哪怕购买了支持 NVLink 的 PCIe 插卡版高端 GPU，也只能在**相邻两张显卡顶部的金手指接口**上外插一个硬质电路板连接器——称为 **NVLink 桥接器（NVLink Bridge）**，最多只能把物理位置相邻的 **$2$ 张卡**一对一绑定起来。

**（二）主流 GPU 的封装形态与 NVLink 支持规格对照**

在实际采购或排查 GPU 服务器时，最常见的硬件误区是误以为「只要买多张高端 GPU 插在一台机器里，就天然拥有 NVLink 高速互联」。表 2 汇总了主流数据中心与消费级 GPU 的物理封装形态、NVLink 支持方式及物理带宽规格：

| GPU 类别与代表型号 | 物理封装形态 | 是否支持 NVLink | NVLink 代数与物理互连方式 | 最大 NVLink 互通卡数 | 单卡 NVLink 双向带宽（单向峰值） | PCIe 总线规格（双向 / 单向峰值） |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **B200 SXM / GB200** | SXM / 机柜模组 | **支持（全互联）** | NVLink 5.0（18 通道）+ 第 4 代 NVSwitch | 单机 $8$ 卡 / 机柜 $72$ 卡 | **$1800\text{ GB/s}$**（$900\text{ GB/s}$） | PCIe Gen6 x16（$252 / 126\text{ GB/s}$） |
| **H100 SXM5 / H200 SXM** | SXM5 模组 | **支持（全互联）** | NVLink 4.0（18 通道）+ 第 3 代 NVSwitch | 单机 $8$ 卡（支持跨机扩展） | **$900\text{ GB/s}$**（$450\text{ GB/s}$） | PCIe Gen5 x16（$126 / 63\text{ GB/s}$） |
| **H800 SXM5** | SXM5 模组 | **支持（全互联）** | NVLink 4.0（8 通道）+ NVSwitch | 单机 $8$ 卡全互联 | **$400\text{ GB/s}$**（$200\text{ GB/s}$） | PCIe Gen5 x16（$126 / 63\text{ GB/s}$） |
| **A100 SXM4 / A800 SXM4** | SXM4 模组 | **支持（全互联）** | NVLink 3.0（12 / 8 通道）+ 第 2 代 NVSwitch | 单机 $8$ 卡全互联 | **$600 / 400\text{ GB/s}$**（$300 / 200\text{ GB/s}$） | PCIe Gen4 x16（$63 / 31.5\text{ GB/s}$） |
| **V100 SXM2 / SXM3** | SXM2/3 模组 | **支持（全互联）** | NVLink 2.0（6 通道）+ NVSwitch / 网格 | 单机 $8$ 卡 | **$300\text{ GB/s}$**（$150\text{ GB/s}$） | PCIe Gen3 x16（$31.5 / 15.8\text{ GB/s}$） |
| **H100 NVL / H100 PCIe** | PCIe 双槽插卡 | **仅支持双卡桥接** | NVLink 4.0（卡顶外接 3 个 Bridge 桥接器） | **仅限相邻 $2$ 卡**成对互通 | **$600\text{ GB/s}$**（$300\text{ GB/s}$） | PCIe Gen5 x16（$126 / 63\text{ GB/s}$） |
| **A100 PCIe / A800 PCIe** | PCIe 双槽插卡 | **仅支持双卡桥接** | NVLink 3.0（卡顶外接 3 个 Bridge 桥接器） | **仅限相邻 $2$ 卡**成对互通 | **$600 / 400\text{ GB/s}$**（$300 / 200\text{ GB/s}$） | PCIe Gen4 x16（$63 / 31.5\text{ GB/s}$） |
| **L40S / L20 / L4 / A10** | PCIe 插卡 | **不支持（物理移除）** | 无 NVLink 接口，100% 走主板 PCIe 总线 | $0$（完全依赖 PCIe） | — | PCIe Gen4 x16（$63 / 31.5\text{ GB/s}$） |
| **RTX 3090 / 3090 Ti / A6000** | PCIe 插卡 | **仅支持双卡桥接** | Ampere NVLink（卡顶外接 1 个双卡桥接器） | **仅限相邻 $2$ 卡**成对互通 | **$112.5\text{ GB/s}$**（$56.25\text{ GB/s}$） | PCIe Gen4 x16（$63 / 31.5\text{ GB/s}$） |
| **RTX 4090 / 5090 / 6000 Ada** | PCIe 插卡 | **不支持（彻底取消）** | 自 Ada 与 Blackwell 消费级起彻底砍掉 NVLink | $0$（完全依赖 PCIe） | — | PCIe Gen4/Gen5 x16（$63 \sim 126\text{ GB/s}$） |

对照表 2 可以提炼出三条直接决定集群选型与并行切分的硬件铁律：
1. **「买到 A100 / H100」不等于「拥有 8 卡 NVLink 全互联」**：只有 **SXM 模组版**（安装在带有 NVSwitch 芯片的 HGX 基板上）才能实现单机 $8$ 卡任意两两全速直连；而 **PCIe 插卡版 A100 / H100** 没有 NVSwitch 背板，只能靠卡顶外插的桥接器（NVLink Bridge）将相邻的 **$2$ 张卡**绑成一个孤立的二元对（8 卡机箱最多结成 4 对互不连通的双卡孤岛），一旦运行 `TP = 4` 或 `TP = 8`，跨对通信会立刻退回慢速 PCIe 总线。
2. **主流推理卡（L40S / L20）与新一代消费卡（RTX 4090 / 5090）完全没有 NVLink**：自 Ada Lovelace（RTX 40 系、L40S）与 Blackwell 消费级（RTX 50 系）起，芯片层面已彻底移除 NVLink 接口（`RTX 3090` 是最后一代支持双卡 NVLink 桥接的消费级显卡）。在这类纯 PCIe 多卡服务器上，多卡通信速度完全受制于 PCIe Gen4/Gen5 的单向 $31.5 \sim 63\text{ GB/s}$ 上限，主板是否配备专用 PCIe Switch 芯片将直接决定多卡扩展效率。
3. **型号带 `800` 后缀（A800 / H800）仅削减了 NVLink 通道数，计算核心与显存带宽不变**：例如 `H800 SXM5` 的开启通道数从 `H100 SXM5` 的 $18$ 条减为 $8$ 条（即 `NV8`），双向总带宽从 $900\text{ GB/s}$ 降至 $400\text{ GB/s}$。在算术强度高的大批次训练中影响较小，但在通信占比极高的张量并行（TP）或高并发 MoE `AllToAll` 场景下，需要更积极地开启计算-通信重叠以掩盖减半的链路带宽。

### 跨节点高速网络：RDMA 网卡与 GPUDirect 零拷贝路径

**当集合通信跨出单台服务器机箱时，瓶颈从主板总线转移至网卡与网络协议栈，必须依靠 RDMA 硬件协议卸载与 GPUDirect RDMA 显存直通才能跑满百吉比特级光口线速。**

**（一）跨机网络核心概念：从内核协议栈到 RDMA 与 GPUDirect RDMA**

把通信范围从单台机箱内部扩展到多机集群时，依次涉及以下五个网络硬件与协议概念：

1. **纵向扩展域（Scale-Up，节点内互联）与横向扩展域（Scale-Out，节点间互联）**：在集群体系中，单台物理机箱内部的 PCIe 或 NVLink/NVSwitch 高速互联域称为 **Scale-Up 域**（单向带宽在数十至数百 $\text{GB/s}$ 级，专门承载每层都要同步的张量并行 TP）；跨越不同物理机箱的网络互联域称为 **Scale-Out 域**（承载数据并行 DP、流水线并行 PP 与跨机专家并行 EP）。
2. **传统 TCP/IP 内核协议栈与锁页内存中转缓冲区（Pinned Host Memory / Bounce Buffer）**：如果使用普通以太网卡走传统的操作系统内核 TCP/IP 协议栈，网卡既无法直接访问 GPU 显存，也不能直接读取随时会被操作系统换出到磁盘的普通用户态虚拟内存。系统必须先在主机内存（Host RAM）中开辟一块物理地址固定、禁止被操作系统换出的特殊内存区域——称为**锁页内存中转缓冲区（Pinned Host Memory，工程上常称作 Bounce Buffer，跳板缓冲区）**。发送时必须先把 GPU 显存数据拷贝进这块主机内存缓冲区，再由 CPU 内核线程逐层封装 TCP/IP 协议头并驱动网卡发包，带来数十微秒的软件延迟与多次内存拷贝。
3. **远程直接内存访问（Remote Direct Memory Access, RDMA）与 RDMA 智能网卡（HCA / SmartNIC）**：为了彻底绕过操作系统内核与 CPU 协议栈，**RDMA 技术**将网络传输层的打包、校验、流控与重传逻辑全部用硬件电路固化在专用的 **RDMA 网卡芯片**中（在 InfiniBand 体系中称为 **HCA**，Host Channel Adapter，主机通道适配器，如图 12 所示的 NVIDIA ConnectX-7 网卡；在 Linux 系统中这类 Mellanox 第 5 代架构网卡的设备名统一显示为 `mlx5_0`、`mlx5_1` 等）。启用 RDMA 后，应用进程只需向网卡寄存器直接投递一条工作请求，网卡硬件就能通过 DMA 跨越网络直接读写远端服务器的内存，**全程零操作系统内核介入、零 CPU 协议栈拷贝**。

![NVIDIA ConnectX-7 400G InfiniBand / RoCEv2 RDMA 网卡实物](/images/distributed-parallel/communication-topology/nvidia-connectx-7-rdma-nic.jpg)
*图 12：NVIDIA ConnectX-7 400G（NDR InfiniBand / RoCEv2）RDMA 网卡实物图。底部为插接至服务器主板 PCIe 插槽（接入 PCIe Switch）的 PCIe Gen5 x16 金手指，右侧银色芯片为硬件 RDMA 协议卸载 ASIC，中间黑色鳍片为散热器，左侧金属笼为连接跨机光模块的高速 OSFP/QSFP 光口。来源：[NVIDIA Networking — InfiniBand Adapters](https://www.nvidia.com/en-us/networking/infiniband-adapters/)。*

4. **InfiniBand（IB）与融合以太网 RoCEv2（RDMA over Converged Ethernet v2）及线速换算**：在数据中心承载 RDMA 的物理网络主要有两种体制：
   - **InfiniBand（简称 IB）**：专为高性能计算设计的原生无损网络架构，拥有专用的 IB 交换机与基于硬件信用（Credit-Based）的链路层流控，从物理机制上保证绝不因缓冲区溢出而丢包，延迟最低。
   - **RoCEv2（RDMA over Converged Ethernet v2）**：将 RDMA 数据包封装在标准 UDP/IP 以太网帧中、运行在数据中心以太网交换机上的技术（需配合交换机开启 PFC 优先级流控与 ECN 显式拥塞通知以构建无损以太网环境）。
   - **网络比特线速（$\text{Gbps}$）与字节带宽（$\text{GB/s}$）换算**：网卡与光模块的标称速率以**每秒吉比特**（$\text{Gbps}$，Gigabits per second）为单位，而张量体积与总线带宽以**字节**（$\text{Byte}$，$1\text{ Byte} = 8\text{ bits}$）为单位。因此将网卡标称的 $\text{Gbps}$ 除以 $8$，即可得到单张网卡的单向理论字节带宽：
     - `100 Gbps` 网卡 $= 100 \div 8 = 12.5\text{ GB/s}$ 单向峰值；
     - `200 Gbps` 网卡（如 HDR IB / 200G RoCE）$= 200 \div 8 = 25.0\text{ GB/s}$ 单向峰值；
     - `400 Gbps` 网卡（如 NDR IB / 400G RoCE）$= 400 \div 8 = 50.0\text{ GB/s}$ 单向峰值。
5. **GPUDirect RDMA（简称 GDR）**：如果仅仅安装了 RDMA 网卡，网卡的 DMA 引擎也只能直接读写本机的**主机内存（Host RAM）**，依然看不见 **GPU 的 HBM 显存**。**GPUDirect RDMA（GDR）** 是将前文介绍的「**节点内 PCIe P2P BAR 显存地址映射**」与「**跨节点 RDMA 硬件卸载**」合二为一的关键技术（在 Linux 下通过加载 `nvidia-peermem` 内核模块实现）：它将本地 GPU 的 HBM 显存 BAR 物理地址直接注册到同节点 RDMA 网卡的地址翻译表中，让 RDMA 网卡能够顺着 PCIe Switch 直接从本地 GPU 显存读取张量并发往光纤网络，远端 RDMA 网卡收到后再顺着远端 PCIe Switch 直接写入远端 GPU 的 HBM 显存。

**（二）节点内与跨节点完整通信路径对比（对照图 13）**

将前两节的节点内拓扑（PCIe 树 vs NVSwitch）与本节的跨节点路径（主机内存中转 vs GPUDirect RDMA）汇总在一张架构图中，即可看清图 13 区域 A 与区域 B 的四条核心数据路径：

![节点内互联拓扑与跨机通信路径对比](/images/distributed-parallel/communication-topology/hardware-topology-and-gdr.svg)
*图 13：节点内 PCIe 层级树与 NVSwitch 全互联架构对比（区域 A），以及跨节点通信中未开启与开启 GPUDirect RDMA 的数据流经路径对比（区域 B）。*

对照图 13 右侧的区域 B，重点对比跨机通信在未开启与开启 GPUDirect RDMA 时的路径差异：
1. **未启用 GPUDirect RDMA（图 13 区域 B 上半部，红色主机内存中转路径）**：当未加载 `nvidia-peermem` 驱动，或 GPU 与 RDMA 网卡之间跨越了 CPU Root Complex 导致 PCIe P2P 无法直通时，发送端 GPU 必须先走一次 PCIe 总线把张量拷入 CPU 主机内存的锁页缓冲区（Host Bounce Buffer），再由本地 RDMA 网卡走第二次 PCIe 总线从主机内存把数据读走发往跨机网络；接收端同样要在主机内存落地中转一次。**同一份数据在发送机和接收机各穿越了两次 PCIe 总线与一次主机内存控制器**，有效跨机带宽被 PCIe 往返死死卡住。
2. **启用 GPUDirect RDMA（图 13 区域 B 下半部，青色零拷贝直通路径）**：当 GPU 与 RDMA 网卡挂载在**同一颗 PCIe Switch 芯片下**且开启 GDR 时，数据直接沿 `Node 0 GPU HBM 显存 -> 同级 PCIe Switch -> 本地 RDMA 网卡 -> 跨机光纤 -> 远端 RDMA 网卡 -> 远端同级 PCIe Switch -> Node 1 GPU HBM 显存` 一步直达，**全程零主机内存拷贝（Zero-Copy）、零 CPU 干预、单端仅穿越一次 PCIe Switch**，能够将 $200\text{ Gbps} / 400\text{ Gbps}$ 网卡的物理线速跑满至 $90\%$ 以上。

### 拓扑诊断实践：解读 nvidia-smi topo -m

**掌握前文定义的全部主板与网络组件后，只需在 Linux 终端执行 `nvidia-smi topo -m`，就能根据设备距离代号与 CPU/NUMA 亲和性列直接还原出整台服务器的物理接线图。**

**（一）六级设备拓扑距离代号与 GDR 降级边界**

在终端执行 `nvidia-smi topo -m` 时，NVIDIA 驱动会探测主板上所有 GPU 与 RDMA 网卡（标记为 `mlx5_*`）之间的物理走线，并用以下 **6 个标准距离代号**（按通信性能从快到慢排序）填充交叉矩阵：

| 拓扑矩阵代号 | 英文全称与对应主板物理路径（对照前文定义） | 是否进入 CPU Root Complex | PCIe P2P 与 GPUDirect RDMA 表现 | 并行切分与网卡绑定决策 |
| :---: | :--- | :---: | :--- | :--- |
| **`NV#`** | 通过 `#` 条 **NVLink** 通道（或经 **NVSwitch**）直接互连 | **否**（完全旁路 PCIe 与 CPU） | 原生全速显存直通，延迟最低、带宽最高 | 优先承载张量并行（TP）与节点内高频 `AllToAll` |
| **`PIX`** | **Single PCIe Bridge**：穿过**最多 1 颗 PCIe Switch** 芯片（同处最小子树） | **否**（在 PCIe Switch 内折返） | 最佳 PCIe P2P，**GPUDirect RDMA 满速零拷贝的标准前提** | 将每张 GPU 与距离为 `PIX` 的那张 RDMA 网卡配对绑定 |
| **`PXB`** | **Multiple PCIe Bridges**：穿过**多颗级联的 PCIe Switch**，但未进 CPU | **否**（仍在外部 PCIe 树内） | 支持 PCIe P2P 与 GPUDirect RDMA，跳数略增 | 可承载无 NVLink 机型上的同子树多卡或网卡直通 |
| **`PHB`** | **PCIe Host Bridge**：位于同一颗 CPU（同一 **NUMA 节点**）的**同一个 Host Bridge** 下 | **是**（需进出该 CPU 的主机桥） | P2P 带宽显著下滑，**GDR 默认在此边界开始降级或关闭** | 避免在此路径上布置高频 TP 或跨桥网卡直读 |
| **`NODE`** | **Within NUMA Node**：位于同一颗 CPU（同一 **NUMA 节点**）内，但跨越**不同 Host Bridge** | **是**（需在 CPU 根复合体内跨桥） | 受 CPU Root Complex 内部带宽限制，GDR 默认关闭（退回主机内存） | 仅适合同 NUMA 节点内的主机内存共享通信 |
| **`SYS`** | **Across NUMA Nodes**：跨越不同 NUMA 节点，需穿过双路 CPU 间的 **QPI / UPI 跨路总线** | **是（且跨两颗物理 CPU 插槽）** | 全场最慢路径，GDR 与 P2P 退化为跨 NUMA 主机内存拷贝 | 必须通过 NVLink 或拓扑感知路由绕开该边 |

请特别注意表格中间的分水岭——**「是否进入 CPU Root Complex」**：
- 只要 GPU 与 RDMA 网卡之间的拓扑距离是 **`PIX` 或 `PXB`**（不进入 CPU Root Complex），网卡就能顺着 PCIe Switch 满速执行 **GPUDirect RDMA** 零拷贝直读显存；
- 一旦 GPU 与 RDMA 网卡之间的距离变成了 **`PHB`、`NODE` 或 `SYS`**（必须进入 CPU Root Complex 甚至跨过 UPI 总线），由于 CPU 根复合体对 PCIe P2P 跨桥读取的信用窗口极小，强行直读显存反而比主机内存中转更慢。因此 NCCL 的环境变量 `NCCL_NET_GDR_LEVEL` 默认设定在 `PXB`（部分平台为 `PHB`）：**当检测到 GPU 与网卡的距离劣于该阈值（如 `NODE` 或 `SYS`）时，NCCL 会自动关闭 GPUDirect RDMA，退回到图 13 区域 B 上半部的红色主机内存中转路径**！

**（二）双路服务器 `nvidia-smi topo -m` 实测矩阵与主板接线还原**

下面以一台真实双路 Intel Xeon 服务器（搭载 $2$ 张支持 8 通道 NVLink 的数据中心 GPU 与 $2$ 张 Mellanox ConnectX `mlx5` 高速 RDMA 网卡）的 `nvidia-smi topo -m` 实测输出为例，手把手演示如何从终端文本还原出整张主板的物理接线图：

```bash
# 查看当前宿主机所有 GPU、RDMA 网卡 (NIC) 与 CPU NUMA 节点的物理连接拓扑矩阵
nvidia-smi topo -m
```

```text
# nvidia-smi topo -m 实测完整矩阵
        GPU0    GPU1    NIC0    NIC1    CPU Affinity    NUMA Affinity   GPU NUMA ID
GPU0     X      NV8     SYS     SYS     0-35,72-107     0               N/A
GPU1    NV8      X      NODE    NODE    36-71,108-143   1               N/A
NIC0    SYS     NODE     X      PIX
NIC1    SYS     NODE    PIX      X

NIC Legend:
  NIC0: mlx5_0
  NIC1: mlx5_1
```

按照前文定义的主板组件，根据上方 $4 \times 4$ 矩阵与右侧三列亲和性读数，可以一比一还原出图 14 所示的宿主机主板物理连接结构：

![从 nvidia-smi topo -m 实测矩阵还原双路服务器主板物理拓扑](/images/distributed-parallel/communication-topology/numa-pcie-nvlink-topo.svg)
*图 14：根据 `nvidia-smi topo -m` 实测矩阵还原的双路服务器主板物理拓扑图（左侧 `NUMA Node 0` 挂载 `GPU0`，右侧 `NUMA Node 1` 挂载 `GPU1` 与同一 `PCIe Switch` 下的 `NIC0/NIC1`，底部两张 GPU 通过 `NV8` 直连）。*

对照图 14 与上方终端输出，对矩阵中的**每一个连接代号与右侧三列亲和性指标**逐项拆解：

1. **右侧前两列（`NUMA Affinity` 与 `CPU Affinity`）——定位设备挂在哪颗物理 CPU 名下**：
   - **`NUMA Affinity`（NUMA 节点归属：`0` vs `1`）**：第一行 `GPU0` 的 `NUMA Affinity = 0`，说明 `GPU0` 的 PCIe 上联通道接在左边**第 0 颗物理 CPU**（`CPU Socket 0 / NUMA Node 0`）上；第二行 `GPU1` 的 `NUMA Affinity = 1`，说明 `GPU1` 的 PCIe 上联通道接在右边**第 1 颗物理 CPU**（`CPU Socket 1 / NUMA Node 1`）上。
   - **`CPU Affinity`（本地 CPU 逻辑核亲和列表：`0-35,72-107` vs `36-71,108-143`）**：该列给出与对应 GPU 处于**同一颗物理 CPU 芯片（同一 NUMA 节点）上的操作系统逻辑 CPU 核心编号**。为什么每张卡的亲和核心编号会断成前后两段？把服务器 CPU 的三层硬件架构摊开即可算清：
     1. **第 1 层（物理 CPU 插槽数 Socket）**：主板上共安装 $2$ 颗物理 CPU 芯片（对应 `NUMA 0` 与 `NUMA 1`）；
     2. **第 2 层（单颗 CPU 物理核心数 Physical Core）**：每 $1$ 颗 CPU 芯片内部集成 $36$ 个物理核心（两颗芯片共 $2 \times 36 = 72$ 个物理核心）；
     3. **第 3 层（超线程逻辑核数 Logical Thread）**：开启 CPU **超线程**（Hyper-Threading）后，每个物理核心对外虚拟成 $2$ 个逻辑执行线程，因此 Linux 操作系统看到的总逻辑核数为 $2 \times 36 \times 2 = 144$ 个（编号 `0 ~ 143`）；
     4. **Linux 内核的两段式编号规则**：Linux 按照「先依次排完所有 CPU 插槽的物理主线程（`0 ~ 71`），再依次排所有 CPU 插槽的超线程兄弟核（`72 ~ 143`）」的顺序编号——因此 `0-35`（第 0 颗 CPU 的 36 个主核）加上 `72-107`（第 0 颗 CPU 的 36 个超线程核）共 $72$ 个逻辑核全部属于左边的 `CPU Socket 0`（对应 `GPU0`）；`36-71` 加上 `108-143` 共 $72$ 个逻辑核全部属于右边的 `CPU Socket 1`（对应 `GPU1`）。启动分布式训练或推理进程时，将驱动 `GPU0` 的进程绑定在 `0-35` 号 CPU 核心上，能彻底避免跨 NUMA 发射 CUDA 内核与拷贝内存的延迟。
   - **`GPU NUMA ID`（为何显示 `N/A`）**：在常规 x86 主板上，GPU 的 HBM 显存由 NVIDIA 驱动独立管理，未挂载为 Linux 内核页表直接管理的系统内存 NUMA 节点，因此恒显示为 `N/A`（仅在 Grace Hopper / Grace Blackwell 等通过 NVLink-C2C 将 CPU 与 GPU 显存统一编址的架构上才会显示具体整数编号）。

2. **左侧 $4 \times 4$ 交叉矩阵中的 5 种距离代号——还原每一条物理通路的带宽与隐患**：
   - **`X`（Self，设备自身）**：矩阵主对角线位置（如 `GPU0` 对 `GPU0`），代表设备自身。
   - **`NV8`（8 条第三代 NVLink 直连，节点内最快通道）**：`GPU0` 与 `GPU1` 的交叉格为 `NV8`（对应图 14 底部绿色粗通道）。虽然 `GPU0` 和 `GPU1` 在 PCIe 树上分别挂在左右两颗不同的 CPU 上，但它们底部通过 **$8$ 条第三代 NVLink 专用通道**直接互连！单条 NVLink 3.0 提供双向 $50\text{ GB/s}$（单向 $25\text{ GB/s}$）带宽，`NV8` 合计提供**单向 $200\text{ GB/s}$、双向 $400\text{ GB/s}$** 的高速显存直通能力。正常情况下，`GPU0` 与 `GPU1` 之间的张量并行（TP）通信 $100\%$ 走底部的 `NV8` 绿色通道，完全绕开顶部的 PCIe 与双路 CPU。
   - **`PIX`（同一颗 PCIe Switch 下，最短 PCIe 路径）**：底部 `NIC Legend` 标明 `NIC0` 与 `NIC1` 分别是 `mlx5_0` 与 `mlx5_1` 两张 RDMA 网卡。矩阵中 `NIC0` 与 `NIC1` 的交叉格为 `PIX`（对应图 14 右下角青色框），说明这两张 RDMA 网卡插在**同一颗 PCIe Switch 交换芯片**下方。
   - **`NODE`（同颗 CPU 内部跨 Host Bridge 转接）**：`GPU1` 与 `NIC0`、`NIC1` 的交叉格均为 `NODE`（对应图 14 右侧 `CPU Socket 1` 内部的 `Root Port A` 与 `Root Port B`）。这揭示了一个重要的主板接线事实：在这台服务器上，两张网卡挂载在右边的 `CPU Socket 1（NUMA 1）` 名下，但与同样挂在 `CPU Socket 1` 名下的 `GPU1` **不在同一颗 PCIe Switch 下**，而是分属 `CPU 1` 内部两个不同的 PCIe Host Bridge！因此 `GPU1` 访问这两张网卡必须在 `CPU 1` 的根复合体内部跨桥转接一次。
   - **`SYS`（跨 CPU 插槽绕行 UPI 总线，全场最慢路径）**：`GPU0` 与 `NIC0`、`NIC1` 的交叉格均为 `SYS`！因为 `GPU0` 挂在左边的 `CPU 0（NUMA 0）` 上，而两张 RDMA 网卡全部插在右边的 `CPU 1（NUMA 1）` 上。任何标为 `SYS` 的通信都必须穿越 `PCIe -> CPU 0 Root Complex -> Intel UPI 跨路总线 -> CPU 1 Root Complex -> PCIe`（图 14 中间红色斜线框）。**这也解释了为什么在这台机器上不能轻易设置 `NCCL_P2P_DISABLE=1` 禁用 NVLink**：一旦禁用了底部的 `NV8` 直连，`GPU0` 与 `GPU1` 之间的通信就会被迫退回顶部这条跨越两颗 CPU 与 UPI 总线的 `SYS` 路径，带宽从单向 $200\text{ GB/s}$ 暴跌至十余 $\text{GB/s}$！同理，在多机通信时，NCCL 的拓扑感知路由会自动让 `GPU0` 先通过底部的 `NV8` 高速通道把数据交给 `NUMA 1` 上的 `GPU1`（或本地内存），再由 `NUMA 1` 上的网卡发出，从而巧妙绕开 `GPU0 -> NIC0` 的 `SYS` 跨路瓶颈。

## 集合通信性能建模与带宽核算

在集群上跑通分布式任务或使用 [`nccl-tests`](https://github.com/NVIDIA/nccl-tests) 对多卡机器做基准体检时，终端会打印出通信耗时以及两列截然不同的带宽数字：`algbw` 与 `busbw`。结合前文算出的各原语单卡通信量公式，可以将这两个带宽指标与延迟-带宽成本模型严密闭合。

### 通信延迟与带宽成本模型

**任何一次集合通信的总耗时都由与数据量无关的固定握手启动延迟项（$\alpha$ 项）和随单卡实际物理通信量线性增长的带宽传输项（$\beta$ 项）共同决定。**

在分布式系统性能分析通用的 [Hockney $\alpha\text{-}\beta$ 通信成本模型](https://jax-ml.github.io/scaling-book/communications/) 中，为了定量计算一次集合通信的耗时，先明确定义模型中的六个核心物理量：

- **$N$（通信组卡数）**：参与本次集合通信的 GPU 进程总数（即通信组的 `World Size`）；
- **$S$（单卡逻辑张量体积）**：单张 GPU 参与本次集合通信的完整逻辑张量字节大小（单位为 $\text{Bytes}$，工程核算常写作 $\text{MB}$ 或 $\text{GB}$；对于 `AllReduce`、`ReduceScatter`、`Broadcast`、`Reduce`、`AllToAll` 为完整输入/输出张量体积 $S$，对于 `AllGather` 为收集拼接后的完整输出张量体积 $S$）；
- **$H(N)$（串行通信跳数）**：所选拓扑算法完成该次集合通信必须串行经历的跨卡步进总数（例如 $N$ 卡 Ring AllReduce 需经历 $H(N) = 2(N - 1)$ 跳，双二叉树需经历 $H(N) = 2\log_2 N$ 跳）；
- **$V_{\text{send}}(S, N)$（单卡实际物理通信量）**：单张 GPU 在该次集合通信的全过程中，实际通过物理链路发出的总字节数（由前文各原语推导可知，Ring AllReduce 下为 $2\frac{N-1}{N}S$，`AllGather` / `ReduceScatter` / `AllToAll` 下为 $\frac{N-1}{N}S$）；
- **$\alpha_{\text{hop}}$（单跳固定启动延迟，对应 $\alpha$ 项）**：每发生一次跨卡跳步所需的固定启动与同步耗时（单位为 $\text{s}$ 或 $\mu\text{s}$，包含 CUDA 内核发射、链路握手屏障与交换机转发的固有延迟，大小与张量体积 $S$ 无关）；
- **$B_{\text{bus}}$ 与 $\beta$（物理链路单向带宽与单字节传输耗时，对应 $\beta$ 项）**：$B_{\text{bus}}$ 为单张 GPU 物理通信端口的可用单向带宽（单位为 $\text{GB/s}$），其倒数 $\beta = 1 / B_{\text{bus}}$ 代表每在物理链路上搬运 $1$ 字节数据所需的时间。

由上述六个基本量，完成一次集合通信的端到端理论总耗时 $t(S, N)$ 等于「总串行跳数 $\times$ 单跳固定延迟」加上「单卡实际物理通信量 $\div$ 物理链路单向带宽」：

$$t(S, N) = \underbrace{H(N) \cdot \alpha_{\text{hop}}}_{\text{总启动延迟 } T_{\text{lat}}\text{（}\alpha\text{ 项）}} + \underbrace{\frac{V_{\text{send}}(S, N)}{B_{\text{bus}}}}_{\text{有效传输耗时 } T_{\text{bw}}\text{（}\beta\text{ 项）}} \tag{15}$$

将前文推导的 $N$ 卡 Ring AllReduce 参数——串行跳数 $H(N) = 2(N - 1)$ 与单卡实际物理发送量 $V_{\text{send}}(S, N) = 2 \frac{N-1}{N} S$ 代入公式 $(15)$，即可得到 $N$ 卡同步体积为 $S$ 的张量时的 Ring AllReduce 完整耗时方程：

$$t_{\text{Ring-AllReduce}}(S, N) = 2(N - 1)\alpha_{\text{hop}} + \frac{2(N - 1)}{N} \cdot \frac{S}{B_{\text{bus}}} \tag{16}$$

公式 $(16)$ 揭示了集合通信在不同张量体积 $S$ 下的两极表现：
- **当张量体积 $S$ 极小时（如几 KB，$T_{\text{bw}} \ll T_{\text{lat}}$）**：耗时完全由第一项启动延迟 $2(N-1)\alpha_{\text{hop}}$ 主导（若切换为双二叉树则由 $2\log_2(N)\alpha_{\text{hop}}$ 主导）。此时哪怕把物理总线带宽 $B_{\text{bus}}$ 翻十倍，总耗时也几乎不会缩短。
- **当张量体积 $S$ 极大时（如数十 MB 以上，$T_{\text{bw}} \gg T_{\text{lat}}$）**：固定延迟项可以忽略，耗时由第二项带宽传输时间主导，此时物理链路带宽 $B_{\text{bus}}$ 与单卡通信量系数 $2(N-1)/N$ 直接决定了吞吐上限。

### 算法带宽与总线带宽换算机制

**算法带宽（`algbw`）只衡量业务张量除以耗时的表面速率，而总线带宽（`busbw`）通过直接用单卡实际物理通信量 $V_{\text{send}}$ 除以耗时，还原了单张 GPU 物理链路的真实吞吐。**

在 [NVIDIA `nccl-tests` 官方性能规范（`doc/PERFORMANCE.md`）](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) 中，这两个带宽口径的换算正是基于前文各原语的单卡通信量公式：

1. **算法带宽（Algorithm Bandwidth, `algbw`）**：从上层应用视角出发，调用一次原语完成了逻辑体积为 $S$ 的张量同步、实测耗时为 $t$，则算法带宽直接定义为 $\text{algbw} = S / t$。
2. **总线带宽（Bus Bandwidth, `busbw`）**：从底层硬件链路视角出发，衡量**每张 GPU 的物理通信端口在时间 $t$ 内平均每秒实际搬运了多少字节的数据**，即 $\text{busbw} = V_{\text{send}} / t$。将前文算出的各原语单卡通信量 $V_{\text{send}}$ 代入，即可一步推导出 `busbw` 与 `algbw` 的换算关系（以 `AllReduce` 为例）：

$$
\begin{aligned}
\text{busbw}_{\text{AllReduce}} &= \frac{V_{\text{send}}(\text{AllReduce})}{t} &&\text{（单卡实际发出量除以耗时）} \\
&= \frac{S}{t} \cdot \frac{2(N - 1)}{N} &&\text{（代入 V\_send = 2(N-1)/N × S）} \\
&= \text{algbw} \cdot \frac{2(N - 1)}{N} &&\text{（用 algbw 替换 S/t）}
\end{aligned}
$$

为什么要引入 `busbw`？因为对于 `AllReduce` 而言，哪怕底层物理链路的真实速率 $B_{\text{bus}}$ 保持恒定不变，随着参与卡数 $N$ 从 $2$ 张增加到 $8$ 张，每张卡为了完成一次 $S$ 字节的归约，实际必须在总线上搬运 $\frac{2(N-1)}{N} S$ 的数据（$N=2$ 时搬运 $1.0 S$，$N=4$ 时搬运 $1.5 S$，$N=8$ 时搬运 $1.75 S$）。如果只看表面速率 `algbw = S / t`，<mark>8 卡时的 `algbw` 天然只有物理链路带宽的 $4/7 \approx 57.1\%$；只有换算成 `busbw`，才能消除卡数 $N$ 的干扰，直接与硬件标称的 NVLink、PCIe 或 RDMA 网卡峰值带宽对账</mark>。

将 `nccl-tests` 官方定义的全部集合通信原语的 `algbw` 与 `busbw` 折算系数，以及在贯穿示例（$N=4, S=16\text{ MB}$，假设实测耗时 $t = 0.20\text{ ms}$）下的核算数值整理为表 2：

| 集合通信原语 | 基础数据量 $S$ 的取值口径 | 单卡瓶颈物理流量 $V$ | `busbw` 折算系数（$\text{busbw} / \text{algbw}$） | $N=4$ 时的折算倍率 | $S=16\text{ MB}, t=0.20\text{ ms}$ 时的 `algbw` | 对应真实物理链路吞吐 `busbw` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Broadcast** | 根节点广播张量体积 $S$ | $S = 16\text{ MB}$ | $1$ | $1.00\times$ | $80.0\text{ GB/s}$ | **$80.0\text{ GB/s}$** |
| **Reduce** | 每卡输入张量体积 $S$ | $S = 16\text{ MB}$ | $1$ | $1.00\times$ | $80.0\text{ GB/s}$ | **$80.0\text{ GB/s}$** |
| **AllGather** | 每卡完整输出体积 $S$（输入为 $S/N$） | $\frac{N-1}{N}S = 12\text{ MB}$ | $\displaystyle \frac{N - 1}{N}$ | $0.75\times$ | $80.0\text{ GB/s}$ | **$60.0\text{ GB/s}$** |
| **ReduceScatter** | 每卡完整输入体积 $S$（输出为 $S/N$） | $\frac{N-1}{N}S = 12\text{ MB}$ | $\displaystyle \frac{N - 1}{N}$ | $0.75\times$ | $80.0\text{ GB/s}$ | **$60.0\text{ GB/s}$** |
| **AllReduce** | 每卡完整输入/输出体积 $S$ | $2\frac{N-1}{N}S = 24\text{ MB}$ | $\displaystyle \frac{2(N - 1)}{N}$ | $1.50\times$ | $80.0\text{ GB/s}$ | **$120.0\text{ GB/s}$** |
| **AllToAll** | 每卡完整输入/输出总体积 $S$ | $\frac{N-1}{N}S = 12\text{ MB}$ | $\displaystyle \frac{N - 1}{N}$ | $0.75\times$ | $80.0\text{ GB/s}$ | **$60.0\text{ GB/s}$** |

::: tip 带宽对账时的单向与双向口径提醒
硬件厂商宣传页上的 NVLink 或 PCIe 带宽通常标为**双向总带宽（Bidirectional Bandwidth）**，例如 PCIe Gen4 x16 双向约 $63\text{ GB/s}$、某代 NVLink 双向 $600\text{ GB/s}$ 或 $900\text{ GB/s}$。但在全双工集合通信的每一步中，每张 GPU 都在**同时发送数据并接收数据**，而 `busbw` 公式只统计了单向发出（或单向接收）的数据量 $V_{\text{send}}$。因此，**拿 `busbw` 与硬件理论峰值对账时，必须对标硬件的单向峰值带宽（Unidirectional Bandwidth，即双向标称值的一半，或单张 RDMA 网卡的单向线速）**。
:::

::: details 点击展开：4 卡贯穿示例（S = 16 MB）在不同物理拓扑下的耗时与带宽完整核算
以贯穿全文的 $N = 4$ 张 GPU、对 $S = 16\text{ MB}$（在十进制带宽口径下记为 $0.016\text{ GB}$）张量执行一次 Ring AllReduce 为例，对比三种典型物理互联下的理论耗时与带宽读数：

1. **计算单卡实际物理发送体积 $V_{\text{send}}$**：

$$
\begin{aligned}
V_{\text{send}} &= \frac{2(N - 1)}{N} \cdot S &&\text{（代入 AllReduce 流量式）} \\
&= \frac{2 \times (4 - 1)}{4} \times 16\text{ MB} &&\text{（代入 N=4, S=16 MB）} \\
&= 1.5 \times 16\text{ MB} &&\text{（化简系数 6/4 = 1.5）} \\
&= 24\text{ MB} &&\text{（单卡实际发出 24 MB）}
\end{aligned}
$$

2. **场景一：节点内 NVSwitch 全互联（假设单卡单向有效总线带宽 $B_{\text{bus}} = 300\text{ GB/s}$，单跳延迟 $\alpha_{\text{hop}} = 1.5\text{ }\mu\text{s}$）**：
   - 总启动延迟（共 $6$ 跳）：$T_{\text{lat}} = 6 \times 1.5\text{ }\mu\text{s} = 0.009\text{ ms}$。
   - 带宽传输耗时：$T_{\text{bw}} = 0.024\text{ GB} / (300\text{ GB/s}) = 0.080\text{ ms}$。
   - 端到端总耗时：$t_1 = 0.009\text{ ms} + 0.080\text{ ms} = 0.089\text{ ms}$。
   - 此时测得的算法带宽与总线带宽分别为：

$$
\begin{aligned}
\text{algbw}_1 &= \frac{0.016\text{ GB}}{0.089 \times 10^{-3}\text{ s}} &&\text{（逻辑体积除以总耗时）} \\
&\approx 179.8\text{ GB/s} &&\text{（保留一位小数）} \\
\text{busbw}_1 &= 1.5 \times \text{algbw}_1 &&\text{（乘以 4 卡折算系数 1.5）} \\
&\approx 269.7\text{ GB/s} &&\text{（达单向 300 GB/s 的 89.9\%）}
\end{aligned}
$$

3. **场景二：节点内同级 PCIe Gen4 x16 P2P（假设单向有效带宽 $B_{\text{bus}} = 24\text{ GB/s}$，单跳延迟 $\alpha_{\text{hop}} = 3.0\text{ }\mu\text{s}$）**：
   - 总启动延迟：$T_{\text{lat}} = 6 \times 3.0\text{ }\mu\text{s} = 0.018\text{ ms}$。
   - 带宽传输耗时：$T_{\text{bw}} = 0.024\text{ GB} / (24\text{ GB/s}) = 1.000\text{ ms}$。
   - 端到端总耗时：$t_2 = 0.018\text{ ms} + 1.000\text{ ms} = 1.018\text{ ms}$（比 NVSwitch 慢了 $11.4$ 倍），对应 $\text{algbw}_2 \approx 15.7\text{ GB/s}$，$\text{busbw}_2 \approx 23.6\text{ GB/s}$。

4. **场景三：跨 4 台机器走 $100\text{ Gbps}$ RDMA 网卡（单向有效带宽 $B_{\text{bus}} = 11.5\text{ GB/s}$，单跳延迟 $\alpha_{\text{hop}} = 5.0\text{ }\mu\text{s}$）**：
   - 总启动延迟：$T_{\text{lat}} = 6 \times 5.0\text{ }\mu\text{s} = 0.030\text{ ms}$。
   - 带宽传输耗时：$T_{\text{bw}} \approx 2.087\text{ ms}$（由 $0.024\text{ GB} / 11.5\text{ GB/s}$ 算得）。
   - 端到端总耗时：$t_3 \approx 2.117\text{ ms}$，对应 $\text{algbw}_3 \approx 7.56\text{ GB/s}$，$\text{busbw}_3 \approx 11.34\text{ GB/s}$。
:::

由公式 $(15)$ 的 $\alpha\text{-}\beta$ 成本模型还可以直接推导出一条衡量物理链路是否被充分利用的特征尺度——**半峰值拐点消息体积 $S_{1/2}$**（即实际达到峰值总线带宽一半时所需的张量大小 $S$，对应启动延迟与传输耗时相等 $T_{\text{lat}} = T_{\text{bw}}$ 的平衡点，以 $N$ 卡 Ring AllReduce 为例）：

$$S_{1/2} = N \cdot \alpha_{\text{hop}} \cdot B_{\text{bus}} \tag{17}$$

公式 $(17)$ 说明：**物理链路的峰值带宽 $B_{\text{bus}}$ 越高、参与卡数 $N$ 越多，想要跑满这条链路一半带宽所需的单次通信张量体积 $S_{1/2}$ 就越大**（例如在 $B_{\text{bus}} = 300\text{ GB/s}, \alpha_{\text{hop}} = 2\text{ }\mu\text{s}, N = 8$ 卡时，$S_{1/2} = 4.8\text{ MB}$）。这正是分布式系统通信优化的三大落脚点：
1. **梯度分桶（Gradient Bucketing）消除小包延迟**：在数据并行（DDP / ZeRO / FSDP）反向传播时，框架不会每算完一个几十 KB 的小参数就立刻发起通信，而是开辟默认 $25\text{ MB}$ 的连续分桶缓冲区（Bucket），凑齐大包使 $S \gg S_{1/2}$ 后再一次性发射 `AllReduce` 或 `ReduceScatter`。
2. **双流并发与计算-通信重叠（Communication-Computation Overlap）**：将 NCCL 通信内核发射到独立于主流计算（GEMM 矩阵乘）的专用 CUDA 通信流中，使第 $l$ 层梯度的跨卡传输与第 $l-1$ 层的反向矩阵乘在硬件上同时执行，用计算耗时掩盖通信耗时。
3. **推理 Decode 阶段的低延迟硬约束**：大模型在线推理在自回归解码（Decode）阶段每次只生成 $1$ 个词元，层内张量并行（TP）单次 `AllReduce` 的激活张量往往只有几十 KB 到几百 KB（远小于 $S_{1/2}$），完全处于延迟主导区（Latency-Bound）。这也是推理阶段张量并行极少跨出单机 NVLink 边界的根本原因。

## 小结

通信原语与硬件拓扑构成了所有分布式并行策略的物理底座，核心逻辑可收束为以下四条系统因果链：

1. **双层身份与正交分组划定协同边界**：单进程单卡模式下，每个进程依靠 `local_rank` 绑定本机物理 GPU、依靠全局 `rank` 切分数据与权重；通过构建正交子进程组（如节点内横向 `TP Group` 与跨节点纵向 `DP Group`），系统得以将高频同步限制在局部高速互联域内。
2. **六大集合通信原语的形状契约与通信量定律**：以单卡完整张量体积 $S$、卡数 $N$ 计，`Broadcast`（一对多复制）与 `Reduce`（多对一归约）的单卡瓶颈通信量均为 $S$；`AllGather`（$S/N \to S$ 收集拼接）、`ReduceScatter`（$S \to S/N$ 归约分片）与 `AllToAll`（$S \to S$ 跨卡分块转置）因本地已持有一份 $S/N$ 分块，单卡收发通信量均为 $\frac{N-1}{N}S$；而 `AllReduce` 严格等价于 `ReduceScatter` + `AllGather`，单卡收发通信量为两者之和 $2\frac{N-1}{N}S$。
3. **逻辑拓扑与物理链路必须对齐**：NCCL 利用 `Ring` 算法在 $2(N-1)$ 步内无拥塞地跑满大包带宽，利用互补的 `Double Binary Tree` 将大规模集群跳数压缩至 $2\log_2 N$；而在物理层，`NVLink/NVSwitch` 提供了数百 GB/s 的节点内无阻塞全互联，同级 PCIe Switch（`PIX/PXB`）配合 `GPUDirect RDMA` 则是跨节点通信绕过主机内存中转、打满高速网卡线速的必要条件。
4. **带宽对账必须使用 `busbw` 并区分延迟与带宽区间**：表面速率 `algbw = S/t` 会随卡数 $N$ 增大而天然衰减，只有用单卡真实物理流量除以耗时换算为 `busbw`（如 AllReduce 乘以 $\frac{2(N-1)}{N}$、AllGather/ReduceScatter/AllToAll 乘以 $\frac{N-1}{N}$），才能与硬件单向峰值带宽直接对账。

掌握了这层底座之后，接下来进入《数据并行与状态分片》《张量与序列并行》以及《流水线并行与专家并行》时，每一种并行策略的显存收益与通信瓶颈都可以通过直接查表代入上述原语公式与硬件带宽算清。

## 延伸阅读

- [NVIDIA NCCL User Guide — Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)：NVIDIA 官方 NCCL 用户手册，定义了 `AllReduce`、`Broadcast`、`Reduce`、`AllGather`、`ReduceScatter` 与 `AllToAll` 的 API 契约与流同步规范。
- [NVIDIA Technical Blog — Massively Scale Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)：Sylvan Jeaugey 撰写的官方技术博客，详细拆解了互补双二叉树（Double Binary Trees）如何兼具全双工高带宽与对数级低延迟。
- [NVIDIA `nccl-tests` — Performance and Bus Bandwidth Documentation](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：官方集合通信基准测试仓库的性能文档，给出了各原语从算法带宽 `algbw` 到物理总线带宽 `busbw` 的精确折算公式。
- [PyTorch Distributed Overview & `DeviceMesh` Documentation](https://docs.pytorch.org/docs/stable/distributed.html)：PyTorch 官方分布式通信与二维/多维正交设备网格接口文档。
- [How to Scale Your Model — Part 2: Grand Tour of LLM Communications](https://jax-ml.github.io/scaling-book/communications/)：Google 开源的《Scaling Book》通信章节，用 $\alpha\text{-}\beta$ 延迟带宽模型系统推导了各类集合通信原语的耗时拐点。
- [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md)：Hugging Face 出品的超大规模集群实战手册，结合 PCIe、NVLink 与 RDMA 拓扑对比了多维并行下的通信开销。
