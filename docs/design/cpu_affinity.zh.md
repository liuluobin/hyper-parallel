# 运行时自适应 CPU 绑核

[CpuAffinity](../../hyper_parallel/components/cpu_affinity/manager.py) 管理单个 Linux 训练 worker。可在 Trainer 内随优化器步推进，也可在外部按时间采样正在运行的 worker。两种模式共享同一套线程选择和恢复逻辑，默认关闭。一个 PID 只使用一个控制器。

## 接入 Trainer

在 Linux NPU 训练节点上，为原训练命令设置环境变量。例如从仓库根目录运行

```bash
HP_CPU_AFFINITY=auto bash examples/qwen3_8/launch_1node_8dies.sh
```

[BaseTrainer](../../hyper_parallel/trainer/base.py) 将 [CpuAffinityCallback](../../hyper_parallel/trainer/callbacks/cpu_affinity_callback.py) 放在回调列表末尾，覆盖 TextTrainer、VLMTrainer 和 DiTTrainer。训练开始时校验拓扑，第一步结束时应用掩码。在同进程恢复时重建采样状态，训练结束、异常清理和分布式销毁时尝试恢复。移除环境变量即可在下次启动时关闭。

### 自动模式如何分核

- `HP_CPU_AFFINITY=auto` 在每台服务器独立规划，不要求跨节点 CPU 数量相同。兼容旧变量 `HP_CPU_PLACEMENT`，新变量优先。非 NPU 的 Trainer 跳过自动模式。指定 `a5` 或命令行 `--a5` 时严格检查整机八卡、设备顺序、模型、CPU 掩码及下表拓扑，校验失败退出。
- [CPU 探测](../../hyper_parallel/components/cpu_affinity/topology.py) 取在线 CPU 与目标主线程允许集合的交集，剔除 `HP_CPU_AFFINITY_RESERVED` 指定的核及其 SMT 同胞。每个物理核选一个可用逻辑 CPU。读取 NUMA、socket 和共享 L3 列表，启动后不会自动跟踪 cpuset 扩缩容。
- [设备探测](../../hyper_parallel/components/cpu_affinity/npu_topology.py) 按 LOCAL_RANK 从 ASCEND_RT_VISIBLE_DEVICES 中选出逻辑设备，默认按 0 至 LOCAL_WORLD_SIZE−1 排列。先查显式映射，再用 npu-smi 的 topo 和 -m 表关联芯片物理 ID、逻辑 ID 和卡号，然后尝试 PCIe BDF 的 numa_node 或能匹配单个 NUMA 的 local_cpulist。多 NUMA 机器的全机掩码不足以确定设备位置。探测不到可靠亲和域时使用运维提供的机型映射，仍无法确定则告警并跳过。
- [规划器](../../hyper_parallel/components/cpu_affinity/planner.py) 为本机全部 rank 计算布局。相同亲和域中的 rank 按本地编号均分核心，余数优先给靠前的 rank。优先从同一 L3 域选择热核。后台任务优先分配同 socket 上未参与训练的核。没有富余核时按下表在本地切分。无独立后台池时，采集线程共享辅助池，子进程保持原掩码。
- 自动模式适用于每个节点内部各 worker 共享相同初始 CPU 掩码、设备列表和配置的场景。每个控制器独立推算，无法核实其他 rank 的掩码。若各进程已被分别限核，请使用手动模式。运行时已占用但未从掩码剔除的其他任务资源需显式预留。各设备亲和域部分重叠、缺少必需拓扑或任一 rank 不足 4 个物理核时跳过自动绑核。

| 每 rank 本地核数 | 热核上限 | 辅助核下限 | 无额外同 socket 核时的独立后台核 |
| ---: | ---: | ---: | ---: |
| 4 | 2 | 2 | 0 |
| 6 | 3 | 3 | 0 |
| 8 | 3 | 5 | 0 |
| 12 | 6 | 6 | 0 |
| 16 | 6 | 8 | 2 |
| 24 | 6 | 6 | 12 |
| 32 | 6 | 10 | 16 |

表中为初始策略。完整匹配已验证 A5 机型、设备顺序和拓扑时，优先用下文固定布局。

### A2 等机型的映射配置

以下仅为双卡示例，需用本机实测数据替换。映射键是可见设备重排前的逻辑设备 ID，值是 CPU 列表。此例的 rank 0 使用设备 1 对应的 24–47，rank 1 使用设备 0 对应的 2–23。

```bash
export HP_CPU_AFFINITY=auto
export ASCEND_RT_VISIBLE_DEVICES=1,0
export HP_CPU_AFFINITY_MAP='{"0":"0-23","1":"24-47"}'
export HP_CPU_AFFINITY_RESERVED=0-1
```

若只在自动探测缺失时使用已验证的机型配置，请将同样的 JSON 赋给 `HP_CPU_AFFINITY_PROFILE` 并取消 `HP_CPU_AFFINITY_MAP`。本组件不预设所有 A2 或 A3 服务器共享一种 CPU 接线方式。

## 接管已运行的进程

在目标节点、同一 PID 命名空间和同一用户下运行。每个 rank 指定其训练 worker PID，避开 torchrun 父进程。以下示例将 12345 替换为实际 PID。先检查布局，再启动前台控制器。

```bash
python -m hyper_parallel.components.cpu_affinity --pid 12345 --auto --dry-run
python -m hyper_parallel.components.cpu_affinity --pid 12345 --auto --interval 2
```

自动模式读取目标进程的 torchrun 环境。若驱动没有提供有效映射，可在上述命令中追加 `--device-map '{"0":"0-23","1":"24-47"}' --reserved 0-1`。预检只读，跳过时日志会说明原因。若节点拓扑不同或主线程已有较窄的掩码，可显式传入本 rank 已分配的 CPU，示例核号仅用于说明。

```bash
python -m hyper_parallel.components.cpu_affinity --pid 12345 \
    --training 144-155 --hot 145-150 --background 96-107 --dry-run
```

确认后去掉 `--dry-run`。手动模式按编号升序分配 2–6 个热核，至少保留一个辅助核。省略 `--background` 时不接管子进程，采集线程与辅助线程共享。所有请求核必须在目标主线程的初始允许范围内。手动模式不检测 NPU 映射，需自行保证各 rank 核区互斥且无其它绑核策略争用。使用 Ctrl+C 或向控制器发送 SIGTERM 停止，目标进程继续运行。SIGKILL、机器故障或权限变化可能阻止恢复。

## 在自定义训练循环中使用

```python
import os

from hyper_parallel.components.cpu_affinity import CpuAffinity, auto_from_env

layout = auto_from_env(os.environ, os.getpid())
placement = CpuAffinity(os.getpid(), layout) if layout else None
try:
    for batch in train_loader:
        train_step(batch)
        if placement is not None:
            placement.step()
finally:
    if placement is not None:
        placement.close()
```

## 运行规则与边界

- 第 1、3、5、7、8、12 次调用采样，从第 20 次起每 10 次重新评估。外部模式一次调用对应一个定时间隔，默认 2 秒。控制器按 TID、线程名和启动时间匹配 schedstat 快照。
- 第 3 次起，主线程、最活跃的 acl_thread、pt_autograd_ 各独占一核。仅有两个热核时只选主线程和 acl_thread。必要角色未找到时，训练线程共享本地训练池，后续采样继续尝试。已选必要角色消失后重新选取。挑战者连续两个采样窗口胜出才替换存活的热线程。
- 可选角色依次为 RT_RECYCLE、release_thread、事件驱动的 python 线程，各取一个，窗口运行增量下限分别为 50、10、200 ms。最后一项还要求调度等待不超过运行时间的一半，并排除 wchan 不可用或处于 hrtimer_nanosleep 的线程。线程名称和阈值源自 PanGu，需在目标负载复核。未使用的热核回归辅助池。
- 每次检查主进程的线程掩码。后台池接收 MSVP_*、prof_sample、DynMonitorProc 和 pt_data* 数据子进程及其后代，保留数据进程已经在后台池内的分片。采样时、第 4 次调用及 Trainer profiler 存活期间扫描全部线程的 children，其余时间检查主线程和已知派生线程。外部模式可显式指定 `--all-children` 覆盖同用户的其它后代，包括匿名异步解析进程。含独立训练子进程时不要开启此项。
- 控制器保存每个线程首次改绑前的掩码，恢复前核对启动时间。新建线程可能已继承较窄掩码。运行时接管不迁移已分配内存，不改变 DataLoader 初始化器、torchrun 启动器、CANN 配置或 profiler 日程。当前实现不包含预启动包装器和 Swap NUMA 分配策略。保留的 0–3 核不会自动绑定到启动器。
- 日志记录 PID、采样序号、CPU 到 TID 的映射、辅助集合、改绑数和本次耗时。外部控制器按目标 PID 独立运行，目标重启更换 PID 后需重新接管。不要对已启用 Trainer 回调的任务同时启动外部控制器。

## A5 默认布局

| LOCAL_RANK | 本地训练核 | v3.2 热核候选 | 同 socket 后台核 |
| ---: | --- | --- | --- |
| 0 | 144–155 | 145–150 | 96–107 |
| 1 | 156–167 | 161–166 | 108–119 |
| 2 | 48–59 | 49–54 | 4–11 |
| 3 | 60–71 | 65–70 | 12–23 |
| 4 | 72–83 | 73–78 | 24–35 |
| 5 | 84–95 | 89–94 | 36–47 |
| 6 | 168–179 | 169–174 | 120–131 |
| 7 | 180–191 | 185–190 | 132–143 |

本地起点为 f，向上对齐到 8 的倍数得到 c。热核候选为 c+1 至 c+6，辅助集合为本地 12 核减去实际占用的热核。后台范围由本地核号减 48 后扣除启动器 0–3，因此 rank 2 只有 8 个后台核。各 rank 的训练和后台集合互斥，后台角色之间共享。

## 迁移依据

参考 PanGu `ff799015ebdde23d4b9d7554998c69d76c6019b0` 和测试资料包的 v3.2_local 增量补丁。当前实现采用六热核候选布局，支持持续重新评估。以下为历史实验，未在 HyperParallel 上复现。

### 如何解读现有数据

来自资料包 `A5_CPU_bind_core_test/data/64p_ab_summary.csv`。同超 8 节点、45L、16K、全量 Swap、MXFP8、MegaMoE，三组均开启全 64 卡异步 Profiling，且共享 Swap NUMA 基础配置。

| 轮次 | 策略 | 13–50 MFU 均值 | 30–49 MFU 均值 | 30–49 步时均值 ± 标准差 (ms) | Loss@50 |
| --- | --- | ---: | ---: | ---: | ---: |
| R03 | 仅 Swap NUMA | 81.33% | 82.95% | 3076.7 ± 78.4 | 11.614140 |
| R04 | 原 MR 三热核 | 82.08% | 83.19% | 3067.3 ± 73.7 | 11.614090 |
| R21 | v3.2_local | 84.01% | 84.91% | 3005.3 ± 49.6 | 11.614210 |

相对 R03，原 MR 提升 0.75 个百分点，R21 提升 2.68 个百分点。R21 相对 R04 提升 1.93 个百分点，包含启动器隔离、数据进程迁移和热核调整的合并效果。R23 扩到七热核后稳态 MFU 回落到 84.29%，因此优先保留六个辅助核。R21 的 Step 11 未被覆盖的通信时间从 939.6 降至 741.0 ms，但 R03 仅有 63 份 trace，R21 有 64 份。Loss@50 也存在小幅差异。上述数据用于选型，HyperParallel 的收益和数值一致性需独立验证。

## 后续性能验收建议

1. **64 卡复测**。固定机器、模型、数据顺序、软件版本、并行度、Swap、线程池和采集日程，交错运行关闭、手动指定三热核、六热核三组，每组至少三轮，每轮至少 50 步。全采集与关采集分开报告，单节点采集仅作消融。按轮统计 13–50 和 30–49 的 MFU、步时均值与标准差、P95、绑核耗时、Loss 曲线及 trace 有效 rank 数。Step 11 仅在同一步且 rank 集合一致时比较。目标模型缺少同口径 FLOPs 时以 tokens/s 和步时为主。
2. **建议上线门槛**。先用重复基线确定数值容差和性能噪声。要求无挂起、样本偏移或 trace 缺失，Loss 和梯度范数在容差内。全采集下候选稳态步时的跨轮中位数优于关闭组且超过噪声，关采集无超出噪声的回退，绑核回调 P95 小于步时的 0.5%。若六热核未稳定优于三热核，保留较简单策略并复查线程角色。
