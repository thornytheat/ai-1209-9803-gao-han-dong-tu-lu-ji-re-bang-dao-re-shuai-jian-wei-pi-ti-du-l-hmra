# Permafrost Rod 工程设计文档

## 1. 背景与数值一致性目标

青藏高原与昆仑山垭口等高寒冻土区铁路/公路路基普遍布设重力热棒阵列以抑制多年冻土融化。热棒在长期服役过程中因工质渗漏、冷凝段结霜或管壁腐蚀出现导热效率衰减。现场钻孔测温链按路基段异步采集活动层、过渡层与冻土核三个地层带的温度和热通量，数据在边缘网关汇聚时经常发生乱序、按任意微批拆分、按路基段分片上报、夹杂断探头坏值或补齐行。

若直接采用朴素的在线均值方差和逐微批平均裁剪，不同批大小、不同到达顺序或补齐记录都会导致导热衰减梯度漂移，甚至在高偏置传感器读数或极端融化核异常下出现精度丧失与数值溢出。本工程围绕**批不变性**、**因果隔离**、**异常路基段抑制**与**状态回滚栅栏**构建七个物理独立的业务子包。

## 2. 模块依赖拓扑（严格 DAG）

```text
borehole_frames (Layer 0)
       │
       ▼
frost_band_norm (Layer 1)
       │
       ▼
embankment_fold (Layer 2)
       │
       ▼
cond_grad_sched (Layer 3)
       │
       ▼
thaw_guard_arbiter (Layer 4)
       │
       ▼
subgrade_ckpt_db (Layer 5)
       │
       ▼
tundra_replay (Layer 6)
```

跨子包访问规则：
- 上层子包只允许引用下层子包的 `contracts`、`service` 或 `__init__` 公开接口。
- 严禁反向引用或循环依赖；端到端运行流由顶层 `pipeline.py` 编排。

## 3. 核心算法与数值设计

### 3.1 因果截断与掩码清零（`borehole_frames`）
- 对每条测温记录执行严格时间上界检查：`timestamp_s <= cutoff_ts`，超前时间戳记录直接剔除并计入 `rejected_future_count`，杜绝未来冻结/融化拐点泄漏。
- 对 `probe_active=False`、`is_padding=True`、`sample_weight <= 0`、非有限浮点数以及超出热敏电阻物理量程（含 `-999.0` 断线哨兵）的记录执行零贡献掩码隔离，既不参与有效计数，也不进入任何统计分母。
- 有效记录按 `(section_id, borehole_id, rod_id, round(depth_m, 4), timestamp_s)` 规范排序，保证输入序列重排后生成完全一致的规范流与 SHA-256 摘要。

### 3.2 平移中心矩与极寒缩放（`frost_band_norm`）
- 针对每个地层带（`active_layer` / `transition_zone` / `permafrost_core`），以分区内最小有效值作为平移锚点计算偏移量 `d = x - anchor`，再使用双分量补偿累积计算均值偏移与中心二阶矩，避免高偏置读数相减造成的有效数字损失。
- 跨微批或跨分片合并时，将两份状态平移至共同锚点 `min(anchor_a, anchor_b)` 后按精确平行二阶矩公式合并，确保分批统计与全量统计严格一致。
- 当地层带样本数为 0 或方差低于阈值 `1e-12` 时，激活零方差/空层保护，输出有限标准化值 `0.0` 并标记保护标志。
- 极寒骤冷置信度缩放采用分段防溢出逻辑函数：当 `x >= 0` 计算 `1 / (1 + exp(-x))`，当 `x < 0` 计算 `exp(x) / (1 + exp(x))`，避免极端低温输入引发浮点溢出。

### 3.3 双分量补偿折叠与可逆撤回（`embankment_fold`）
- 每个路基段的梯度与损失累计量表示为 `(primary, residual)` 双分量补偿对，利用无误差变换分解主和与舍入余项，再进行跨段归约。
- 折叠前先按规范键排序；撤回历史窗口时，将原窗口各段增量以 `sign = -1` 折入当前补偿对，可精确抵消其累计贡献。

### 3.4 微批梯度累积与标定世代栅栏（`cond_grad_sched`）
- 微批阶段仅累计未归一化的双分量梯度和与有效样本总数 `total_active_samples`，不在微批内部执行均值除法或范数裁剪。
- 在优化步提交边界统一执行均值归一化与基于 `math.hypot` 的 L2 范数裁剪，再结合冻结季衰减学习率更新 `(conductance_coeff, bias_offset)`，从而保证单条微批累积、任意小批与全批更新结果一致。
- 每次微批输入必须携带 `calibration_epoch`，与累加器当前世代不一致时直接拒绝，阻断陈旧工作节点的梯度污染。

### 3.5 融化核异常路基段裁决（`thaw_guard_arbiter`）
- 先剔除 `calibration_epoch` 过期的路基段信号（状态标记为 `rejected_stale`）。
- 依据融化核指数与鲁棒中位数绝对偏差判定异常段：超出隔离阈值的严重融化段直接隔离（权重归零），轻中度异常段按连续衰减因子降低权重。
- 剩余健康路基段通过最大对数几率平移后的对数域归一化计算权重，确保输入达 `±1e4` 量级时不溢出、不下溢且权重和恒为 `1.0`。

### 3.6 SQLite WAL 账本与回滚隔离（`subgrade_ckpt_db`）
- 初始化开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA busy_timeout=5000`，所有写操作包裹在 `BEGIN IMMEDIATE` 事务内。
- 通过 `expected_epoch` 实现乐观并发控制；通过 `window_id + payload_digest` 实现幂等窗口提交（重复提交同摘要返回原结果，同 ID 不同摘要抛出冲突异常）。
- 执行 `retract_window` 或 `rollback_to_epoch` 时，始终单调递增 `calibration_epoch` 栅栏号（而不是复用旧世代号），令下游 `cond_grad_sched` 和 `thaw_guard_arbiter` 自动拒绝所有基于旧世代产生的迟到更新。

## 4. 扩展预留

1. **深度分层多参数热棒退化模型**：可在 `ConductanceParams` 与 `SectionDelta` 中以固定长度元组替代标量导热系数，实现不同埋深段独立衰减估计。
2. **增量对账快照导出**：可在 `subgrade_ckpt_db` 中新增按世代区间导出压缩摘要的只读接口，服务于多站点离线汇交。
3. **温度场非线性相变核**：可在 `frost_band_norm` 中扩展冰水相变潜热区间加权，以更精细刻画 `-0.5°C` 附近的剧烈融化敏感区。
