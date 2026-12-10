> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Permafrost Rod — 高寒冻土路基热棒导热衰减微批梯度累积与批不变评估引擎

面向高原冻土路基热棒阵列测温监测场景的纯 Python 3.11 标准库数值计算与状态治理服务。系统针对钻孔测温链在微批累积、乱序到达、跨路基段分片与补齐掩码条件下的导热衰减参数估计，提供严格批不变的统计对齐、双分量补偿折叠、融化核异常路基段隔离与 SQLite WAL 版本账本。

## 本地运行与探测

无需安装任何第三方依赖，可直接使用本机 Python 3.11+ 运行测试与 CLI 探测命令：

```bash
# 运行完整单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 兼容 pytest 运行
PYTHONPATH=src pytest -q

# 运行端到端冻土路基评估演示（输出结构化 JSON 诊断）
PYTHONPATH=src python3 -m permafrost_rod.cli demo

# 运行多模式不变性与故障回放（单条/微批/全批/乱序/分片/含填充 + 陈旧世代与迟到撤回）
PYTHONPATH=src python3 -m permafrost_rod.cli fault-replay

# 运行吞吐、P95 延迟与线性内存基准
PYTHONPATH=src python3 -m permafrost_rod.cli bench --items 600 --batches 6

# 启动本地 HTTP 诊断与写入服务
PYTHONPATH=src python3 -m permafrost_rod.cli serve --host 127.0.0.1 --port 8080
```

## 系统架构与独立业务模块

核心包 `src/permafrost_rod/` 按严格有向无环图（DAG）划分为 7 个物理隔离的领域子包，跨子包仅通过 `contracts` 与 `service` 公开门面交互：

| 领域子包 | 职责概要 |
| --- | --- |
| `borehole_frames` | 多钻孔测温链帧摄入、冻结季时间戳因果截断、断探头/补齐掩码清零、规范深度排序与摘要计算 |
| `frost_band_norm` | 活动层/过渡层/冻土核平移中心矩对齐、高偏置防相消、零方差与空层保护、极寒置信缩放 |
| `embankment_fold` | 跨路基段双分量补偿 `(primary, residual)` 折叠、规范键排序、分片可结合归约与撤回精确抵消 |
| `cond_grad_sched` | 热棒导热衰减微批梯度累积、提交边界统一归一化与 L2 范数裁剪、冻结季学习率衰减、标定世代栅栏 |
| `thaw_guard_arbiter` | 融化核异常路基段衰减与隔离裁决、极端对数几率防溢出/下溢归一化权重、陈旧标定拒绝 |
| `subgrade_ckpt_db` | SQLite WAL 账本（`frost_calibrations` / `rod_snapshots` / `retracted_windows`）、`BEGIN IMMEDIATE` 乐观并发、幂等窗口提交、迟到钻孔撤回与跨模块版本回滚 |
| `tundra_replay` | 六种切分形态（单条/微批/全批/乱序/按段分片/含填充）批不变回归验证与 `tracemalloc` 线性内存探针 |

编排层与接口层位于包顶层：
- `src/permafrost_rod/pipeline.py`：端到端评估管道、微批驱动与跨模块撤回/回滚协调。
- `src/permafrost_rod/http_api.py`：基于 `http.server.ThreadingHTTPServer` 的 REST 服务。
- `src/permafrost_rod/cli.py`：提供 `demo`、`bench`、`fault-replay`、`serve` 四个子命令。

## HTTP 接口一览

服务默认监听 `8080` 端口，提供以下 JSON 接口：

- `GET /healthz`：健康检查与当前激活标定世代摘要。
- `GET /routes`：已注册路由与方法清单。
- `POST /api/v1/subgrade/ingest`：提交钻孔测温窗口数据（支持 `micro_batch_size`、`expected_epoch` 与幂等 `window_id`）。
- `GET /api/v1/subgrade/status`：查询当前热棒导热衰减系数、偏移参数、标定世代及已提交/已撤回窗口统计。
- `POST /api/v1/subgrade/retract`：按 `window_id` 执行迟到异常钻孔窗口撤回，并推进标定世代栅栏。
- `POST /api/v1/subgrade/rollback`：回滚导热衰减参数至历史标定世代，同时生成更高世代号以隔离陈旧工作节点。

## 后续演进规划

当前版本聚焦于单机热棒阵列导热衰减的核心数值不变性与账本一致性，以下方向预留了清晰的二期扩展接口：

1. **多变量耦合导热模型**：在 `cond_grad_sched` 中将标量导热系数与偏移扩展为按深度分层的向量参数与热阻-含冰率交叉特征。
2. **跨站异步快照同步**：在 `subgrade_ckpt_db` 的 WAL 账本基础上增加增量摘要同步协议，用于无人值守气象站断网重连后的多站状态对账。
3. **自适应融化核空间关联图**：在 `thaw_guard_arbiter` 中引入相邻里程桩号的空间平滑约束，区分孤立单孔传感器漂移与连片冻土退化。

## 容器化部署（可选）

如需在隔离容器中运行 HTTP 服务（默认映射宿主机 `18422` 端口至容器 `8080` 端口）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18422/healthz
docker compose down
```
