# Permafrost Rod 数据契约与接口规范

## 1. 核心数据模型

### 1.1 测温读数 `ThermistorReading`
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `section_id` | `str` | 路基段编号（如 `K12-NORTH`） |
| `borehole_id` | `str` | 钻孔编号（如 `BH-K12-01`） |
| `rod_id` | `str` | 热棒编号（如 `ROD-101`） |
| `depth_m` | `float` | 传感器埋深（米，非负） |
| `stratum_band` | `str` | 地层带：`active_layer` / `transition_zone` / `permafrost_core` |
| `timestamp_s` | `float` | 采样 Unix 时间戳（秒） |
| `temp_c` | `float` | 测温值（摄氏度） |
| `flux_w_m2` | `float` | 热通量（W/m²） |
| `probe_active` | `bool` | 探头健康状态，`false` 表示断探头 |
| `is_padding` | `bool` | 是否为定长微批补齐占位记录 |
| `nominal_conductance` | `float` | 标称导热系数参考值（0.0 ~ 2.0） |
| `sample_weight` | `float` | 样本权重（`<= 0` 时视为零贡献掩码） |

### 1.2 截断策略 `CutoffPolicy`
- `cutoff_ts: float`：当前冻结季窗口因果截止时间戳，严格丢弃 `timestamp_s > cutoff_ts`。
- `min_valid_temp_c: float = -70.0`、`max_valid_temp_c: float = 45.0`：物理测温合法区间。
- `sentinel_temp_c: float = -999.0`：坏探头哨兵阈值。

### 1.3 SQLite WAL 持久化表结构

#### `frost_calibrations`
| 列名 | 类型 | 约束 |
| --- | --- | --- |
| `calibration_epoch` | `INTEGER` | `PRIMARY KEY` |
| `conductance_coeff` | `REAL` | `NOT NULL` |
| `bias_offset` | `REAL` | `NOT NULL` |
| `step_index` | `INTEGER` | `NOT NULL` |
| `season_day` | `INTEGER` | `NOT NULL` |
| `canonical_digest` | `TEXT` | `NOT NULL` |
| `status` | `TEXT` | `active` / `superseded` / `rolled_back` |
| `created_ts` | `REAL` | `NOT NULL` |

#### `rod_snapshots`
| 列名 | 类型 | 约束 |
| --- | --- | --- |
| `window_id` | `TEXT` | `PRIMARY KEY` |
| `calibration_epoch` | `INTEGER` | `NOT NULL` |
| `section_id` | `TEXT` | `NOT NULL` |
| `grad_c_primary` | `REAL` | `NOT NULL` |
| `grad_c_residual` | `REAL` | `NOT NULL` |
| `grad_b_primary` | `REAL` | `NOT NULL` |
| `grad_b_residual` | `REAL` | `NOT NULL` |
| `loss_primary` | `REAL` | `NOT NULL` |
| `loss_residual` | `REAL` | `NOT NULL` |
| `active_count` | `INTEGER` | `NOT NULL` |
| `payload_digest` | `TEXT` | `NOT NULL` |
| `status` | `TEXT` | `committed` / `retracted` / `rolled_back` |
| `committed_ts` | `REAL` | `NOT NULL` |

#### `retracted_windows`
| 列名 | 类型 | 约束 |
| --- | --- | --- |
| `retraction_id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` |
| `window_id` | `TEXT` | `UNIQUE NOT NULL` |
| `retracted_at_epoch` | `INTEGER` | `NOT NULL` |
| `new_epoch` | `INTEGER` | `NOT NULL` |
| `reason` | `TEXT` | `NOT NULL` |
| `retracted_ts` | `REAL` | `NOT NULL` |

## 2. HTTP REST 契约

### `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "permafrost_rod",
  "active_epoch": 1,
  "conductance_coeff": 0.9
}
```

### `GET /routes`
返回 `200 OK`，列出全部路径与 HTTP 方法。

### `POST /api/v1/subgrade/ingest`
请求体：
```json
{
  "window_id": "kunlun-k12-2026w03",
  "cutoff_ts": 1737158400.0,
  "season_day": 42,
  "micro_batch_size": 3,
  "expected_epoch": 1,
  "readings": [ ... ]
}
```
响应 `200 OK` 返回：`window_id`、`calibration_epoch`、`idempotent_replay`、`conductance_coeff`、`bias_offset`、`active_count`、`rejected_future_count`、`masked_probe_count`、`arbiter_summary`。
当 `expected_epoch` 过旧或同 `window_id` 摘要冲突时返回 `409 Conflict`；输入非法返回 `400 Bad Request`。

### `GET /api/v1/subgrade/status`
返回当前激活标定记录、历史快照计数、已撤回窗口列表及有效路基段摘要。

### `POST /api/v1/subgrade/retract`
请求体：`{"window_id": "...", "reason": "..."}`。
成功返回 `200 OK`，含 `new_epoch`、`retracted_window_id` 与抵消后的参数状态；窗口不存在或已撤回返回 `404` / `409`。

### `POST /api/v1/subgrade/rollback`
请求体：`{"target_epoch": 1, "reason": "..."}`。
成功返回 `200 OK`，含 `restored_from_epoch`、`new_epoch` 与恢复后的导热参数；目标世代不存在返回 `404`。

## 3. CLI 子命令规范

- `python3 -m permafrost_rod.cli demo [--sample PATH]`：加载样例窗口，输出完整评估与状态 JSON。
- `python3 -m permafrost_rod.cli bench [--items N] [--batches B]`：输出 `items`、`batches`、`throughput_items_per_s`、`p95_ms`、`peak_memory_kb`。
- `python3 -m permafrost_rod.cli fault-replay`：执行 6 形态不变性矩阵 + 陈旧世代/幂等/撤回/回滚故障回放 + 线性内存探针，输出 JSON。
- `python3 -m permafrost_rod.cli serve [--host HOST] [--port PORT] [--db PATH]`：启动多线程 HTTP 服务。

## 4. 二期契约演进建议

- 支持批量窗口数组提交（`POST /api/v1/subgrade/ingest-batch`）与分页状态游标查询。
- 预留可选只读指标端点用于暴露各路基段近 30 日导热衰减斜率时序。
