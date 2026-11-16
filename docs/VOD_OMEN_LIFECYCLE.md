# Omen 生效证据录入与参数包

当前交付仍未完成。2026-09-29 画面与烟位绑定复查后，有效数据为 6 个烟实例、8 段助手视觉复核生效片段，覆盖双方。另有 1 处开始遮挡边界和 1 处消散边界，分别属于不同实例；完整生命周期为 0。首批至少 10 个有效实例尚未满足，也没有独立验收。粗对齐下原视频 PTS 片段可以保留，行动时间区间须扣除对齐与帧边界的不确定性。各项当前数量以 `exports/vod_enrichment/reports/omen-lifecycle-coverage.json` 为准。

此前的 10 实例统计包含错挂证据：R3 两项、R22 一项实际拍到 B Garage，存储烟位却在 B Mail，已追加撤销；R24、R26 两项不能区分多个烟位，也已撤下等待复核。R18 缩短到同一连续视角，新增了 R27 的已核对片段。原标注包仍保留作历史诊断，不应通过文件数量计算有效标注。

R21 消散原视频边界为 2703.301–2703.701 秒，R28 开始遮挡边界为 3905.118–3905.585 秒。边界范围分别约 400 和 467 毫秒；计入当前 ±1.5 秒对齐误差后，行动时间总误差分别约 ±1.709 和 ±1.742 秒。这些是观测不确定范围，不是独立测得的模型误差。当前没有足够长的连续已复核片段形成保守行动区间，原视频片段仍可查看。

## 已保存的数据

2026-10-07 独立位置阶段：四图 96 回合完成当前版本处理（270-m2 无 Omen 线索，无需烟标记解码）。不再要求先有完整飞行路径：读取原生小地图烟标记的局部稳定位置，扫描有 Omen 线索回合的全部已标定直播段，并在出现候选附近补读原生帧率。产物包含 221 条候选记录，尚未全部去重和核验，不能称为 221 颗烟。当前新入口主要覆盖彩色烟标记，独立灰色烟体检测和更完整的头像排除仍需补强。

首批 20 条“已有路径、末端未知”已逐项查看原帧，18 条保存位置候选，2 条仍受头像或其他标记遮挡；6 条新增施放关联，其中 1 条助手复核归属，5 条沿用已有路径的推断归属。`274-m1 R5 e860` 的一个停留标记被漂移拆成两条记录，已通过修正合并并保留别名；这不表示空间精度已验证。证据清单为 `validation/omen-lifecycle/position-first20-review-20261007.json`。

298 条线索中，57 条可按用户授权的历史经验规律生成粗略时间候选，241 条尚不能计算：148 条独立扫描候选待核验、27 条原几何归属歧义、12 条原帧位置待归属、2 条路径末端待细查、42 条尚未检出及 10 条视频未映射。原先 128 条无检测结果中，86 条现在有检索窗口内的视觉候选，尚不能当作确认找到对应烟。报告保留 `previous_pipeline_reason` 供基线比较。

之前已解决 `274-m1 R1 e983`、`R2 e314` 的重复实例，5 条记录合为 2 个实际烟实例，旧 ID 作为别名保留，删除操作仅写入可撤销的修正历史。去重后有 41 个已归属烟体几何组。此前另有 16 条末端位置候选；新独立候选与它们分别保存，未伪造半径、轮廓或生效区间。同一位置的不同施放（如 270-m1 R13）仍分开保留。

完整缺口见 `reports/omen-position-audit.json/md`，每条保留原视频检索范围和候选编号。对未映射项目的 8 条原帧检查显示选手摄像或重播画面，记录仅说明所查帧不是同期直播，不推断整段视频无证据。

独立位置通过可选 `smoke_position_candidates` 返回，并由同名 corrections 集合修正；结果层在人工修正之前应用。位置、归属、生效分离，回放支持位置修正、施放选择、无法判断及撤销。`smoke_position` 深链接支持刷新和别名；候选旧规律时间通过 `provisional_omen_timing` 返回，结果版本或参数变化时停止展示旧值。保存/撤销在隔离存储中通过真实浏览器验证；1440/390 宽度、明暗主题和深链接均通过。当前相关 Python 测试 71 项、前端测试 51 项及生产构建通过，不能据此宣称识别精度达标。

```powershell
.venv-vod/Scripts/python -m src.vod_enrichment.omen_positions --maps 270-m1 270-m2 274-m1 274-m2
.venv-vod/Scripts/python -m src.vod_enrichment.omen_position_audit
.venv-vod/Scripts/python -m src.vod_enrichment.omen_provisional_timing
```

上述命令保留人工修正，缓存位于本机配置的 C 盘。272-m1 不在开发入口允许范围内。剩余候选归属、灰色烟体补检与研究精度验收均未完成，不把全回合处理完成等同于全部烟位补齐。

经验时间计算见 `reports/omen-provisional-timing.json/md`，总误差未标定，不写入已确认生效区间。若同一施放仍有多个位置候选，计算器返回歧义并停止该条预测，等待原帧复查。

2026-10-06 增加“位置先录入”的实例：270-m1 R3、`270-m1-r3-e543`，助手检查释放末端的原视频后，将停留标记中心约 `(8.43%, 47.47%)` 记录为 `ability_observations.visual_spatial` 的 `point`。原帧为 239.005、239.506、240.006 秒，关联 bang 保持推断状态。该记录不需要完整路径，没有烟半径、轮廓或生效区间；不计入 44 个烟体几何组，也不计入生效参考。标注与修正请求保存在 `validation/omen-lifecycle/terminal-point-270-m1-r003-e543-20261006.json`。

处理顺序：优先查看释放末端和随后烟体，保存可辨认的位置；轨迹只用于解决落点或归属歧义。烟处理清单以 `point_only` 单列已有位置候选，并链接到点位原视频证据。这提供无需完整路径的录入方式，尚未代表全量自动末端检测已经完成。检测参数本次未调整。

- 原视频证据及片段：`exports/vod_enrichment/validation/omen-lifecycle/`。
- 发布记录：对应 `maps/{map_id}/rNNN/corrections.jsonl`，追加保存，不改写原始自动层。
- 逐条 298 条线索及去重后的已归属烟位组：`reports/omen-lifecycle-coverage.json`。
- 历史官方参数：`calibration/mechanics/omen-official-history-20260929.json`。它是来源清单，尚未绑定比赛版本、尺度或展开延迟，不能直接启用物理预测。
- 270-m1 R3 两处非烟锚点：`validation/omen-lifecycle/independent-anchors-270-m1-r003.json`。包含击杀世界画面和下包完成画面；仅有两处局部残差，未据此下调全回合误差。
- 旧 0.847 秒案例的当前回归：`reports/omen-timing-diagnosis-current.json`。旧报告保留，像素运动速度不充当游戏机制速度。
- 空间绑定复查及撤回修订：`validation/omen-lifecycle/spatial-binding-audit-20260929.json`。

`source_active_spans` 保存直接复核的原视频片段和名义行动映射；`active_intervals` 保存扣除误差后的保守片段；`possible_active_intervals` 保存仍有时间不确定性的片段。内部片段端点不会自动生成 `activation_start/end`。遮挡缺口不连接，研究确认保持独立。

## 可重复命令

```powershell
# 为指定实例生成空标注包。以实际 record_id 替换示例。
.venv-vod/Scripts/python -m src.vod_enrichment.utility_lifecycle --map 270-m1 --round 28 --record-id visual-smoke-3918948-2080 --template --output exports/vod_enrichment/validation/omen-reference/template.json

# 编译明确复核过的原视频片段。省略 --apply 时仅生成提案。
.venv-vod/Scripts/python -m src.vod_enrichment.utility_lifecycle --map 270-m1 --round 28 --record-id visual-smoke-3918948-2080 --reviews exports/vod_enrichment/validation/omen-lifecycle/assistant-omen-start-20260929-r28-18.json --output exports/vod_enrichment/validation/omen-reference/review-result.json --apply

.venv-vod/Scripts/python -m src.vod_enrichment.omen_lifecycle_report
.venv-vod/Scripts/python -m src.vod_enrichment.smoke_timing
.venv-vod/Scripts/python -m src.vod_enrichment.omen_timing_diagnosis
.venv-vod/Scripts/python -m src.vod_enrichment.omen_range_review

# API 8001 / Vite 5173 运行后；--save-undo 会追加一次未修改内容的保存并撤销。
.venv-vod/Scripts/python -m src.vod_enrichment.smoke_timing_browser_check --round 21 --save-undo
.venv-vod/Scripts/python -m src.vod_enrichment.smoke_timing_browser_check --round 28
```

同一标注包重跑不重复追加。即使该修正后来被撤销，重跑也不会重新激活它。修改标注应保存新包；对齐变更需重新核对并编译，旧包按版本拒绝。

新包首次使用 CLI `--apply` 时，必须有 `spatial_binding`。模板给出当前几何及身份的 `target_digest`，每个边界和片段的 `reference_id` 都需有对应空间复查项：`status: matched`、该片段内的原视频 `evidence` 和解释世界画面如何对应目标烟位的 `note`。歧义、错配、引用遗漏、其他时段证据或目标几何/身份改变时拒绝发布。该结构要求显式复核，不代表程序能独立证明视觉判断正确；旧有效数据兼容读取，旧包幂等键保持不变，撤销记录不会被重跑恢复。

## 分层参数契约

`smoke_parameters.resolve_models` 优先读取 `calibration/smoke-rounds/{map_id}/rNNN.json`。没有共享绑定时兼容旧 `calibration/smoke-mechanisms/{map_id}/rNNN.json`。

绑定格式如下。摘要必须由实际文件内容的 `store.digest` 生成，不能使用示例占位值启用真实计算。

```json
{
  "schema_version": 1,
  "models": {
    "dark-cover": {
      "mechanics": {"id": "reviewed-mechanism-id", "digest": "actual-content-digest"},
      "map_scale": {"id": "reviewed-scale-id", "digest": "actual-content-digest"},
      "round_evidence": {
        "input_alignment_version": "actual-alignment-digest",
        "distances": {},
        "height_bounds": {}
      }
    }
  }
}
```

- `calibration/mechanics/{id}.json`：机制版本、比赛适用性证据、参数区间、参数来源、校准实例及它们的 `alignment_dependencies`。
- `calibration/map-scales/{id}.json`：地图、坐标版本、到机制单位的独立尺度变换及误差。
- `round_evidence`：逐回合的对齐版本、实例距离/几何摘要、独立高度界限及证据。

Omen 支持二选一：`release_offset_ms + expansion_ms` 或 `combined_delay_ms`。不能同时填写，以免重复加延迟。合并项可包含 RIB 事件相对实际发射的有符号偏移，不伪造无法分别辨识的分量。

至少 10 个第一场、独立对齐、有证据的参考才能支持缺失参数的校准。允许候选参数使用大于 100 ms 的已量化对齐误差，但必须填写 `alignment_error_budget_ms`，参数区间覆盖该误差；不能据此宣称研究目标达标。没有误差预算时沿用旧的 100 ms 门槛。

共享机制文件不会因使用它的回合时钟变化被改写。相关回合证据或校准来源时钟变化时暂停依赖它们的推算，保留官方常数和历史文件。规则冻结和 272-m1 独立验收仍未完成。

## 剩余工作

完整开始/结束边界、赛事补丁证明、独立地图尺度、发射/展开延迟数值以及其余烟位录入仍缺失。施放前第一视角接触表仅用于寻找游戏内距离读数，不将缺失读数补成距离，也不把候选截图当作独立标签。已有片段允许回放查看，不能当作全部烟生命周期已补齐。

原视频、修正历史和生成数据保留本地；视觉缓存及接触表写 C 盘，生成数据路径已排除 Git。不要对数据文件执行 force-add。
