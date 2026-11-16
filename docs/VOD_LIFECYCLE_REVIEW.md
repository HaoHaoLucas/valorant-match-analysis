# 原视频遮挡边界复核

`utility_lifecycle.py` 把明确的原视频遮挡参考编译为现有 corrections API 可接受的审阅请求。
它不修改识别结果，不自动提交，也不把小地图图形消失解释为技能结束。

当前边界标定缺口可复现：

```powershell
py -3.13 -m src.vod_enrichment.utility_lifecycle --audit --output exports/vod_enrichment/reports/lifecycle-reference-readiness.json
```

报告中参考行数包含历史、备份文件，不能当作独立标注样本数。现有资料只有出现／消失或归属参考时，支持的开启／关闭边界数量继续为零。

先为实际实例生成空白参考包，从原视频填写，不预填预测边界：

```powershell
py -3.13 -m src.vod_enrichment.utility_lifecycle --map 270-m1 --round 1 --record-id visual-wall-42842-627 --template --output exports/vod_enrichment/reports/lifecycle-review-270-m1-r1.json
```

实例 ID 必须来自当前 `GET /api/maps/270-m1/rounds/1/enrichment`；重跑后若该 ID 已变化，使用当前实例 ID。参考包中的 `alignment_version` 必须与当前回合一致。

填写 `reviewer` 和 `note`，并在 `boundaries` 中分别提供：

- `kind`：`activation_start` 或 `activation_end`。
- `before` / `after`：同一素材的真实前后帧，沿用 Evidence 格式 `asset_id`、`video_ms`、`frame_ms`，可加 `crop`。`video_ms` 是原视频 PTS，不能填写 RIB 施放时间。
- `before_obstruction` / `after_obstruction`：开始必须是 `false → true`，结束必须是 `true → false`，需要实际遮挡证据。
- `method: "manual"`、稳定 `id`、`reference_id` 及证据说明 `note`。

在 `observed_spans` 中记录连续可读画面区间：`video_start_ms`、`video_end_ms`、`state`（`obstructing`、`clear` 或 `unreadable`）、`continuous`、两端 `evidence`、`method`、`reference_id`、`note`。遮挡和画面切换填写为 `unreadable`。只有明确的连续遮挡画面参与生效区间；未知缺口不会被补画。

预部署、固定持续时间、变灰或变色、RIB 释放时间都不能代替上述遮挡参考。自动外观规则只有提供能力／素材匹配且 `status: "validated"` 的版本化 `calibration`，以及对应原视频参考，才可使用 `method: "calibrated"`；当前没有默认启用的校准规则。

编译可审阅请求：

```powershell
py -3.13 -m src.vod_enrichment.utility_lifecycle --map 270-m1 --round 1 --record-id visual-wall-42842-627 --reviews exports/vod_enrichment/reports/lifecycle-review-270-m1-r1.json --output exports/vod_enrichment/reports/lifecycle-proposal-270-m1-r1.json
```

输出包含 `diff`、`diagnostics` 和 `correction`。`correction` 为 `null` 表示证据不足，没有生成可保存的生效区间。若存在请求，检查差异后，将该对象作为 JSON 请求体提交到输出 `submit_to` 的原有 corrections POST 路由。保存使用已有 generation/revision 并发检查和追加式修正日志，撤销沿用原回放复核入口。

总时间误差包含当前分段对齐误差、边界前后帧括界、原生帧分辨率及校准误差。小于 100 ms 只表示给定误差预算满足上限；没有独立验收时仍保留 `candidate`，不会生成研究精度确认。
