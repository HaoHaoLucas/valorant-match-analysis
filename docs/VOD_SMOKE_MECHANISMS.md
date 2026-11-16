# 四图烟机制与处理记录

本阶段处理 `270-m1 / 270-m2 / 274-m1 / 274-m2`，共 96 回合、690 条 RIB 烟事件。
`272-m1` 保持独立留出。当前结果不是全量补齐或精度达标证明。

## 已实现

- Omen 移动前段与停留阶段分离，停止把到达后的中心漂移当成匀速飞行；到达边界保留从停止移动到图标停稳的不确定范围。
- 四类烟共用机制接口，但 Omen/Cove 使用各自的距离模型，Viper/Cypher 使用开启事件模型；官方最大持续时间不替代实际燃料、主动关闭或护盾状态。
- 逐条处理清单保留全部施放线索及未匹配原因；按视觉分组统计，不把 RIB 事件或轨迹片段当作新增实例。
- enrichment GET 新增 `smoke_timing`。旧 `omen_arrivals` 保留结构、状态为 `superseded`，不再返回逐颗轨迹拟合速度生成的预测。
- 公式结果仅用于显示可能区间，与已观测几何区间相交，不能覆盖未知缺口或写入人工修正。原 corrections POST 继续负责几何、归属、生命周期及撤销。
- 每回合清单落到 `maps/{map_id}/rNNN/smoke-timing.json`，汇总见 `reports/smoke-completion.json/.md`；读取接口每次基于当前人工修正重新派生，磁盘报告不作为实时 API 真值。

## 参数准入

官方历史出处是参数核验的起点，不代表赛事补丁已经核验：

- [4.04](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-4-04/)：Omen 速度 6400；同页 1 秒部署时间属于 Brimstone。
- [11.10](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-11-10/)：Cove 重做，不能用旧投掷模型。
- [12.02](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-12-02/)：Cove 烟体持续时间 19.25 秒，不是生成延迟。
- [8.08](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-8-08/)：Viper 燃料与再开启限制，最大持续时间不是每次实际持续时间。

本地模型入口为 `calibration/smoke-mechanisms/{map_id}/rNNN.json`，按技能 ID 索引。生产模型目前未建立，不能复制测试 fixture 充当真实标定。

模型需要版本、比赛补丁及证据、适用地图、坐标版本、对齐摘要、事件语义证据及每个参数的出处。
参数区间使用毫秒或同一机制坐标单位；缺失不补零。实测参数至少需要第一场 10 个带证据、独立对齐误差不超过 100 ms 的参考；第二场和 holdout 不可用于该标定。

距离可由独立标定的 `plot_to_game_units` 仿射矩阵、源点、已观测落点与误差计算。必须提供 `distance_error_units`、尺度证据及逐施放高度差范围；不把 RIB 单位默认当厘米、不将烟坐标逆算写回 RIB。
人工几何修改使旧距离的 geometry digest 失效；对齐变更使旧模型失效。

机制推算与独立生效边界不相容，或者官方参数、特工、施放归属矛盾时，停止相关实例推算并保留冲突证据。原有位置与人工区间不变。

## 执行与验证

```powershell
.venv-vod/Scripts/python -m src.vod_enrichment.utility_workflow --postprocess-only --workers 2 --output exports/vod_enrichment/reports/smoke-omen-workflow.json
.venv-vod/Scripts/python -m src.vod_enrichment.smoke_timing
.venv-vod/Scripts/python -m src.vod_enrichment.review_queue --maps 270-m1 270-m2 274-m1 274-m2
.venv-vod/Scripts/python -m src.vod_enrichment.smoke_timing_browser_check
```

第一条复用已完成的全回合视觉扫描，重新检查 stationary/Omen 阶段缓存并发布；如需全回合重新扫描，去掉 `--postprocess-only`。
视觉缓存留在 C 盘；原视频、人工日志及 RIB 文件不改写。生成的大型 JSON、视频与逐回合结果不加入 Git。

当前缺口见实时生成的报告：Viper/Cypher 尚未获得可靠归属烟位；尚未建立完整的独立对齐、坐标尺度及机制参数标定；生效与研究精度仍未完成。不能以 96 回合流程执行完毕代替这些验收。
