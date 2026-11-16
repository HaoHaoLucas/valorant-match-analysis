# Omen 逐施放烟位与估算区间

2026-10-09 更新：施放锚定原生追踪已作为对照链路接入，未通过默认切换门槛；本页描述的旧流程继续作为默认。实现、对照结果和失败账本见 [新链路验收报告](VOD_OMEN_CAST_TRACKS.md)。

2026-10-08。当前版本：`omen-cast-instances-1`，视觉产物 `omen-position-discovery-5` / `grey-center-3` / `pixel-supported-body-2`。

视觉位置、RIB 施放和机制估算已接通 API、二维回放和 JSON 导出。四图 96 回合已重处理，共 298 次 Omen 施放，283 次得到候选位置和时间，15 次位置缺失。283 是覆盖数量，不是正确识别数量；其中 146 次为低置信归属，129 次有标记或路径支持，8 次使用已有人工复核。

## 行为

原始观测片段继续保留。逐施放结果在人工修正合成后派生，每个 `cast_id` 只产生一条主结果，候选落点和候选施放分别保留。整回合最大权匹配限制一个观测事件只能归属一次施放，优先级为人工复核、标记/颜色、路径源点、时间和视觉质量。旧自动候选列表不作为排除其他施放的硬条件。权重不是概率。同中心的短片段可合并；新的施放标记或明确出现边界打断连接，超过局部窗口的片段仅在施放确定后作为支持证据汇总。没有视觉位置时不会把施放起点当作落点。

局部跟踪保留最近中心 2 秒，中心容差 3 个原生小地图像素；每次恢复均重新检查当前像素，缺失期间不写观测帧。1 秒缓存中至少 3 帧参与遮挡像素排除和圆弧联合检查，沿用填充/圆弧门限、屏蔽静态地图边缘。该恢复仍需要已有完整烟体或标记提出中心；从未完整可见、没有标记的部分圆弧仍可能漏检。独立中心不取平均，无法分开的重叠仍可能只得到一个候选，不能宣称已穷尽解决重叠烟。

每颗烟使用同一个逆坐标变换，将 RIB 起点和视觉落点转换到原生小地图像素后求距离：

```text
travel_ms = native_distance_px / historical_median_speed_px_s * 1000
start_ms = RIB_action_ms + travel_ms + historical_expansion_ms
end_ms = start_ms + 15000
```

复用 `reports/omen-distance.json`，没有用本次关联结果重新拟合。三张含 Omen 地图的速度中位数分别为 103.301987、104.523148、114.251972 px/s，展开代理延迟约 1501.5 ms。发射偏移假设为 0。15 秒来自 [官方 0.50 历史补丁](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-0-50/)，其是否适用于比赛版本、是否从生效开始计时均未验证。高度不在 RIB 数据中，也未建模。速度极值只表示敏感性范围，总误差未知，不能当作置信区间。

视频对齐误差仅用于关联容差，不加入上述 RIB 计时公式。缺失或无效参数保留位置、时间为空。自然消散估算不因回合结束改写；页面在回合结束时停止显示。没有向已确认生命周期写入估算。

## 接口和文件

`GET /api/maps/{map_id}/rounds/{round_num}/enrichment` 新增 `omen_smokes`。包括算法版本、参数及摘要、generation、人工修正 revision，以及 `rows`。逐条含施放 ID、选手、起点/中心（plot 百分比）、位置依据、支持观测 ID、原视频证据、首选理由、置信等级、两类备选、飞行/生效/自然消散估算或缺失原因。

请求读取已有视觉产物，不重新解码视频。改位置/归属后从已合成人工修正立即重算；改对齐后不沿用失效观测，改参数后使用文件当前摘要。保留旧观测 API、旧 ID 别名和编辑入口。

- 全量逐施放 JSON：`exports/vod_enrichment/reports/omen-smokes.json`，按地图和回合分组。
- 每回合派生快照：`exports/vod_enrichment/maps/{map_id}/rNNN/omen-smokes.json`。手工修改后的实时结果以 API 为准；重新执行导出命令更新快照。
- 机器可读验收：`exports/vod_enrichment/reports/omen-instance-validation.json`。
- 冻结抽检记录：`exports/vod_enrichment/validation/omen-instance-fix/source-review.json`。
- 改动前保护摘要：同目录 `baseline.json`。

回放“二维站位与视频证据”中默认开启估算烟位，十字圆点表示中心，不表示半径。显示区间为 `[start_ms, end_ms)`；遮挡期间按估算持续显示。问号和点线表示低置信，可隐藏。点击中心或施放条目查看备选、片段及视频，URL 可刷新恢复选择。面板导出直接使用该次 API 的 `omen_smokes`，不另外计算。

## 识别验收

固定参考只用于回归，不称为新盲测；评估剔除人工修正，原生中心容差 5 px，16 个可判读参考，另外 4 个原参考不可判读。

| 指标 | 原始片段关联 | 新逐施放首选 |
|---|---:|---:|
| 视觉中心命中 | 15/16 | 首选中心与匹配片段共同覆盖 14/16 |
| 正确选手归属 | 9/16 | 14/16 |
| 错误或冲突归属 | 0 | 0 |
| 未覆盖/未知归属 | 7 | 2 |
| 有低置信首选的参考 | — | 5/16 |

原始识别 15/16、9/16 的回归下限均保持。增加的 5 个正确首选仍标低置信；不能据此将全量 146 个低置信结果都视为正确。一个原始中心虽然检出，未进入最终首选，已计入未覆盖。

新增抽检先隐藏预测，检查 12 个均匀分布回合的配置直播片段，共 1272 张 1 Hz 小地图采样及 29 张选定原生裁剪：

| 地图 | 回合 | 灰色中心诊断命中 |
|---|---|---:|
| 270-m1 | 1 / 10 / 19 / 28 | 1/2、2/2、0/2、2/2 |
| 274-m1 | 1 / 8 / 14 / 21 | 0/2、1/3、0/1、0/3 |
| 274-m2 | 1 / 8 / 16 / 23 | 无可靠中心、1/1、无可靠中心、2/2 |

20 个灰色中心参考命中 9 个（参考不确定度 5 px、匹配容差 7 px、时间容差 ±2 秒）。这些参考没有可靠的技能/施放者真值，部分可属于 Viper/Cypher/Harbor，配置直播段也包含无法判读或转播切换的画面。因此这项仅是中心诊断，不能作为 Omen 召回率。2 回合无可靠中心单列；没有制造全回合漏检率、误检率、重复实例率和归属错误率。这四项完整实例验收仍未通过，后续需可判读的逐实例来源标注。

## 工程验证与保护

213 项相关 Python 测试、54 项前端测试、TypeScript 和生产构建通过。真实 Edge 检查覆盖生命周期边界、低置信开关、点击中心与刷新、观测缺口持续显示、原视频跳转、导出与 API 一致、切换回合、1440/390 宽度和明暗主题。浏览器证据在本机 `exports/vod_enrichment/validation/omen-instances/`。

37 份人工日志、`272-m1` 留出文件以及历史参数 SHA-256 保持一致。未改写 RIB 原始回放；四图处理没有包含留出图。逐施放结果未发现同一个释放标记分给两次施放。工程测试通过不代表上述完整实例验收通过；生效/消散估算误差也没有实测真值。

运行环境缺少 LightGBM，胜率模型不可用；本次回放、烟位 API 和浏览器验收可用。

## 复现

```powershell
py -m src.vod_enrichment.omen_positions --workers 2
py -m src.vod_enrichment.omen_center_evaluate --launch --candidate
py -m src.vod_enrichment.omen_instances
py -m src.vod_enrichment.omen_instance_evaluate
py -m src.vod_enrichment.omen_instance_verify
py web/tests/verify_omen_instances.py --output exports/vod_enrichment/validation/omen-instances/browser.json
$testFiles = (rg --files tests -g 'test_omen*.py' -g 'test_smoke*.py' -g 'test_vod*.py')
py -m pytest $testFiles -q
```

前端在 `web` 目录执行 `npm test`、`npm run build`。原视频抽检图生成命令为 `py -m src.vod_enrichment.omen_instance_review --output <本机目录>`，只读取配置和源视频。不要覆盖冻结参考来改善成绩。
