# Omen 原生小地图动画补充

本流程使用已取得的原始比赛转播视频，追踪彩色烟标记的连续移动，再独立检查到达后的灰色烟体。RIB 时间、施放位置与观测落点分别保留。2026-09-25 完成四张开发／回归地图、96 回合的增量处理；272-m1 未运行预测。

## 已落地的流程

`utility_workflow` 依次运行现有扫描、静态烟恢复、Omen 动画追踪、烟体恢复及回放 sidecar 发布。`--omen-only` 仅复用现有视频对齐和视觉结果，执行 Omen 两阶段处理及回放发布。缓存位于 `storage.local.json` 配置的 C 盘目录；已有大招点数不重新识别。

```powershell
.venv-vod/Scripts/python -m src.vod_enrichment.utility_workflow --maps 270-m1 270-m2 274-m1 274-m2 --omen-only --workers 2 --output exports/vod_enrichment/reports/omen-workflow.json
.venv-vod/Scripts/python -m src.vod_enrichment.omen_report
```

可加 `--rounds 2 3` 处理指定回合。地图串行、最多两个回合并行。素材、对齐和识别版本变化使对应缓存失效；中断后使用相同命令续跑。

- `omen-flight.json`：源 PTS 路径、连续采样、颜色标定、候选关联、到达范围。
- `omen-endpoints.json`：到达后烟体拟合、首次可见范围、未知原因；无生效区间自动填充。
- `visual.json` / `attribution.json`：几何与身份分别发布，人工修正最后覆盖。
- 重复的旧视觉片段合并为稳定主 ID，并保存 `id_aliases` / `legacy_ids`。多条到达竞争同一视觉记录或涉及独立生效区间时保留冲突。
- 回放烟详情可查看原生路径、到达时间窗、烟体首次可见时间窗，点击采样或定位按钮同步原视频；旧 ID 深链接仍可打开主实例。

## 本次覆盖结果

| 地图 | 回合 | 动画片段 | 关联到的不同施放 ID | 有归属和烟体几何的动画实例 |
|---|---:|---:|---:|---:|
| 270-m1 | 28 | 65 | 55 | 20 |
| 270-m2 | 24 | 0 | 0 | 0 |
| 274-m1 | 21 | 20 | 10 | 5 |
| 274-m2 | 23 | 30 | 24 | 6 |
| 合计 | 96 | 115 | 89 | 31 |

270-m2 没有 Omen 施放记录。115 条路径包含重复或不完整片段，不等于 115 颗烟。65 个已观测到达中，36 个具有连续烟体观测，其中 5 个归属未明确，31 个发布为自动归属实例；另 29 个到达后的烟体证据不足。31 个动画实例可能替代旧扫描结果，不能称作净增 31 个。

结合其他原有识别方法，自动层共有 46 个已归属烟组，其中 Omen 为 41 个；应用既有人工修正后分别为 48 和 42 个。逐回合原视频证据、自动／修正后差异及未知项见 `exports/vod_enrichment/reports/omen-coverage.json`，摘要见同名 Markdown。

## 验证与限制

### 距离与延迟诊断

```powershell
.venv-vod/Scripts/python -m src.vod_enrichment.omen_distance_audit
```

只读取四张开发地图的有效动画与烟体缓存，输出 `reports/omen-distance.json` 及 Markdown。分别保存 RIB 施放到动画到达、动画到达到烟体出现的时间窗，以及施放源点到到达点的投影距离和观测速度；不修改识别结果、人工记录或 RIB 时间，不处理 272-m1。

2026-09-27 检查覆盖 96 回合、115 条路径，其中 58 条具有唯一施放、到达及可用速度。270-m1 的较近／较远两组到达延迟中位数分别约为 0.658／1.023 秒，但全部样本仍有 ±1500 ms 对齐误差。现有关联已使用运动速度回推被遮挡的出发段，因此这里存在选择偏差，不能作为独立验证或用来标定速度。距离为各图原生小地图像素，不是世界坐标米数；距离除以速度仅估计飞行部分，不能替代展开时间或生效时间。

生成的地图补充数据、视频及大型二进制导出均保持本地并由 `.gitignore` 排除；视觉缓存继续使用 C 盘配置。忽略规则不会自动取消已跟踪文件，检查 Git 时仍须限定路径，避免大型文件触发 LFS clean filter。

### 按距离计算到达时间

`omen_arrival.py` 将距离直接用于正向计算：`预计到达行动时间 = RIB 施放行动时间 + 距离 / 速度`。距离和速度使用同一视频小地图坐标单位；速度由原生移动轨迹测量，并换算直播段的时钟速率，不把历史补丁中的游戏单位速度直接当作像素速度。Riot [2.0 补丁说明](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-2-0/)明确说明远处的烟需要更长时间到达。

本轮距离修正范围仅包括 Omen `dark-cover` 与 Harbor `cove`，由 `distance_timing_scope` 明确列出。Omen 已启用，Harbor 独立模型尚待接入，不借用 Omen 的速度或轨迹。官方 [11.10 补丁](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-11-10/)已将 Cove 改成选点施放、再次激活添加护盾，2026 年样本不能沿用旧版投掷模型。其余烟不加施放者到目标点的距离补偿，但保留各自部署、开启、展开和生效过程；不加距离补偿不代表延迟为零。

现有 enrichment GET／corrections POST 返回值新增 `omen_arrivals`。这一派生结果读取当前已应用人工修正的数据，不写回 RIB、动画观测或生效区间。每条记录保留 `path_id`、候选 `cast_id`、距离、速度、飞行耗时、预计行动时间／源视频时间，以及独立的视频观测到达范围。多个候选分别计算，不因某条更接近观测就自动修改归属。

前端烟实例详情展示计算结果，可定位预计到达帧，与观测到达和首次烟体画面比较。未观测到目的地或轨迹断裂时保持未知；跨越剪辑不外推视频时间。预计视频范围分别计入时钟误差与模型匹配容差，后者未经独立精度标定，不是统计置信区间。计算暂以 RIB 施放事件为发射时刻（`release_offset_ms=0`）；展开与开始遮挡仍独立记录。

```powershell
.venv-vod/Scripts/python -m src.vod_enrichment.omen_arrival
py -m pytest tests/test_omen_arrival.py -q
```

只读批处理报告保存至 `reports/omen-arrival.json`。四图 96 回合当前有 60 条候选到达推算、44 条因观测不足保持未知；这些是路径与候选施放的计算记录，不是新增已确认烟实例。272-m1 不运行预测。计算不触发原视频重扫或缓存失效。

距离计算接入后通过 83 项相关 Python 测试、49 项前端测试及生产构建。真实 Edge 检查通过预计到达／观测到达／烟体出现的原视频定位、深链接刷新、逐帧步进和明暗主题下 1440／390 像素布局；结果在 C 盘工作目录 `qa/omen-arrival-browser.json`，不计作识别精度验收。

2026-09-28 到达差值复查：原 60 条候选包含 2 条归属有歧义的记录。`arrival_residuals` 现在同时报告全部候选、已自动解析归属和未解析归属三组，按原归属状态分组，不按差值大小筛选。全部候选最大差值仍为 846.650 ms；58 条已自动解析归属的记录中，最大为 492.275 ms、P95 为 342.097 ms。两组都是内部比较，尚无独立准确率结论。

最大差值对应 `274-m1-r12-e795` 的候选路径 `omen-flight-328a0f2ddb35f0ce711c`。原始关联的 `source_checked=false`、选手与 cast 未解析。已观测飞行末段只有约 21.5 px／0.25 s：前约 0.10 s 移动约 18 px，后段接近停住的小幅漂移仍混入测速，得到约 78.06 px/s。将这个末段速度外推至 191.13 px 全程，产生 2448.61 ms 飞行估计，预计视频 1329098.57 ms，观测到达中点 1328251.93 ms。该轨迹需要恢复更长的运动段、分离运动与停稳阶段，并复核关联与时钟；不能将其作为已确定归属烟的精度样本。统计分组修正未改变原始预测或消除测速问题。

```powershell
py -m pytest tests/test_omen_report.py tests/test_omen_workflow.py tests/test_omen_flight.py tests/test_vod_enrichment.py tests/test_smoke_stationary.py tests/test_vod_utility_temporal.py tests/test_skill_events.py -q
cd web
npm test
npm run build
cd ..
.venv-vod/Scripts/python web/tests/verify_omen_flight.py --channel msedge
```

已通过 76 项相关 Python 测试、48 项前端测试和生产构建。真实 Edge 检查使用现有 API 与原视频，验证旧 ID 深链接及刷新、路径坐标、不重复实例、三类证据定位、逐帧步进、观测前无烟体、明暗主题和 1440／390 像素布局。浏览器报告默认保存到 C 盘视觉缓存工作目录的 `qa/omen-browser.json`。

恢复运行测试确认动画／烟体阶段命中缓存、发布 generation 不变、9 份人工修正日志逐字节不变。合并后的旧 ID 修正及撤销另有临时目录中的测试覆盖。

这仍是自动推断，尚未完成隐藏预测的独立参考验收。动画停止不代表开始遮挡，灰色烟体也不自动成为生效区间。原生帧率能缩小视频内边界范围，但目前回合对齐仍可能有约 1.5 秒误差，不能据此声称达到 0.1 秒时间精度。圆形烟轮廓为拟合结果，空间精度待测。无观测不表示烟不存在；不固定扣除一秒，不将施放源点当作落点。
