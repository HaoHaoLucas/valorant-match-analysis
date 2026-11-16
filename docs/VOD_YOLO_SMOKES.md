# 全特工烟雾：YOLO 数据与实现状态

## 当前状态（2026-10-16）

**尚未完成全特工识别验收，也未切换现有 OpenCV/Omen 默认结果。**

- 原四图保留 3,102 张裁剪，新增 `134-m1` Haven（Clove / Jett）、`134-m2` Breeze（Astra / Jett）和 `1-m1` Fracture（Brimstone / Jett）共 891 张，合计 **3,993 张**。七图源阵容覆盖八位目标特工，见 `source-coverage.json`；这不是已标注实例覆盖。SHA256 只去除完全重复文件；相似帧须复核稳定实例 ID，图片数不是独立烟实例数。
- 源帧复核发现实际旋转小地图，新增逐帧规范地图轮廓检查。布局待核验帧可能包括旋转、隐藏或误拒；不得直接使用固定坐标变换发布落点，也不自动成为负样本。最新统计见 `layout-audit.json`。该门槛的误拒率和中心误差尚未独立验收。
- 系列赛 270、134、1 为训练，274 为调参验证。`272-m1` 保持独立留出，未导出预测预标注。冻结清单禁止同系列赛、同资产或同一原始视频的不同片段跨集合。
- 五类正式标签目前为 **1 张正样本、4 张负样本**；另有两个未完成草稿，均保持原状。新增独立单类烟体实验：480 张完整源图经 AI 视觉复核，312 张纳入冻结数据（262 训练、50 开发验证；270 个烟体框），168 张歧义图排除。已有实际微调的烟体 YOLO11s 权重；此实验不补写五类正式标签，不能计作已确认特工实例或独立人工验收。
- 独立 `.venv-smoke` 的 CUDA 已在 RTX 4060 Laptop GPU 验证。`pretrained/yolo11s.pt` 仍是 COCO 初始化权重；烟体实验实际训练权重由 `body-pilot/body-model.json` 单独登记。
- 已实现离线训练、ByteTrack 观测连接、像素中心精修、候选归属、缓存 sidecar、通用 API、复核 UI、冻结测试参考和逐特工指标门槛。模块可运行不等于视觉机制已验证。
- 下载超时后的本地片段已无损恢复：`epJwLq3KiQY` 前 5,303 秒覆盖 Haven、Breeze，`jYpSiMDLeP8` 前 3,201 秒覆盖 Fracture 前 10 回合。逐帧解码及时间连续性验证通过，保留原 `.part` 文件；恢复资产不冒充完整下载。地图和阵容已与 RIB 核对，整数时钟粗对齐保留 1,500 ms 不确定性，尚未核验准备阶段和精确技能时刻。`qrSxxMmqobg` 的远端区间下载仍失败，未纳入数据集。

所有生成物位于 `exports/vod_enrichment/yolo/`，原始 RIB JSON 不改写。当前数据审计以 `dataset-audit.json` 为准；训练环境检查见 `environment-check.json`。不要把这些未完成数据标为“全特工已完成”。

## 单类烟体模型交付

`body-pilot/` 是与五类训练、生产推理隔离的开发实验。训练使用系列赛 1、134、270，验证使用未参与训练的系列赛 274（Summit / Haven）。验证用于早停和权重选择，不是最终盲测；系列赛 272 未使用。输入是原生 1080p 视频的小地图裁剪，标签是可读、已展开的填充烟体，特工身份留空。冻结清单保留源帧时间、坐标变换、像素及标签摘要；位置误差只在裁剪原生像素上计算，没有将待校准变换发布为游戏落点。

```powershell
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_body_pilot train
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_body_pilot evaluate
```

- [开发验证报告](../exports/vod_enrichment/yolo/body-pilot/evaluation/report.md)：相同 50 帧上固定阈值 YOLO/OpenCV 的精确率、召回率、中心误差、负帧误检及分地图结果。
- [逐帧对照页](../exports/vod_enrichment/yolo/body-pilot/evaluation/review.html)：完整验证图、仅错误帧切换、源视频时间及预测 JSON。
- `body-model.json`：实际最佳权重位置、SHA256、参数、依赖、训练轮数及非有限数值检查；`frozen-dataset.json` 指向独立复制的数据和标签。
- `label-corrections-v2.json`：第一轮预测查看后发现参考框偏移，复查所有正样本并记录 46 项更正；原结果保存在 `round-1/`。本轮参考经过预测暴露，部分中心借助 OpenCV 提议核验，不能作为无偏人工中心精度基准。

标签由 Codex 检查源图，不是人工认证。无目标帧占 43.3%，同回合帧仍相关，270 个框不是 270 个独立烟实例。烟体实验不评估烟笼、技能身份、跨帧追踪或 RIB 条目归属，不能写入主 `candidate-model.json` / `active-model.json` 或触发默认检测器切换。

本轮实际训练 36 epochs，按当前开发参考，YOLO 检出 24/29 个烟体，精确率 85.7%、召回率 82.8%、匹配目标中心 P95 3.24px；OpenCV 检出 18/29 个，精确率 78.3%、召回率 62.1%。8 张差异帧已逐张检查，[错误复查](../exports/vod_enrichment/yolo/body-pilot/evaluation/error-review.md) 保留三处参考歧义与相邻源视频截图。该结果支持继续验证路线，尚不足以切换默认模型。训练中四轮出现过非有限验证损失；最佳权重和交付时全部 FP32 推理输出均有限，异常根因仍待定位。

### 分批人工核验训练图

`body-pilot/latest-review-packet.json` 指向可编辑页面；开发验证对照页也有“开始核验训练集”入口。第一批 30 张仅来自训练系列赛，覆盖 5 张地图：20 张已有烟体初标、5 张初标无烟、5 张先前不确定。初标不是人工真值，页面全部从“待核验”开始。

页面支持原图 1/2/3 倍放大、拖动画框、移动/四角缩放、坐标输入、删除、撤销、遮挡属性、可选实例 ID，以及确认有烟、确认无烟和不确定三种结论。每张附前后约 2 秒原生帧率小地图短片；逐帧解码校验预览时间与源帧一致，预览为重编码素材，精确框坐标以原始图片为准。完整视频链接保留源时间。

浏览器自动保存草稿，切图/刷新可恢复；编辑已确认标签会退回草稿。填写核验者，检查整张图后保存结论；不确定须说明原因。导出的 JSON 同时包含已记录复核和未完成草稿，可恢复备份。草稿不会被导入为正式标签。

```powershell
py -m src.vod_enrichment.smoke_body_review export
py -m src.vod_enrichment.smoke_body_review import PATH_TO_EXPORTED_JSON
# 下一批只取尚未人工核验、当前允许进入训练的画面，按地图分配并兼顾负样本和不同回合。
py -m src.vod_enrichment.smoke_body_review export --next --limit 30
# 当前剩余 177 张训练图可一次导出；页面支持分次保存和备份。
py -m src.vod_enrichment.smoke_body_review export --next --limit 200
```

导入检查批次、源图摘要、完整确认、坐标、人工复核者与时间；旧备份不能覆盖较新的修正。每次导入另存历史记录，维护 `body-pilot/human-reviews.json`；不改原 AI 标注、五类正式标签、RIB JSON 或冻结实验。下一次 pilot 训练导出时，人工矩形框覆盖对应 AI 初标；“不确定”整帧被排除，不作为负样本。

第一批 30 张已由用户核验并导入：23 张有烟、7 张无烟，12 张框发生变化，总框数由 31 改为 44。原先排除的 5 张均获得明确结论并进入新快照；训练图共 267 张、254 个框，其中 30 张已人工核验、237 张仍为 AI 初标。验证集仍为 50 张、29 个框。`human-review-batch-1-result.json` 保存导入汇总，`frozen-dataset.json` 指向新快照；当前 `body-model.json` 仍指向旧训练数据与权重，本轮尚未重训。用户关于疑似 Harbor 预选烟位置的说明保留为复核备注，不转写为已确认特工归属。

第二批 30 张已导入：25 张有烟、5 张无烟，15 张修改了框，总框数由 40 改为 51。累计人工核验 60 张；当前训练集为 267 张、265 个框，剩余 207 张为 AI 初标。验证集仍为 50 张、29 个框。第二批汇总保存在 `human-review-batch-2-result.json`，当前快照为 `datasets/bd803eca0ad3637abcb0`；模型尚未使用这些人工修订重训。未激活的 Cypher 部署装置不属于本轮烟体标签。

第三批 30 张已导入：27 张有烟、3 张无烟，16 张修改了框，总框数由 33 改为 50。累计人工核验 90 张；当前训练集为 267 张、282 个框，剩余 177 张为 AI 初标。验证集仍为 50 张、29 个框。第三批汇总保存在 `human-review-batch-3-result.json`，当前快照为 `datasets/95001822aedd220e7fa0`；模型尚未使用人工修订重训。

剩余 177 张已全部导入：105 张有烟、72 张无烟，68 张修改了框，总框数由 137 改为 184。当前训练集 267 张已全部人工核验（180 张有烟、87 张无烟），共 329 个框；快照为 `datasets/da98414cf1d0f4832272`，汇总在 `human-review-batch-4-result.json`。无小地图与头像遮挡的原始备注保留在人工复核日志中；无小地图不代表游戏里没有烟。模型尚未重训。

开发验证集单独导出：`py -m src.vod_enrichment.smoke_body_review export --next --split val --limit 200`。当前 50 张验证图仍需人工核验。导入根据包内 split 路由至 `validation-human-reviews.json`，与训练人工标签分开；冻结时仍只进入 val。既有训练包及导出 JSON 保持兼容，最终 test 不允许进入此流程。此验证集曾用于调参和预测对比，不能称为最终盲测。

2026-10-17：50 张开发验证图已全部人工核验并导入，28 张有烟、22 张无烟，17 张修改框，参考框由 29 增至 44。当前快照 `datasets/4617dfb90ec558989ce7` 含 267 张训练图 / 329 框及 50 张验证图 / 44 框，全部为用户核验后的标签。`validation-human-review-result.json` 记录导入，训练人工登记未被改写。旧模型元数据与评估保存在 `before-human-retrain-20261017/`。

旧 YOLO 的缓存预测在逐图像素摘要一致后，按新验证标签重新计分：TP/FP/FN = 27/1/17，精确率 96.43%、召回率 61.36%；OpenCV 为 22/1/22，精确率 95.65%、召回率 50%。见 `old-model-on-human-validation.json`。旧标签下的 82.8% 召回率不能与新参考直接比较。本轮重训使用 `train --no-amp`，关闭混合精度以规避旧轮次出现过的非有限损失风险；不能仅将结果变化归因于标注。最终盲测与默认检测器不变。

本次 FP32 重训已完成：40 epochs 早停，最佳 epoch 20，权重 `runs/yolo11s-body-b83/weights/best.pt`，所有训练记录与最终推理均有限。固定阈值下，新 YOLO 在相同人工验证参考上为 TP/FP/FN = 39/0/5，精确率 100%、召回率 88.64%、匹配框中心 P95 2.12px；旧 YOLO 为 27/1/17。5 个漏检位于 Haven 的 4 张图，主要可见人物图标重叠与淡烟。该集合仍是用于早停的开发验证，尚未达到独立八技能验收。详见 `human-retrain-report.md`、`human-retrain-comparison.json` 和 `evaluation/review.html`。23 项隔离环境测试通过，真实浏览器验证 50 张结果图、4 张错误帧筛选及 1440/390px 布局。

2026-10-17 单帧修订：用户通过聊天明确确认 `body-review-46cdfae573b0 (1).json` 中 `274-m2-r17-4338600` 的两个框版本。记录确认来源后仅导入该张；另 49 张和训练标签未变。新验证参考为 43 框，快照 `datasets/dbedd12cdb88275f3d1f`。缓存预测经像素一致性验证重新计分，新 YOLO 为 39/0/4（召回率 90.70%），旧 YOLO 为 27/1/16（62.79%），OpenCV 为 22/1/21（51.16%）。没有重训，最佳权重选择仍使用此前 44 框参考；不能把修订后指标视为独立验收。最新版入口 `latest-evaluation.json`，原始实验与指标保留。

工具验证：`py -m pytest tests/test_smoke_body_pilot.py tests/test_smoke_body_review.py -q`；真实浏览器交互验证：`py -m web.tests.verify_smoke_body_review`。后者只操作一次性浏览器 fixture，不写入人工标签登记。

## 安装与入口

PowerShell，从仓库根目录执行。锁文件对应已验证的 Windows Python 3.12 环境，不与 OCR 环境共用：

```powershell
py -3.12 -m venv .venv-smoke
.venv-smoke/Scripts/python -m pip install -r requirements-smoke-lock.txt
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_inventory
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_dataset export --count 3500
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_layout
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_review --split train --limit 50
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_review --split val --limit 50
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_review --drafts
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_review --maps 134-m1 134-m2 1-m1 --limit 50
```

`review-packets/*.html` 是本地离线标注页面：原生裁剪、视频跳转、矩形框、类别、稳定实例 ID、技能、阶段、队伍、遮挡和整帧完整标注确认。未完成草稿在切帧、刷新后保留；编辑已确认帧后须重新确认，旧标签不会继续导出。浏览器只生成下载文件，不能直接把预测写入正式标签。预标注须逐框核验，漏标须补齐；无法判断的属性留空。未完成帧不导出，明确的负样本为 `annotations: []`。

```powershell
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_dataset review PATH_TO_REVIEW_JSON
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_dataset audit
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_training
```

完整训练要求每特工训练/验证合计至少 100 个独立实例、五类视觉对象在训练和验证均有已复核样本。`--pilot` 仅用于四图开发实验，仍要求已复核的训练/验证正样本，不能通过正式发布门槛。不会用未复核帧充当负样本。

训练配置：YOLO11s、640、seed 42、最多 100 epochs、patience 20、batch 8，CUDA OOM 时依次重试 4、2。关闭 Mosaic、MixUp、翻转、强色相/饱和度扰动；轻微亮度变化、低概率 3×3 模糊和 JPEG 压缩。记录预训练与最佳权重 SHA256、依赖、冻结清单摘要、参数及 OOM 尝试。权重存储在生成物目录内。

每次训练读取 `training-datasets/<摘要>/` 内独立复制的图片、YOLO 标签和数据配置，同时保存 `training-manifests/<摘要>.json`。后续复核不能改动旧实验的输入；已有冻结图片或标签被修改时拒绝训练。测试标签、待复核框和浏览器草稿均不进入训练包。导出、复核、训练准备共用数据集写锁，避免长时间导出覆盖新标签。

恢复未完成下载的可读前段：

```powershell
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_source_recovery exports/vod_enrichment/media/VIDEO_ID.mp4.part --end-ms END_MS --source-url https://youtu.be/VIDEO_ID
```

该命令复制压缩视频流，不重编码；逐帧解码确认覆盖范围、无损坏帧和时间断裂后才注册独立资产，记录原始文件状态和输出 SHA256。失败产物保留为未验证文件，不发布为证据。原始视频与恢复片段保持同一数据集划分。

## 观测与归属

```powershell
# 开发阶段必须明确选择候选模型；默认入口只读取通过验收的 active-model.json。
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_yolo --maps 270-m1 270-m2 274-m1 274-m2 --model exports/vod_enrichment/yolo/candidate-model.json
```

五类可见对象为 `smoke_body`、`cage_body`、`moving_marker`、`deployed_device`、`astra_star`。星体本身不是烟。外观不能区分的灰烟不硬分特工类。

整回合 10 FPS 检索，目标数变化和技能事件附近使用原生 PTS 精查。ByteTrack 按视觉类别连接真实观测；插播、对齐段改变或超过 500 ms 缺口重置。预测框不作为额外观测。稳定段保留检测框中心或原生边缘精修中心；帧间离散程度不是测量误差保证。准备阶段仅在配置的有效视频范围内检索，缺失范围列入 sidecar 的 `preparation_casts_outside_video`。

归属取技能兼容、锁定阵容、经校准的队伍颜色及路径/装置证据的交集。路径根部还检查同位置同时刻的其他技能，不能仅因附近有一次烟事件就确认。目标数变化后的局部搜索、转播 HUD 门槛和几何参数仍需真实各特工样本校验。

| 技能 | 当前处理及验证边界 |
|---|---|
| Omen | 移动标记根部、停点与烟体证据；旧 Omen 数据/API 保留用于对照。 |
| Brimstone / Clove | 同时多点保留共同候选事件组，不按检测顺序强行一一分配；不以死亡状态排除 Clove。 |
| Astra | 接入实际 `nebula-dissipate`，`stars` 不算烟；星体与烟体保留不同轨迹。开烟/回收短烟的语义尚待源视频复核，不能自动声称已经分清。 |
| Jett | 不施加直线飞行约束；弯曲和快速展开的真实召回待补样本。 |
| Harbor | 注册选点/护盾机制；同一连续烟体的外观变化不独立产生施放。比赛补丁、护盾遮挡下的追踪仍待验证。 |
| Viper / Cypher | 允许准备阶段部署和较早事件，通过移动标记到装置再到烟体形成证据链。无事件语义或路径证据时只保留选手/候选，禁止自动确认具体条目。Viper 多次开启只有共同、实际观测到的部署关系才允许复用同一条目。 |

`yolo-smoke.json` 与旧位置 sidecar 分离。源视频、配置、对齐、颜色校准、相关处理代码或权重变化会使缓存失效。人工日志保留，冲突明确提示。API 只读已计算 sidecar，不启动视频解码或模型推理。

enrichment 新增：

- `smoke_locations.rows`：落点、选手、技能、可空 `cast_id`、完整候选/事件组、原生视频证据和起点联动。
- `smoke_casts`：逐条原始 RIB ID/技能名/施放起点、落点及未匹配原因，含准备阶段事件。
- `smoke_positions`：通用位置编辑集合，复用 corrections 的修正和撤销机制；不覆盖旧 `smoke_position_candidates`。

`detection_confidence`、`position_quality`、`association_confidence` 分开；没有标定的置信度为 null。`center_dispersion_native_px` 仅描述观测波动。Viper/Cypher 等 `cast_link_status=needs_semantic_review` 仍保持具体条目未知。

2026-10-17 按用户指定规则调整 Omen：时间唯一 **或** 可见路径关联唯一事件，满足任一项即可关联具体 `dark-cover`，不再强制同时具备路径、队伍颜色和 ≤250ms 对齐。时间分支以首次观测为基准，沿用向前检索 30 秒、允许事件晚于名义观测 2 秒（现有对齐误差更大时采用该误差）的窗口；这是可追溯的检索规则，不是技能持续时间。不能忽略其他兼容技能候选来人为制造 Omen 唯一性。路径分支要求已有证据把路径、烟体和具体事件连接起来；仅在附近出现一条路径不算。多个候选不取最近项。

接口 `smoke_locations` 标明 `attribution_policy_version=omen-time-unique-or-path-1`，位置的 `association_basis` 区分 `time_unique`、`path`、`manual`；规则结果保留未标定置信度。允许同一次施放关联多段观测记录，不将碎片数量当作施放次数。人工修正、未解决输入冲突和其他技能的规则保持优先或原状。此规则直接处理已离线提取的候选，不触发 API 视频推理；原始检测缓存和人工日志不改写。

## 冻结测试与发布

### 先整理烟实例，再关联施放

`smoke_instances` 离线读取已有检测缓存和完整追踪观测，不重跑 YOLO，不用 RIB 事件或归属结果决定是否合并。默认先处理公开的六回合：Split R2/R3、Breeze R2、Summit R14、Haven R16/R21。

```powershell
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_instances
# 续跑指定公开回合
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_instances --rounds 270-m1-r3
```

自动合并要求：同一有效画面区间、间隔不超过 500ms、原生中心相距不超过 5px、端点检测框 IoU ≥0.55、宽高比例均 ≥0.65；间隙内每个已采样帧必须存在唯一相容的实际检测。合并前后方向均需唯一，整个合并组的中心也不能通过连续小偏移漂移到另一处。没有检测、多个目标、同时重叠、转场、同点重现或较长缺口先分开，5 秒内的近似关系作为待核验线索保存。检测框相似不等于完整轮廓相同，也不证明目标本身一定是烟。

产物 `smoke-instances.json` 独立保存成员 ID、原始位置摘要、检测缓存摘要、规则版本、合并依据及可能同一实例的关系。API 仅读取该产物，先聚合观测，再运行 Omen“时间唯一或路径”规则。实例以首次观测作匹配起点，后续片段不能把后来的施放事件当成原点；重复开启不会仅凭同点自动合并。

`smoke_locations` 增加 `raw_position_count`、`instance_count`、`instance_grouping`，每行带 `instance_id`、`member_position_ids`、`observed_frame_count` 和 `possible_same_instance_ids`。旧片段深链接仍可定位实例，页面能切换原始片段进行修改，导出同时包含实例结果和原始 `smoke_positions`。任何成员被修改或删除后，相应合并暂停，修改结果保留；撤销后可恢复原分组。来源或规则变化使实例缓存失效，不重新解释旧合并结论。

24 个参考回合在完整源参考冻结前禁止实例处理；正式开发评估解封后也先整理实例，再计算指标。首批源帧对照只用于开发诊断，不能代替完整回合枚举，更不能把合并后的候选数量宣称为真实烟数。

### 四图圆形烟区开发试跑（2026-10-17）

范围按小地图显示形状确定：包括 Cypher 烟笼；未展开的装置、星体和移动标记只提供线索，烟墙和 Viper 大招不算目标。本轮使用 `body-pilot/body-model.json` 已有单类权重，仍兼容按声明顺序映射的五类模型。通用 COCO 权重和摘要不符的权重均被拒绝，默认模型不变。

```powershell
# 冻结 96 配置回合及每图 1/6/12/13/18/末回合，共 24 个完整源视频参考窗口
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_trial freeze
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_trial run
# 单回合续跑，其他回合保留
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_trial run --rounds 274-m2-r4
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_trial report
```

产物在 `exports/vod_enrichment/yolo/circle-trial/`：`run.json` 为逐回合状态；`processed/` 为 72 个公开开发回合；`sealed/` 为 24 个源视频参考回合的封存预测。公开候选接入原 enrichment API 和回放页面。`report.md`、`report.json`、`issues.json` 记录运行问题及覆盖缺口，位置记录数可能包含误检与轨迹碎片，不是烟实例真值。没有小地图、转场、未解码窗口和准备阶段事件落在视频外分别保留原因，不能作为负样本。

先在 `circle-trial/reference.html` 完整查看源视频，列出原生中心、可见起止时间及可空归属。每回合确认所有可用区间均已看完后保存，导出 `circle-source-reference.json`；浏览器支持保存草稿及恢复导出备份。不要先查看这 24 个回合的新模型预测。原有单帧参考不能替代此次完整枚举。

```powershell
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_trial import-reference --reference <downloads>/circle-source-reference.json
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_trial evaluate
```

导入拒绝不完整的 24 回合、窗口摘要不符、已暴露预测、无效坐标时间及归属矛盾。评估先检查冻结视频、配置和时间对齐是否仍一致，再读取封存预测。自动指标排除人工修正；未知归属参考单列，重复/碎片预测计入额外预测。当前粗时间对齐的误差上限为 1500ms；Omen 使用上述“时间唯一或路径”规则，其余技能保持既有门槛。旧 Omen 路径失效时保留失效状态，不套用旧证据。

原生检测缓存与产物都带输入指纹。位置 ID 碰撞修复保留原 ID，仅对碰撞记录增加轨迹摘要；一次性缓存复用收据位于 `circle-trial/provenance/id-fix-cache-reuse.json`，验证仅此代码变更、旧指纹及每份原始观测摘要后重建产物，不重新使用旧处理结论。

这批是开发诊断，覆盖 Omen/Viper/Harbor/Cypher 的实际效果仍须完整参考测量；烟笼训练覆盖不足不能用原单帧烟体指标掩盖。未导入完整参考时，不输出准确率，不发布默认模型，也不宣称八特工验收完成。

测试参考需先看源视频、完整枚举声明时间窗内的可读实例，并记录原生 1080p 中心、稳定实例 ID、特工、可空具体条目及边界场景。`prediction_exposed` 必须为 false；每地图必须在冻结划分中属于 test。冻结后不可改写标签或参考，holdout 推理会检查已冻结窗口。

```powershell
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_evaluation freeze SOURCE_ONLY_REFERENCE_JSON
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_yolo --maps TEST_MAP_IDS --model exports/vod_enrichment/yolo/candidate-model.json
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_evaluation export --maps TEST_MAP_IDS --output exports/vod_enrichment/yolo/test-predictions.json
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_evaluation evaluate exports/vod_enrichment/yolo/test-predictions.json
.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_evaluation promote exports/vod_enrichment/yolo/test-predictions.json
```

八类分别要求至少 30 个实例、两场独立系列赛、5px 内落点召回率 ≥90%、具体条目正确率 ≥95%、唯一可归属参考的自动覆盖率 ≥80%、中心误差 P95 ≤5px。错误自动归属的额外预测也进入精确率分母；未知参考条目不虚构真值。测试导出拒绝人工修改后的预测。还必须覆盖同时多烟、同点连续、双方同特工、反复激活、遮挡、插播和准备部署。试验模型不能发布，`promote` 重算指标而不信任已有文件的 passed 字段。

最终测试不用于补样本或调参；所有迭代先在开发验证集进行。单类烟体已执行 YOLO/OpenCV 同素材开发对比；实际八类指标及补充素材的机制验证仍未完成。

## 已验证的软件范围

- 2026-10-19 Omen 连续片段标注与两类辅助模型准备见 [VOD_OMEN_SEQUENCE_REVIEW.md](VOD_OMEN_SEQUENCE_REVIEW.md)。已选 60 次施放、41 段视频；新增标签须用户核验后才能训练。路径时间一致性、逐事件覆盖与未来候选过滤已调整；新遮挡模型及全流程重跑尚未完成。

- 2026-10-18 追踪/布局修复：`smoke-yolo-3` 的 ByteTrack 关联按最后一次实际观测的 PTS 过期（500ms），不再让混合 10 FPS / 原生帧的更新次数决定保留时间。库内帧数超时禁用；无效画面、区间切换、真实长缺口仍会重置，不输出预测位置。
- `smoke-layout-2` 保留原校验，并允许分布在固定地图轮廓上的实际边缘证据恢复被背景纹理影响的帧；要求足够的覆盖、空间分布和相对邻近偏移的匹配优势。没有跨帧沿用“上一帧有效”的兜底。旋转、空白、随机纹理与部分消失需继续拒绝。
- 圆形烟区公开回合的离线试跑会先刷新 Omen 路径，再计算 YOLO 输入指纹，并在发布观测后离线整理烟实例。当前路径已经验证的唯一条目证据沿“路径端点 → 烟体”保留，不因起点遮挡而重新要求首次可见点恰好等于 RIB 施放起点。过期路径与跨区间端点不参与归属。
- 本次六回合重跑、旧产物副本和逐条比较保存在 `exports/vod_enrichment/yolo/circle-trial/pipeline-repair-20261018/`。仍使用原模型权重；软件修复不等于独立烟体/归属准确率验收。其他版本的缓存会明确过期，不冒充新流程产物。

- 2026-10-17 圆形烟区试跑：通用环境相关后端回归 357 通过、2 项 Ultralytics 测试跳过；独立视觉环境当前模型接入/追踪/试跑专项 36 项全部通过。前端生产构建通过，实际 API 读取及隔离 fixture 的修正、撤销、JSON 导出、视频跳转、1440/390px 明暗主题检查通过。
- `py -m web.tests.verify_smoke_circle_reference` 验证 24 个源视频窗口、实际视频播放、中心与时间填写、刷新保存、取消完整核验后的失效、导出、越界区间拒绝及 1440/390px 布局。测试草稿在独立浏览器中，未导入参考，不是识别精度验收。

- 2026-10-16 相关后端回归：362 通过，1 个需要 Ultralytics 的测试在通用环境跳过；本轮隔离视觉环境的烟体实验、人工复核、YOLO 与验收模块共 54 项通过。新增校验涵盖框/中心一对一计数、原生像素误差、冻结标签篡改拒绝与预测暴露记录保留。
- 上轮前端 59 项测试与生产构建通过；本轮未改动 React/API 页面，未重跑该构建。单类实验的静态对照页另以真实浏览器检查 1440/390px 布局、全部 50 张图加载和错误帧筛选。
- `py -m web.tests.verify_smoke_yolo`：真实 API 无 YOLO 数据时保留 RIB 记录；隔离浏览器响应验证修正/撤销、导出、深链接、原视频实际跳转、1440/390px 明暗主题布局及离线复核页。还验证草稿刷新/切帧保留、编辑后禁止导出旧标签、恢复视频实际播放及 380px 原生裁剪。正例是明确的 UI fixture，未写入真实复核日志，不构成模型验收。
- 本机启动 API 的通用 Python 环境缺少已有胜率模块的 `lightgbm`；其接口返回 503，回放和 enrichment 仍可使用。此处没有更改已有胜率环境。

模型和机制依据：[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)、[Riot Harbor 11.10 更新](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-11-10/)、[Riot Astra](https://playvalorant.com/en-us/agents/astra/)。官方说明不替代本地 RIB 事件语义与视频证据。
