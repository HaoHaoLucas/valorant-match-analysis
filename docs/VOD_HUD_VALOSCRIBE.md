# Valoscribe HUD 候选试接入

**赛后实际使用入口已升级为 [多来源辅助分析](VOD_HUD_ASSISTED.md)**：结合 VLR、RIB 和视频补阵容、绑定稳定身份、补大招分母及检查冲突。下文保留纯视频候选分支的说明与原始结果。

已接入固定版本 Valoscribe 的 HUD 裁剪、行动阶段特工模板、技能点和大招环检测，并用已有 PaddleOCR 环境读取视频中的姓名。当前为离线候选工具；没有训练模型，没有读取匹配 RIB 或 VLR 名单，没有把候选写进阶段 0 的独立输入或参考。

## 本地入口

首批运行：`d53a56a81015e1b87665`。

- [HUD 候选核验页](../exports/vod_enrichment/trajectory/hud-candidates/d53a56a81015e1b87665/review.html)：源画面、十个 HUD 槽位、原始候选、修订和草稿恢复。
- [候选报告](../exports/vod_enrichment/trajectory/hud-candidates/d53a56a81015e1b87665/report.md)：数量与弃权情况；准确率保持未评估。
- [阶段 0 独立核验说明](VOD_TRAJECTORY_STAGE0.md)：原无预测提示流程继续保留。

看过候选的样本要记录暴露。此页导出为 `hud-assisted-review-1` / `assisted_hud_correction`，`independent_reference=false`；不能交给阶段 0 的参考导入命令。人工修订可作为后续输入适配的依据，目前不自动绑定稳定选手 ID，不自动完成 `setup.html` 的核验。

## 复现

在仓库根目录执行：

```powershell
py -m src.vod_enrichment.valoscribe_backend fetch
.venv-vod/Scripts/python.exe -m src.vod_enrichment.hud_candidates --batch exports/vod_enrichment/trajectory/stage0/9a0743834e8c36624b2c --limit 10
```

`fetch` 只下载锁定的代码、头像模板、坐标配置及许可证到 `exports/vod_enrichment/dependencies/valoscribe/<commit>/`，逐文件校验 Git blob 摘要。不安装整个上游包、不运行其网站抓取或事件补全流程。

姓名 OCR 使用 `.venv-vod` 已安装的 PaddleOCR，指定本机缓存中的 `PP-OCRv5_mobile_det` 与 `en_PP-OCRv5_mobile_rec`。只运行视觉检测器时可以使用：

```powershell
py -m src.vod_enrichment.hud_candidates --batch exports/vod_enrichment/trajectory/stage0/9a0743834e8c36624b2c --limit 10 --ocr none
```

- `--split train|dev|both`：默认两个来源。272 留出不参与此试验。
- `--limit N`：每个来源取既有 seed-42 随机帧清单前 N 项；在识别前固定，不能根据输出挑选样本。
- `--layout PATH`：替换布局配置；当前只支持原生 1920×1080 行动阶段 HUD。
- `--output DIR`：独立候选运行根目录。

每次运行先验证阶段 0 批次和源视频完整摘要，再从已校验清单中的源文件按真实 PTS 解码；不以导出的 JPEG 作为识别输入。运行身份包含上游版本、布局、源清单、抽样、代码、依赖版本与 OCR 模型摘要。相同输入恢复已有结果；配置变更建立新目录，旧运行保留。

## 字段含义与适配边界

| 字段 | 当前行为 |
|---|---|
| 姓名 | 从十个姓名 ROI 拼图 OCR；保存原文与原始分数；不使用比赛名单纠错 |
| 特工 | 使用上游 23 个行动阶段头像模板，分数 ≥0.7 且第一、第二候选差 ≥0.08 才输出；缺模板允许未知 |
| HUD 布局 | 至少六个槽位通过头像门槛才作为行动 HUD 候选；这只是启发式门槛，不能证明画面为直播而非重播 |
| 大招点数 | 保存上游原始读数；屏蔽满环硬编码 7 点。分母未核实时满环仅输出 `ready=true`，零环与缺环保留未知 |
| 技能点 | 保存归一化槽位上的亮点计数。右侧槽序沿上游交换逻辑；尚未核验槽位对应的具体技能名称 |
| 卡片不可读 | 无明显彩色生命条等情况不输出技能或大招点数；这不是死亡判定 |
| 稳定身份和生命 | `player_uid/team_uid=null`、`life_state=unknown`；屏幕槽位不作为稳定身份 |
| 置信度 | 上游匹配分数和 OCR 分数仅作排序/门槛，校准概率为 null |
| 事件 | 不把技能点下降写成施放事件；不判断烟落点、技能生效区间或大招开启时刻 |

上游 `UltimateInfo` 的点数范围为 0–8；超过范围的校验失败会记录原因并弃权，不能截断成 8。当前没有使用它的旧版本特工费用表去补分母。零环、死亡 HUD、未知特工、重播、暂停和新布局需要继续补参考；与本仓库 `rings.py` 的同素材独立评分仍待完成。

## 首批结果

下表为旧版 `d53a56a81015e1b87665` 的历史结果。2026-10-22 根据开发冲突画面修订了卡片门槛：限定红/青血条色相，检查横向连续长度、起点及上下背景差异，并要求血量数字区域存在亮色字符。允许短血条通过；无血条仍不直接判死亡。逐项证据保存于 `health_bar_evidence`，不是血量 OCR 数值或校准概率。新版已使用开发集案例做修复，不能沿用首批“未根据开发输出调规则”的独立性描述，最新结果见 [多来源分析](VOD_HUD_ASSISTED.md)。

两个来源各 10 张固定随机帧，共 200 个选手槽位、600 个技能槽位：

| 来源 | 姓名候选 | 特工候选 | 大招点数候选 | 技能槽点数候选 |
|---|---:|---:|---:|---:|
| 270-m1 / train | 90/100 | 79/100 | 43/100 | 255/300 |
| 274-m2 / dev | 100/100 | 80/100 | 43/100 | 216/300 |

这些是输出覆盖数，不是正确数；大招点数分母为 null，不能解释为完整进度。训练来源有一帧未通过布局门槛，整帧弃权。开发来源采用相同布局与门槛，没有根据开发输出重调阈值。试跑没有独立 HUD 真值，不能报告识别准确率或声称阶段 0 已完成。

## 验证

```powershell
py -m pytest tests/test_hud_candidates.py tests/test_trajectory_stage0.py -q
py -m web.tests.verify_hud_candidates --run exports/vod_enrichment/trajectory/hud-candidates/d53a56a81015e1b87665
```

契约测试覆盖满环硬编码屏蔽、零/缺环、低分与歧义弃权、姓名 ROI 跨行、同源划分、留出排除、布局边界、依赖篡改、实际空白帧、恢复执行和配置版本。浏览器检查覆盖真实证据图、草稿保存/恢复、修改后撤销核验标记、辅助导出、跨版本恢复拒绝及桌面/手机宽度。QA 数据仅保存在候选运行 `qa/`，不导入人工参考。

## 上游与许可

截至本轮核查的固定版本，还提供以下模块；“上游已有”不表示本仓库已经接入：

| 能力 | 上游实现 | 本仓库状态与接入要求 |
|---|---|---|
| 击杀栏 | `KillfeedDetector` 匹配击杀者/受害者特工头像与攻守方，返回多组候选 | 尚未接入；需适配行坐标/头像尺度、唯一身份对应、连续帧首次出现和去重，并与 RIB 核对。稀疏随机帧无法覆盖全部击杀，显示时刻也不等于精确击杀时刻 |
| 血量、护甲 | `TemplateHealthDetector`、`TemplateArmorDetector` | 尚未接入数字读取；当前仅检查血条及血量字符的存在。数字模板也需验证当前字体/尺度，缺数字不能当零 |
| 回合时间、比分、爆能器 | `TemplateTimerDetector`、`TemplateScoreDetector`、`TemplateSpikeDetector`、`RoundDetector` | 尚未接入；适合建立视频独立锚点，需区分买枪、正常倒计时、下包后和重播 |
| 经济、买枪阶段技能/大招 | `TemplateCreditsDetector` 与 `Preround*Detector` | 尚未接入；使用另一套布局，不能套用当前行动阶段卡片坐标 |
| 事件生成与阶段跟踪 | orchestration 状态管理 | 未整体启用；点数下降、画面缺失或片尾补全属于推断，不能自动升级为已观察事件 |

源码依据：[击杀栏实现](https://github.com/SphinxNumberNine/valoscribe/blob/0a4cd1d55cb1df524fe587f39446daa81fdd4e86/src/valoscribe/detectors/killfeed_detector.py)、[检测器注册表](https://github.com/SphinxNumberNine/valoscribe/blob/0a4cd1d55cb1df524fe587f39446daa81fdd4e86/src/valoscribe/orchestration/detector_registry.py)。README 泛称 OCR 击杀栏，但此固定版本的该检测器实际采用头像模板匹配；不能承诺直接读出姓名、武器和爆头标记。优先扩展血量读数与计时器，再接连续击杀栏，可同时改善生命状态核对和视频/RIB 对齐。

上游：[SphinxNumberNine/valoscribe](https://github.com/SphinxNumberNine/valoscribe)，固定提交 `0a4cd1d55cb1df524fe587f39446daa81fdd4e86`。

依赖清单见 [valoscribe.lock.json](../src/vod_enrichment/valoscribe.lock.json)。本地 [HUD 配置](../src/vod_enrichment/hud_americas2026.json) 派生自上游 `champs2025.json`；代码和布局配置的 MIT 版权声明见 [VALOSCRIBE_LICENSE.txt](../src/vod_enrichment/VALOSCRIBE_LICENSE.txt)。下载的原始文件保留不改，兼容处理在本仓库适配层完成。
