# 赛后 HUD 多来源分析（2026-10-22）

实际赛后分析默认使用 VLR 逐图阵容、RIB 回放与视频 HUD 相互核对。`video_only` 保留为独立评估分支；实际使用不要求所有字段都由视频重新识别。多来源一致只表示已检查的来源一致，不能当作独立识别准确率。

连续 HUD、时间、生命状态、击杀和资源的 v2 离线流程见 [Valoscribe 整图赛后接入](VOD_HUD_FULL_INTEGRATION.md)。以下保留原 v1 单帧多来源流程说明；旧输入及七条用户修正继续兼容。

## 使用入口

当前批次 `0c24d0f6c84403aa51e4`：

- [赛后分析页面](../exports/vod_enrichment/trajectory/assisted/0c24d0f6c84403aa51e4/review.html)：完整逐图阵容、HUD 稳定身份、点数、生命状态和冲突筛选，可下载完整 JSON。
- [完整分析输入](../exports/vod_enrichment/trajectory/assisted/0c24d0f6c84403aa51e4/analysis-input.json)：版本 `post-match-assisted-input-1`，模式 `multi_source_assisted`。
- [覆盖与冲突报告](../exports/vod_enrichment/trajectory/assisted/0c24d0f6c84403aa51e4/report.json)。

这是独立的赛后分析输入，不用导入 `setup.html` 的纯视频契约。阶段 0 的人工参考与旧候选运行保持不变；本页不提供修改原始数据的操作。用户现已确认 Asuna 的全部七处 RIB 生命冲突，均采用各自视频帧的存活状态；本批次待核对冲突为 0，生命未知为 76。旧版 a4f38693fd21d5a9ac18 和原始候选 d53a56a81015e1b87665 保留，未覆盖。

当前未知构成：40 个槽位来自 4 张无游戏 HUD 的现场镜头（已查看原图）；36 个槽位因为预设 ±1500 ms 对齐窗口内出现 RIB 生死状态变化，无法确定当前帧位于变化前还是后。未知表示当前合并规则没有给出确定值，不代表这些记录都错误。

## 已完成的接入

1. 从对应 VLR 比赛页读取指定地图阵容，排除 All Maps 和当前俱乐部阵容；校验地图序号、地图名、双方队伍和比分。HTML 内容按摘要保留快照，可离线复现。
2. 用 RIB 稳定选手 ID 对接 VLR 姓名、队伍与特工。RIB 和 VLR ID 分别保存；队伍身份不依赖 HUD 左右位置或攻守。
3. 将 HUD 姓名对应到名单，显式记录 `Cryo → Cryocells` 的视频别名。轻微 OCR 错字仅在同侧已有至少三个明确队友、特工一致且候选唯一时补匹配；重复身份、混合队伍和来源矛盾保留冲突。
4. 缺失的特工识别由两站一致的本图阵容补足。原始视觉候选保存在 `raw_hud`，不会伪装成头像模型识别成功。
5. 复用既有视频大招环标定，补充同图选手所需点数，并与原 Valoscribe 读数比较。几何只在选手仍处于已标定槽位时复用；检测器意见不同则弃权。标定仍是候选依据，保留标定时刻与分数。
6. 按现有分段时间映射读取 RIB 生命变化。误差窗口中出现生命变化时输出未知；RIB 死亡与 HUD 活跃卡片不一致时列入冲突。
7. 导出六个样本回合的 RIB 技能施放事件及候选视频时间窗口。事件保留 RIB 来源、行动时钟、施放者与施放位置；效果位置为空，不把 HUD 点数变化直接转成施放事件。

## 当前结果

以下为六处新增差异尚未被用户确认时的历史检查结果（`08ebaedff41d864a5ece`）；当前版本已按后续用户确认解决全部七处。

沿用 seed-42 固定清单，扩大到两个来源各 50 张随机帧，共 100 张、1,000 个选手槽位（比旧批次新增 80 张）；覆盖两张地图各 R2/R13/R17，不根据输出挑帧：

| 来源 | 阵容一致 | 已绑定 HUD 槽位 | 补足特工字段 | 大招点数带分母 | 生命状态可确定 | 冲突槽位 |
|---|---:|---:|---:|---:|---:|---:|
| 270-m1 / Split | 10/10 | 470/500 | 56 | 422/500 | 460/500 | 0 |
| 274-m2 / Haven | 10/10 | 490/500 | 98 | 339/500 | 458/500 | 6 |

以上是可用字段数与来源一致情况，不是正确率。270-m1 有三帧、274-m2 有一帧未通过 HUD 布局门槛，共 40 个槽位未绑定。生命未知共 82 个槽位：40 个身份未绑定、36 个对齐窗口跨生命变化、6 个来源冲突；不计为来源一致。六个回合共导出 283 条 RIB 技能施放记录；每条事件附有可用时的候选视频窗口，尚未逐条视觉核验。

此前 20 帧试验的卡片规则修订（历史对照）：旧版只统计饱和亮色像素，新版同时检查红/青血条色相、水平连续段、起点、上下背景差异，以及血量字符区域的亮字。200 个槽位仅两处门槛结果变化：Darker 的背景误报被排除；OXY 的 13 血短血条恢复为活跃候选。原帧摘要、PTS、姓名和特工候选均与旧版一致。技能和大招随可读门槛重算，整体含分母点数仍为 156 个。未通过门槛只表示未知，不作为死亡证据。

当前新增六处冲突均为 `274-m2` R17 Asuna，录像 **01:12:53.553–01:13:02.862**，源帧 028/033/034/037/040/046。逐张查看原生 HUD 裁剪后，六张均显示 100 血、25 甲；较可能是已确认 RIB 异常的延续，不是六类独立问题。用户确认的 frame-002（01:12:48.314）已经单独修正；新增时刻仍保留冲突，未把单帧结论传播到整段。检查记录见运行目录的 `qa/conflict-inspection.json`，记录为助手画面核对，不冒充用户确认或独立参考。

[本批次冲突报告](../exports/vod_enrichment/trajectory/assisted/08ebaedff41d864a5ece/report.md)提供逐帧源视频链接。配置 `coarse_index_only` 的 ±1500 ms 仍是预设容差，实际偏移未测量。姓名/特工互证、大招双读数和已绑定槽位的 RIB 死亡/HUD 活跃检查未发现其他新增冲突；这不覆盖所有错误类型，尤其不能靠无血条推出死亡。更多模块范围见 [模块核查](VOD_HUD_VALOSCRIBE.md#上游与许可)。

VLR 页对应关系：

- [100 Thieves vs Cloud9](https://www.vlr.gg/706374/100-thieves-vs-cloud9-vct-2026-americas-stage-2-w4)：第一图 Split。
- [LOUD vs 100 Thieves](https://www.vlr.gg/706379/loud-vs-100-thieves-vct-2026-americas-stage-2-w4)：第二图 Haven。

## 复现与读取

人工已确认的修正保存在 [hud_corrections.json](../src/vod_enrichment/hud_corrections.json)。当前记录七处用户确认的 Asuna 修正。首次确认的 `274-m2` R17 Asuna、视频 `4368313.950 ms`：采用视频存活状态。修正绑定地图、回合、源视频身份、PTS、选手 ID 与源帧摘要；更换画面或原 RIB 状态变化会拒绝应用并要求重新核对，不传播到其他帧。`life.source=user_reviewed_video`，同时保留 `rib_life`、`detected_conflicts`、`life_resolution` 和全局 `resolutions`。原 RIB 文件不改写，修正不作为独立评估真值。

`--corrections PATH` 可指定版本化修正文件；默认使用上述已确认清单。清单进入运行摘要，修改清单产生新目录。报告区分检测到的差异、尚未解决的冲突、已确认修正和生命未知数。页面的全批次冲突列表可直接跳转源帧；已确认修正单独列出。

扩大到既有固定随机清单的全部 100 张帧（两来源各 50 张）：

```powershell
.venv-vod/Scripts/python.exe -m src.vod_enrichment.hud_candidates --batch exports/vod_enrichment/trajectory/stage0/9a0743834e8c36624b2c --limit 50
```

然后将输出目录传入下方合并命令。保持当前检测门槛，不根据新增结果挑帧。此检查覆盖六个既有回合的抽样状态，并非全场连续视频验收；没有血条不能判为死亡，身份/布局未确定和时钟窗口跨生命变化均保留未知。重复批次中的旧帧不算新样本。

```powershell
py -m src.vod_enrichment.hud_assisted --hud-run exports/vod_enrichment/trajectory/hud-candidates/027b3901151d6b0e1b42
```

默认读取 [hud_sources.json](../src/vod_enrichment/hud_sources.json) 中的逐图关联。首次访问 VLR 后缓存快照；再次执行默认复用快照。`--refresh-vlr` 显式刷新，旧 HTML 快照保留；新来源或代码产生新运行目录。`--sources PATH` 支持其他明确配置的比赛；未知布局、不同 HTML 结构或地图/比分不一致会拒绝运行。272 不进入当前开发试验。

下游 Python 可直接读取合并结果：

```python
from src.vod_enrichment.hud_assisted import load_assisted_input

data = load_assisted_input(
    "exports/vod_enrichment/trajectory/assisted/0c24d0f6c84403aa51e4/analysis-input.json"
)
rosters = data["rosters"]
states = data["hud_states"]
casts = data["rib_ability_casts"]
conflicts = data["conflicts"]
```

读取器检查模式、十人阵容、队伍、重复 PTS、重复/未知身份和大招字段。它不会把辅助数据重标成独立参考。当前没有新增业务 API，也尚未让旧下游服务自动消费这个新版本。

## 验证与剩余范围

```powershell
py -m pytest tests/test_hud_assisted.py tests/test_hud_candidates.py -q
py -m web.tests.verify_hud_assisted --run exports/vod_enrichment/trajectory/assisted/0c24d0f6c84403aa51e4
```

37 项测试通过；实际 Edge 浏览器的源图、完整 JSON 下载、补足特工显示、冲突筛选及桌面/手机宽度检查通过。多来源合并没有改写原始回放、Parquet、模型权重或独立参考。

上述验证对应旧版样本批次的阵容/身份/状态/施放记录整合。新版已运行两张地图共 51 回合的 HUD 批处理，见[整图接入及实际结果](VOD_HUD_FULL_INTEGRATION.md)。精确事件对齐、通用技能效果几何和独立准确率验收仍未完成；技能槽的具体名称对应也未自动确认。实际赛后分析可使用已整合且有出处的字段，并按冲突清单复核。

