# Valoscribe 整图赛后接入

本流程是多来源辅助分析：视频 HUD + 逐图 VLR 阵容 + RIB 时间/事件。它不生成独立评估参考，不生成小地图坐标、技能落点或烟墙几何。

## 运行方式

依赖安装到本地 `.venv-vod`，版本见 `requirements-vod.txt`。Valoscribe 使用 `valoscribe.lock.json` 固定的 MIT 版本与逐文件摘要；源码、模板、许可证均保存在独立依赖缓存中，不修改上游文件。不调用上游联网抓取入口。

```powershell
py -m src.vod_enrichment.valoscribe_backend fetch
.venv-vod/Scripts/python.exe -m src.vod_enrichment.hud_full scan --maps 270-m1 274-m2 --workers 4
.venv-vod/Scripts/python.exe -m src.vod_enrichment.hud_full align --run <扫描批次目录>
.venv-vod/Scripts/python.exe -m src.vod_enrichment.hud_full merge --run <扫描批次目录>
.venv-vod/Scripts/python.exe -m src.vod_enrichment.hud_full report --run <分析批次目录>
```

调试可增加 `--rounds 2 13 17`。`--ocr none` 仅用于诊断，会产生不同批次，不能当成完整姓名/经济接入验收。`merge` 默认重读冻结的 100 张回归帧，使用原帧 OCR 姓名证据；保留全部样本和逐槽位前后状态。

批次路径为 `exports/vod_enrichment/trajectory/full/<输入摘要>/`。视频内容、配置、扫描代码、模板、依赖、OCR 模型摘要参与版本。相同输入恢复已完成回合；完成记录或证据摘要改变会拒绝恢复。合并代码、时间映射、来源和人工修正另有分析版本，不覆盖旧分析。

扫描按真实 PTS 工作，5 fps 基础观测，变化附近 15 fps 补采，时钟/下包/击杀变化附近检查原生帧。重复 PTS 不重复计作生命支持。每个回合分别持久化。当前姓名与经济 OCR 在布局切换及每 10 秒运行，未采样时明确留空；其他 HUD 模块按基础/补采时刻读取。经济尚不提供逐帧完整购买流水。

## 数据与采用规则

- `post-match-assisted-input-2` 为索引式输入：`analysis-input.json` 指向每回合 JSON，含文件摘要。每回合提供连续时间轴、十人固定身份状态、事件、区间、差异和对齐说明。
- `hud_assisted.load_assisted_input()` 同时读取旧 v1 与新 v2。新输入通过 `trajectory_hud_adapter.state_frames()` 显式转为 `rib_assisted` 的轨迹状态提示，位置始终为空、`view_valid=false`；不会自动转换为 `video_only` 或独立参考。
- 每个屏幕槽保留原始血量、护甲、经济、技能点、大招、RIB 状态、视频状态、最终采用值及原因。槽位不等于选手身份；现场镜头仍保留独立的十人阵容。
- 血量、护甲和经济分别与整个时间容差内稳定的 RIB 数值对照；容差内数值有变化时不判冲突，明确不可比较。RIB 技能充能保留原技能 ID，未经核验不强行对应视觉技能槽。自动采用生命状态不等于自动裁决其他数值差异。
- 采用顺序：适用的人工修正 → 足够的连续视频证据 → 对齐窗口内一致的 RIB → 未知。自动采用视频的差异仍列入审计，不写成来源一致。
- 存活需要身份确定、有效阶段、正血量与血条、至少三个不同 PTS 且跨度至少 400 ms。死亡需要明确卡片与击杀/持续状态转换支持。Phoenix 死亡卡片保持特殊状态待判，不能仅凭卡片或击杀栏认定永久死亡。返回存活产生新的生命段及待分类事件。
- 七条用户修正绑定具体地图、回合、视频、帧摘要、PTS 和选手。RIB 源文件改变或证据帧改变时停止自动复用，要求重新核对；时间映射变化时同时保留原核验 RIB 值和当前映射值。
- 击杀栏按持续出现、行位移与消失去重。按本图特工/攻守方关联选手，有歧义时不绑定。原生帧用于缩小“首次显示”区间，不将其当作精确游戏击杀时刻。与 RIB 的关联保留配对时间候选、时间冲突、身份歧义和单侧事件。
- 技能资源下降只产生使用候选，附附近同选手 RIB 施放候选。技能槽未经核验继续使用通用槽名，不生成效果位置。

## 时钟边界

使用 Valoscribe 计时器、比分、下包读数及时间/回合管理器，接入本仓库 `alignment.py` 与 `utility_clock.py`。本地布局适配覆盖计时器范围与下包图标位置；本地模板的源帧和摘要见 `templates/hud_americas2026/spike-provenance.json`。

各连续直播区间分别拟合；暂停、镜头切换、比分不符和时钟跳变区间不跨越拟合。奇偶跳秒分为拟合/检查样本，但这些不是独立游戏事件锚点。保留至少原有量级的总容差，未测得的转播延迟仍为空。回合开始、首次下包显示和结束各有核验清单；仅有首次可见帧不等于已确认真实边界。同布局回放尚不能保证全部自动排除。

## 产物和核验

扫描目录包含运行清单、作业清单，以及每回合 `base.jsonl`、`refined.jsonl`、`native.jsonl`、触发原因和完成摘要。分析目录包含：

- `analysis-input.json`：带来源与逐回合摘要的输入索引。
- `rounds/*.json`、`*.events.jsonl`、`*.trajectory.jsonl`：分析、事件和显式辅助轨迹状态。
- `report.json` / `report.md`：覆盖数量、未知原因、差异分类、100 帧回归、模块参考状态及性能。
- `boundary-review.json`：开始/下包/结束边界的待核验清单。
- `review.html`：支持本地文件直接打开的回合、时间轴、未知筛选和三类审计页面，可跳转原视频，下载单回合数据。边界草稿保存到浏览器并可下载，不能算作已完成的独立参考。

性能报告给出工作进程耗时之和、各采样层帧数、缓存大小及采样得到的单进程 RSS 峰值；这些不等于整个任务墙钟耗时或所有进程同时使用的峰值内存。检测分数不作为校准概率。

```powershell
py -m pytest tests/test_hud_full.py tests/test_hud_assisted.py tests/test_hud_candidates.py -q
py web/tests/verify_hud_full.py --run <分析批次目录>
```

整图验收目标为 Split 28 回合与 Haven 23 回合，均为开发素材，272 不进入本流程。完成扫描不等于准确率验收；无独立人工参考时，精确率、召回率和数值准确率保持空值。最终运行数量以对应批次报告为准。

## 首次整图运行结果（2026-10-23 核对）

扫描批次 `e354e6792589850cb54c` 已处理 Split 28 回合、Haven 23 回合，共 51 回合、75,211 个合并观测帧。分析版本为 `da1c1cb9add252600422`：

- [离线核验页面](../exports/vod_enrichment/trajectory/full/e354e6792589850cb54c/analyses/da1c1cb9add252600422/review.html)
- [完整 JSON 报告](../exports/vod_enrichment/trajectory/full/e354e6792589850cb54c/analyses/da1c1cb9add252600422/report.json)及[简版报告](../exports/vod_enrichment/trajectory/full/e354e6792589850cb54c/analyses/da1c1cb9add252600422/report.md)

实际输出包括 255 条视频击杀候选、1,148 条技能资源下降候选，以及血量、护甲、大招、技能点和抽样经济读数。这些是输出数量，不是正确数量。七条既有人工修正全部保留；差异账本包含 2,859 条自动采用视频、7 条人工修正和 71,949 条待核对记录。连续多帧会重复记录同一差异，以上不代表独立错误数，也不能据此认定全部来自 RIB。

100 张原始回归帧全部保留：原有 76 个生命未知解决 30 个、仍未知 46 个，另有 71 个新增未知，合计 117 个。新增原因分别为未核验视频区间 56 个、缺少时间映射 10 个、容差窗口跨生命变化 5 个。逐槽位前后值和证据见 JSON 报告；尚无独立参考支持准确率变化结论。

58 项自动测试通过；实际 Edge 无头浏览器通过回合导航、七条人工修正、源视频解码/跳转、下载一致性、未知筛选、边界草稿恢复/导出及桌面/手机布局检查。相同扫描命令再次运行，51 回合均从检查点恢复；完整合并再次运行成功，得到同一分析版本，通过已有产物内容一致性检查及整批契约校验。153 项回合开始/下包/结束边界检查项仍待人工核验；未下包或不可见项需明确标记不适用或未知。

当前状态为整图候选接入已运行、独立准确率待验收。转播延迟、同布局回放排除和技能槽对应仍未完成独立验证；经济 OCR 仍为布局切换或每 10 秒抽样。
