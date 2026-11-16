# VOD 轨迹阶段 0：本地准备与独立核验

本模块实现素材冻结、视频独立输入、轨迹契约、无提示参考、辅助预标和验收门槛。当前批次协议是 `trajectory-stage0-5`，正式输入仍为 `trajectory-input-3`。`trajectory-stage0-4` 及更旧批次只读归档。不训练模型，不修改原始回放、模型权重或旧烟墙人工记录。

**软件可运行不等于阶段完成。** 报告分开写 `software_checks_passed`、`reference_complete`、`stage0_complete`。只有具名人工核验导入之后，`stage0_complete` 才能为 true。预标、草稿和助手观看都保留助手来源，不计入人工完成数。`model_thresholds` 保持 null，未测模型指标保持空对象。高地标误差写入后续修复清单，不作为未测量的准确率门槛。

另有 [Valoscribe HUD 自动候选试接入](VOD_HUD_VALOSCRIBE.md)。它的修订属于辅助核验，不自动写入本页独立参考。

赛后实际分析默认使用 [VLR / RIB / HUD 多来源整合入口](VOD_HUD_ASSISTED.md)。无提示参考只服务独立评估。`video_only` 不是产品输入限制。


**2026-10-28 验收调整**：阶段 0 仍要求每来源十个原视频困难窗口及其起止时间、选择依据，但不再要求额外完成这二十段的详细片段标注。已有窗口直接复用；“已选取”不自动变成“已核验”。片段保留供后续回放和可选补充参考。没有相应参考或未实际评分的身份交换、恢复时间和补轨误差写为 `not_evaluated` / null，不视为通过；报告单列 `continuous_trajectory_evaluation`，阶段 0 完成不代表连续轨迹定量验收通过。

100 张帧、18 张地标帧、技能检查、视频输入与每来源 150/100/100 参考充分性门槛不变。新标准只用于新建 v5 批次，不改写旧批次结论。源代码改动本身不会自动生成批次；本次通过显式 successor 命令创建并迁移了 v5，见下节。

**已有人工记录的交接**：保留原始导出与摘要。旧 v4 困难窗口不要求重新选择；接手时验证原绑定、视频、六回合范围和五字段，逐项无损复制到 v5 来源计划，另存原文件摘要及迁移说明，不制造新的观看确认。旧选择器备份不能直接导入不同绑定的 v5 页面；优先从原页面导出，再经显式验证迁移。已有帧/地标/片段参考也只能在素材、PTS、分组和来源一致时显式迁移，不能仅修改版本号就通过。

## 旧批次只归档

`exports/vod_enrichment/trajectory/stage0/9a0743834e8c36624b2c` 是 `trajectory-stage0-1` 归档。`trajectory-stage0-4` 及更旧批次已退出当前正式门禁。对这些旧批次只能做只读 `archive` 检查，不能 `report`、`check`、`freeze`，也不能改写其中的 `quality.json`、`quality.md`、`acceptance-config.json` 或快照。

```powershell
py -m src.vod_enrichment.trajectory_stage0 archive --batch exports/vod_enrichment/trajectory/stage0/9a0743834e8c36624b2c
```

`trajectory-input-3` 和 `trajectory-2` 分别继续用于视频输入与轨迹层级；`trajectory-input-1`、`trajectory-input-2` 和 `trajectory-1` 仍可读取，但不能得到当前正式验收结论。迁移只补已有窗口，不编造缺失分段；无法确认的字段保持未完成。

## v4 → v5 后继迁移

2026-10-28 的实际后继批次为 `2d2f65234768e1b6f05b`，来源是只读批次 `d639a9085151852b8ebe`。旧批次的 20 个困难窗口、20 张无提示帧、已接受输入和 475 个文件均保留；旧批次协议仍是 `trajectory-stage0-4`。v5 从父批次复用了 138/138 个选择项，没有重新解码或抽样。

```powershell
py -m src.vod_enrichment.trajectory_successor backup --source-batch exports/vod_enrichment/trajectory/stage0/d639a9085151852b8ebe --downloads <downloads>
py -m src.vod_enrichment.trajectory_successor plan --source-batch exports/vod_enrichment/trajectory/stage0/d639a9085151852b8ebe --output exports/vod_enrichment/trajectory/stage0/source-plan.stage0-5.json
py -m src.vod_enrichment.trajectory_stage0 prepare exports/vod_enrichment/trajectory/stage0/source-plan.stage0-5.json --output exports/vod_enrichment/trajectory/stage0
py -m src.vod_enrichment.trajectory_successor migrate --source-batch exports/vod_enrichment/trajectory/stage0/d639a9085151852b8ebe --batch exports/vod_enrichment/trajectory/stage0/2d2f65234768e1b6f05b --downloads <downloads> --receipt exports/vod_enrichment/validation/stage0_v5_migration_20261028/migration.json
py -m src.vod_enrichment.trajectory_successor verify --source-batch exports/vod_enrichment/trajectory/stage0/d639a9085151852b8ebe --batch exports/vod_enrichment/trajectory/stage0/2d2f65234768e1b6f05b --receipt exports/vod_enrichment/validation/stage0_v5_migration_20261028/migration.json
py -m src.vod_enrichment.trajectory_successor progress --batch exports/vod_enrichment/trajectory/stage0/2d2f65234768e1b6f05b
```

`plan` 只把 v4 来源计划提升为 v5 并记录 `parent_batch`，不会调用当前 `source_plan()` 重新生成边界。`prepare` 通过父批次复用素材；`migrate` 才逐项复制已接受的 `setup-reviewed.json` 和 20 条 blind frame 记录，并写入 `migration-receipt.json`。迁移保留原审核人、原审核时间、图像摘要和组别，新增记录只带 `migrated_from` 来源，不新增人工确认。通用 `import` 不接受 v4 packet；不要用修改版本号代替迁移。

下载目录中的 `body-review-811...json`、其 `(1)` 修订版、`body-review-9dc...json` 及其 `(1)` 修订版只作对照。若下载记录晚于导入记录且判断不同，`migrate` 会列出冲突并中止；不能按文件名或修改时间静默选择。当前四份下载文件没有晚于导入记录的后到修订，0 个冲突。

`trajectory_successor verify` 是迁移时检查：目标批次必须仍只有 20 条 blind 记录。迁移验收时已通过；一旦按正常流程导入辅助帧，`reviews.json` 超过 20 条，`verify` 会拒绝，这是预期行为。之后使用 `trajectory_successor progress`、`trajectory_stage0 check` 和 `quality` 报告跟踪进度与门禁。

备份默认写到 `exports/vod_enrichment/trajectory/stage0-backups/<UTC时间>-v4-pre-v5/`，包含旧批次、`review-intake`、旧选择器、困难窗口导出和四份下载复核文件的逐文件 SHA-256 清单。`verify` 会重新计算旧批次树摘要；任何变化都拒绝通过。

辅助帧预标可使用 `py -m src.vod_enrichment.trajectory_stage0 propose --batch <batch> --frames-only`。候选只写到 `proposals/`，保持 `status: proposal`、`auto_verified: false`、`production_eligible: false`；不写入 `reviews.json`。当前 v5 已生成 80 张辅助帧候选，片段不生成预标。

### 辅助帧候选与操作

辅助页的模型框、RIB 位置和 HUD/RIB 生命互证写入批次内的 `assisted-hints/`，不写 packet、`reviews.json`、清单或旧批次。

```powershell
py -m src.vod_enrichment.trajectory_assisted build --batch exports/vod_enrichment/trajectory/stage0/2d2f65234768e1b6f05b
py -m src.vod_enrichment.trajectory_assisted apply --batch exports/vod_enrichment/trajectory/stage0/2d2f65234768e1b6f05b
py -m src.vod_enrichment.trajectory_assisted import --batch exports/vod_enrichment/trajectory/stage0/2d2f65234768e1b6f05b --file PATH_TO_REVIEW.json
```

`build` 默认选择与批次视频摘要一致的完整六回合 HUD 分析，记录分析路径、manifest 摘要、输入摘要和每帧来源。RIB 使用地图 `rib_to_plot`、已有配准单应和 ROI 偏移转换到当前裁剪图；保留约 1 Hz 采样、快照时差和对齐误差。没有有效 live 映射、RIB 存活/位置不稳定、布局或配准中断时不给当前位置；不把 RIB 位置当视频圆心。

页面上的粉色圆心是 RIB 候选，青色是人工定位。点击头像框选中，点击“点图设圆心”后点图片修正；圆心标记可拖动；“补画头像框（点中心）”为漏检生成固定尺寸初始框；缩放和撤销沿用原页面。数字坐标在“高级”折叠区。已有非空草稿不会被自动覆盖；新草稿自动加载候选，旧草稿用“补全本张未填写项”或“补全本批未填写项”只补空项。

辅助页的人工头像框也固定为 18×18 原生像素：旧的拖拽画框入口隐藏，使用“补画头像框（点中心）”，点一次中心即生成固定框；旧人工框围绕原圆心归一化，尺寸输入隐藏，圆心仍可点选、拖动或数字修正。

RIB 有唯一姓名/特工对应时，会直接生成可编辑标注：以 RIB 投影为中心生成固定 **18×18 原生像素**的估计框，并预填 `player_slot`、姓名、特工、队伍、快照时差和对齐误差。18 px 来自 166 个已确认人工头像框的统计：270-m1 宽度中位数 18.67 px、274-m2 18.0 px；原先 22 px 偏大。当前辅助页不再使用模型框；旧 `proposals/` 只保留作历史审计，模型-only 标注为 0。每个 RIB 标注在 `assisted-hints/previews/` 生成一张“特工头像 + 规范地图 + 位置标记”效果图；选中后在身份面板显示，便于快速判断。没有冲突或 Phoenix 特殊状态时，可用“候选正确，确认本张”一次保存；存在冲突/特殊状态时该按钮停用，仍需逐项核对。

每名选手显示视频判断、RIB 判断、建议值和一致/冲突/单来源/未知/特殊状态。采用顺序仍是人工修正、连续视频证据、稳定 RIB、未知；Phoenix 特殊状态保持未知并显示证据。RIB 有唯一姓名/特工对应时直接预填固定 `player_slot`，可直接确认；模型-only 候选不写身份，24 px 外或无法唯一对应的 RIB 候选不能直接采用。保存区上方的“候选正确，确认本张（RIB 预填）”可在无冲突/特殊状态时一键完成确认。效果图的特工头像优先使用批次内缓存的官方 Valorant API displayicon，来源记录在 `assisted-hints/agent-portraits/manifest.json`；缺失时才回退到 Valoscribe 模板。

当前 v5 的 `assisted-hints/audit.json` 记录 80 帧覆盖、RIB 投影与盲帧人工圆心的中位差/95 分位差、生命状态计数和未知原因；这些只是审计，不改变独立空间误差结论。`apply` 记录 UI 与候选摘要，并复核 packet、`reviews.json`、清单摘要不变。盲帧和地标页不注入候选层。

### 视频预览与固定源帧对齐

辅助页加载每个固定源帧后，会暂停视频、跳到 `video_ms`，再做一次 1 毫秒的子帧跳转。源视频是 1080p60 AV1，Edge/Chromium 在暂停状态下只设置一次 `currentTime` 时，可能已经报告正确的 `mediaTime`，但合成层仍显示上一帧；第二次子帧跳转会强制呈现目标帧。页面在视频下方显示“视频预览已同步：目标源帧 … · 视频实际 …”；偏差超过 50 毫秒，或用户播放、拖动离开源帧时，改为对齐提示；点击“回到源帧时刻”会重新同步。这个逻辑只注入辅助帧页，不修改 packet、`reviews.json`、盲帧页或地标页。

2026-10-30 实测：`274-m2-frame-013` 修复前右侧画面约为 2657.5 秒的死亡观战帧，左侧是 2655.286 秒的源帧；修复后视频实际时间为 2655.287 秒，与静态源帧的平均绝对像素差约 3.9。全部 80 张辅助帧逐帧核对为“已同步”，实际时间均为目标加 1 毫秒，最差平均绝对像素差 4.77；修复前同帧约 35.5。保留 `preload=auto` 是必要的：去掉它时 15 帧抽测有 6 帧仍停留在旧画面。证据在 `exports/vod_enrichment/validation/stage0_v5_migration_20261028/video-sync-all.json`。

稳定入口 `exports/vod_enrichment/trajectory/stage0/v5-review.html` 指向当前批次的 `review.html`。本次发现它曾被旧的 `life-review.html` 覆盖，已修正；`life-review.html` 只保留为历史对照。

### 未对应选手与手动绑定

生命状态面板按 HUD 的左侧 1–5、右侧 6–10 排列，再映射到输入页的固定选手编号。只有当前真实视频时间附近存在有效、唯一的 HUD 行时才自动填入固定选手；如果 Valoscribe 在该 PTS 没有可用的实时 HUD 行（`hud_observation_unavailable_or_not_live`），或 RIB 时间没有映射上，页面保留“未对应选手”，不会按行顺序或距离猜测。候选仍保留该选手的稳定槽位、姓名、特工、视频/RIB 证据，供人工判断。

在 `274-m2-frame-015/016/045` 这类帧中，`tkzin` 和 `erde` 就是这种情况：他们仍在十人名单里，但画面槽位未知。页面会用黄色提示列出这两名待绑定选手及其视频/RIB 证据。先在上方选择固定选手，下面的生命状态下拉框才会启用；未绑定时显示“请先选固定选手”。如果选择的选手已经绑定在另一个画面位置，页面会自动换位并显示“已把固定选手 X 移到画面 Y；画面 Z 改为…”，不再静默重置。无法判断对应关系时保留“未对应选手”和“未知”，不生成虚假身份或生命确认。

### 导入前的遮挡校验

确认记录中的每个头像框都必须有明确的遮挡判断；`occlusion: "unknown"` 会被通用导入校验拒绝，整批不会写入。辅助页会在对象按钮上标出“遮挡未判断”，保存时提示，并在导出前扫描已确认记录；发现未知遮挡会跳到该帧并阻止导出。页面提供“本张未判断遮挡设为无遮挡”按钮；这只应在你确认该头像确实无遮挡时使用，旧候选不是目标就直接删除。

2026-10-30 的 `274-m2` 最新导出有 18 条 `frame-010..027`，全部已导入；`frame-019` 用较晚时间更新，`frame-020..027` 新增，`frame-017` 仅观看计时不同且审核时间相同，保持原记录。`frame-010` 按最保守方式处理：第 1 个框的未知遮挡默认无遮挡；另两个可见框标成固定槽位 2、5，而同一帧生命状态把这两名标成死亡，因此保留框和圆心、把这两个身份置为未知；槽位 8 身份保留。没有改生命状态，也没有伪造身份。

导入后 `export_pages` 会按新的 `initial_review` 重新生成 packet，因此 274-m2 的最新辅助页是 `33a8e9e3...`；旧的 `a7b400...` 页面保留，里面有 028–049 所需的浏览器本地草稿。批次 `review.html` 指向最新页面。

如果旧页面里已有未导出的 028–049 草稿，不要切换到新 packet 页面重做；旧页面的 localStorage 仍按 `a7b400...` 保存。稳定快捷入口是 `exports/vod_enrichment/trajectory/stage0/v5-274-draft.html`。2026-10-30 已用原始导出的 `progress` 验证旧页面能恢复 40 张草稿：`frame-010` 3 个框（第 1 个遮挡未判断）、`frame-020` 0 个框但 9 个生命状态、`frame-011` 已确认。

旧页面的 `frame-010` 本地状态仍是旧的未知遮挡/身份冲突版本。如果继续用旧页面导出 028–049，先把 `frame-010` 在旧页面设为“待核验”（或修正它），否则导出前的未知遮挡检查会拦住整批；批次里的 `frame-010` 已按保守方式入库，不需要在旧页面重复导出。

`frame-010` 的保守处理已导入：保留 3 个框和 2 个可读圆心，把与死亡状态冲突的槽位 2/5 身份置为未知，未知遮挡默认 none；文件为 `exports/vod_enrichment/validation/stage0_v5_migration_20261028/intake-20261030-274-m2-frame010-conservative.json`。274-m2 现为 28/50、205 个可评分中心、204 个具名身份、276 条生命判定；剩余 22 张辅助帧。

## 操作顺序

旧的独立 life-review 路径保留作历史对照：旧 `life-hints.json` 和旧 `life-review.html` 仍留在批次中；当前 v5 的辅助入口以 `trajectory_assisted` 生成的 `assisted-hints/` 和主 `review.html` 为准，旧的 `trajectory_life_hints` 不作为当前候选层。旧页面与旧 JSON 不删除、不改写。

当前生命状态面板按源画面左侧从上到下 1–5、右侧 6–10 排列；画面编号与原稳定选手编号分别保存，按名称和特工唯一对应后写回原 `life_states`。HUD 身份未对应时显示“画面未对应”，可人工绑定；来源冲突或跨生命变化的时间窗口保持未知。新草稿自动预填；已有草稿与人工状态不覆盖，可用“补全本张未填写项”或“采用建议生命值（仅未知）”补入待确认值。旧 UI 的 model-only 候选会在补全时清理，旧 rib+model 框会更新为纯 RIB 投影，人工框和圆心保留。当前候选保存在 `assisted-hints/index.json`，其摘要和来源随导出记录保存；新入口沿用原 packet ID；旧的 `life-hints.json` 与 `life-review.html` 保留但不再作为当前入口。

没有有效 live RIB 的辅助帧（赛后、回放、缺失对齐、布局或配准失效）会显示明确提示，右侧不强行预填；页面提供“跳到下一张有 RIB”按钮。274-m2 的第一张 `frame-010` 就是这种帧，切到 `frame-011` 可看到 RIB 预填。

如果 Valoscribe 的 `refined.jsonl` 已在目标 PTS 附近读到 active HUD，但分析阶段因比分/回合或时间对齐被判为 `replay_or_unknown`，候选生成器会使用 raw HUD 回退：连续正血量+活动条填“存活”，死亡卡叠加击杀反馈或持续死亡卡填“死亡”，并标记来源为 `video_raw_hud_fallback`。这解决“画面明明有 HUD 却没有右侧生命状态”的情况；没有连续证据时仍保留未知。

旧草稿的 `life_screen_slots` 可能是全空数组；加载时会按当前 hint 的 `screen_slot` 只补缺失映射，不覆盖已有非空人工绑定。因此旧页面恢复后右侧会显示固定身份名称，而不是全部“未对应选手”。

1. 人工对照源视频确认六个回合的行动窗口和中断，写成边界确认记录。记录需要具名 `reviewer`、`reviewer_type: "human"`、带时区的 `reviewed_at`，以及每个回合的 `selection_source: "original_video"` 和 `selection_evidence`。困难片段同样只接受原视频挑选的十个 `challenge_windows`；每个窗口只能有 `round_num`、`start_ms`、`end_ms`、`selection_source`、`selection_evidence` 五个字段，前两者为整数毫秒，回合只能是 2、13、17，且完整落在该回合已接受边界内。没有这份记录时，正式 `prepare` 会拒绝，并且不会创建批次目录。
2. 正式准备后继批次。窗口与父批次一致时，按源视频、PTS、裁剪区域和片段窗口复用已解码图片与短片，不复制整段源视频。窗口变化时用种子 42 对修正后的完整范围重新抽样，包含 live 内的布局失效时间。清单记录父批次、代码摘要、协议版本和素材摘要。
3. 先做无提示帧；片段分组继续保留用于后续评估隔离，详细片段标注可选。种子顺序的前 10 张帧、前 2 段片段是无提示组，其余是辅助组；9 张地标帧单独是无提示地标。分组在任何预标之前写入 `selection.json`。无提示组永久排除训练；开发来源的辅助标注保持开发用途。历史 `prediction_exposed` 仍保留。
4. 每来源十张无提示帧导入之后，即可生成该来源辅助页，不等待片段标注。无提示数据包里没有预测、RIB、HUD 或身份提示字段，不靠隐藏图层。辅助页上的 RIB、HUD、VLR 和模型候选只是线索。
5. 预标写入独立的 `proposals/`，状态只能是 `proposal`，不能自动核验。推理锁定现有 v7 探测参数：`imgsz=640`、`conf=0.20`、`iou=0.5`、`device=0`。不重训，不改变 `production_eligible: false`。类别记为 `player_icon`；原始特工和队伍只作提示。辅助片段按 5 fps 取候选，并按源 PTS 去重。
6. 人工修订辅助帧、地标和技能；详细片段参考可以后续按所测指标补充，不阻塞阶段 0。修改已确认内容会回到草稿，必须重新确认。地标是评分点，不写入拟合；模板单应矩阵只用于独立误差。

默认来源仍是训练 `270-m1`（Split）与开发 `274-m2`（Haven），回合 2、13、17。每个来源 50 张帧（10 无提示 + 40 辅助）、10 段已选困难窗口（2 无提示 + 8 辅助，详细标注可选）、9 张地标帧。每帧至少 6 个地标，每个来源至少 6 个公共地标 ID。`acceptance-config.json` 的 `clip_review_required=false`；片段素材数量和分组不变，片段标注必需数为 0。门槛只来自该批次的配置；改门槛必须同时升协议并新建批次。

## 准备与查看

```powershell
py -m src.vod_enrichment.trajectory_stage0 init
py -m src.vod_enrichment.trajectory_stage0 audit exports/vod_enrichment/trajectory/stage0/source-plan.json
py -m src.vod_enrichment.trajectory_stage0 prepare exports/vod_enrichment/trajectory/stage0/source-plan.json
```

命令行 `prepare` 是正式抽样。边界确认和十个原视频困难片段都齐备时，它才创建新批次。

| 产物 | 用途 |
|---|---|
| `run-manifest.json`、`source-plan.json`、`selection.json` | 父批次、协议、代码与素材摘要、种子分组、真实 PTS |
| `acceptance-config.json` | 导入、报告和冻结读取的唯一门槛；`model_thresholds` 为 null；v5 沿用参考充分性 150/100/100，详细片段标注可选 |
| `inputs/*.draft.json` | `trajectory-input-3` 草稿。分段可以暂缺；旧 v2 可读但不能正式验收 |
| `review.html` | 先无提示，后辅助。辅助页在无提示帧导入后出现，不等待片段；片段入口明确标为可选 |
| `setup.html` | 阵容、时间分段、生命变化。布局失效和配准中断单独记录，不填进视频时长 |
| `skills.html`、`skill-inventory.json` | 46 项辅助技能盘点，不进入 `video_only` |
| `proposals/` | 模型候选、参数、来源和修改历史。状态只能是 `proposal` |
| `quality.json`、`quality.md` | 三个状态、时长分解、不可判计数和后续修复清单 |

草稿工作页在 `exports/vod_enrichment/trajectory/stage0/draft-setup/setup.html`。它只供现在对照两段源视频，正式验收不读取这一页，归档批次 `9a0743834e8c36624b2c` 保持只读。270-m1（Split）与 274-m2（Haven）的地图名、十人姓名、特工和稳定队伍已按仓库里的 VLR 缓存填好，来源记为待录像看一眼；`roster_verified` 和回合 `verified` 保持 false，直到核验者勾选。回合 2、13、17 使用 source-plan 里的起止窗口。分段开始、结束、拆分和 live/pause/replay/missing 都从播放头写入，时钟旁边用小字显示毫秒。

时间规则：`live / pause / replay / missing` 以左闭右开区间覆盖冻结窗口，相邻端点允许 `1e-6 ms`。空洞只能写成 `missing`。备注不能减少分母。布局失效和配准中断另做并集，不加入视频时长；未闭合记录算到回合末尾，并保留结束未知标记。行动时钟未映射单独统计，不计入 `unclassified_ms`。就绪时 `unclassified_ms` 必须为 0。未知行动时钟、源 PTS 连续且布局有效时，不是视频中断。

`trajectory-2` 按 `round_uid` 绑定视频、回合边界、时间分类、失效和配准中断。预测锚点必须来自同一视频、回合、选手和生命段的真实观测。锚点在过去或未来，中间的开区间都不能经过暂停、回放、缺失、`invalid_view` 或配准中断。缺少回合上下文则预测无效。另一段视频上的相同时刻不参与判断。

## 困难窗口可视化选择器

困难窗口使用独立的 selector v2，不与 `setup.html` 的回合边界/阵容核验混用。生成器只读当前已接受的六个回合、两份 `trajectory-input-3` provenance 和原视频；现行 `trajectory-stage0-5`、输入摘要、视频身份及六个边界共同生成恢复 key。初始人工窗口必须为 `0/20`。旧 `challenge-selector-20261025` 页面保持归档；因当时没有真实窗口，旧绑定到 v2 的迁移只需记录，不要求重选。

```powershell
py -m src.vod_enrichment.challenge_selector generate
py -m src.vod_enrichment.challenge_selector serve --root exports/vod_enrichment --port 8765
```

稳定页面为 `http://127.0.0.1:8765/trajectory/stage0/challenge-selector-stage0-5/index.html`。服务只绑定回环地址并支持视频 Range。页面允许把每场 10 段自由分配到已接受的回合 2、13、17；窗口时间为整数毫秒，开始向上取整、结束向下取整，取整后空区间拒绝。完全相同的区间会在 UI 阻止，部分重叠只提示并由用户再次确认。草稿自动保存在绑定当前 selector 的唯一 localStorage key，刷新或重启服务后可继续填写。

导入外部草稿或完整记录时，页面会先完整验证来源绑定、计划/模板/input 摘要、视频身份、回合范围、五字段、合法时间和数量，再更新当前状态；无效导入不改变草稿或本地存储。浏览器存储失败会持续显示未保存提示，当前内容仍留在页面并允许导出备份。普通操作提示不展示内部字段或命令，技术信息放在折叠诊断区。

“导出可恢复草稿”允许 0–20 条的不完整状态；“提交并导出完整记录”只在每场 10 条、合计 20 条且五字段逐项预检通过后启用。记录理由写入 `selection_evidence`，只有用户逐条勾选已观看原视频时才写 `selection_source: "original_video"`。即使 20 条齐备，导出也只表示 `challenge_windows_preflight_passed=true`，仍保持 `formal_sampling_ready=false`、`stage0_complete=false`、`ready_for_stage1=false`；不得直接调用 `prepare`、`report`、`check` 或 `freeze`。

正式采样会再次核对选择器导出的窗口契约：五字段必须恰好齐全，`start_ms` 和 `end_ms` 必须是整数毫秒（浮点数、布尔值和字符串都拒绝），回合只能是 2、13、17，开始必须早于结束，并完整落在该回合已接受边界内。字段缺失、多余字段、越界或非原视频观看证据都会在创建批次前拒绝。

## 核验顺序

### 小地图边界辅助（2026-10-24）

运行 `py -m src.vod_enrichment.trajectory_stage0 draft-setup --visual-boundaries`，先扫描六个回合的开始、结束旧索引各前后 15 秒，按 2 fps 使用真实 PTS 提取小地图；每个边界最多保留三个候选。随后把各候选采样区间向前后扩展 2 秒，合并重叠窗口后按 15 fps 精扫。出现/消失候选若通过精扫，再用相邻范围的原生帧复核；运动候选停留在 15 fps 信号定位，不声明逐帧动作边界。

所有扫描都要求变化前后各至少 1 秒的持续证据，并检查相邻 PTS 缺口，避免把高频下的短暂闪烁当成稳定切换。运动差分始终比较约 500 ms 前的像素；无足够历史时保持不可用，不补零。精扫只匹配同类型且完全落在上一级采样区间内的变化；无法确认则保留上一级时间、区间与证据，不用附近其他变化替换。重复 PTS 去重，倒退拒绝。报告保存原粗扫候选、各扫描窗口/采样率/PTS/耗时及精化状态，缓存包含 ROI、扫描参数和解码代码摘要。

布局持续出现/消失、彩色标记活动增加/减弱只生成变化候选，不等价于游戏开始或胜负发生。没有明确变化时保留未知；旧 RIB 时长只限定检索位置，不参与像素变化评分。采样前后区间不是事件时刻的置信区间。页面显示“粗扫 / 15 fps 精扫 / 原生帧复核”状态和实际采样间隔，额外提供边界前后两帧供定位；前后概览图仍使用约 1 秒跨度，不随采样率缩短。

草稿页按地图、回合切换，默认先核对结束；候选附变化前/中/后图片，可跳转视频、±0.1 秒或 ±2 秒微调，再采用候选或按播放头设置。阵容、分段与生命记录折叠收纳。采用候选不会自动勾选核验；“拿不准”会清除回合核验状态，并在解决前阻止重新勾选。旧浏览器草稿不会被新候选覆盖，备份与导出保留候选依据和判断状态。

生成的候选、截图、缓存及浏览器 QA 均在忽略的本地草稿目录，人工记录仍需另行备份。执行 `py -m web.tests.verify_minimap_boundaries` 可在隔离浏览器中检查实际页面，不会导入真实人工参考。

1. 在 `setup.html` 用源视频确认十人姓名、特工和稳定队伍。换边不更换稳定编号。把完整窗口拆成行动、暂停、插播和缺失。行动时间未知可以留空。生命变化只记能确认的部分，复活使用新生命段。
2. 外边界若不对，先改边界确认和新的 `source-plan.json`，再正式 `prepare`。不要在评分时挪时间来消化残差。随机帧落在非行动区间时，报告要求重新抽样。
3. 打开无提示 frame 和 clip 页面。可在导出页面后运行 `py -m src.vod_enrichment.trajectory_review_ui --batch <batch>` 启用框中心快捷录入：人工紧贴头像圆形主体画框后自动填入圆心，调整框会同步更新；已有框可一键计算，手动微调坐标后停止联动。框中心只是人工输入的几何辅助，仍须人工检查整帧并保存结论；不会预填模型框或自动确认。此界面扩展保留冻结批次、packet ID 与浏览器草稿，单独记录脚本摘要；再次导出页面后须重新应用。地标仍独立选点。身份用稳定本地编号。不可读圆心留空。布局不可判的帧不能当成无目标负样本。
4. 片段详细标注为可选。若主动提交片段参考，仍须完整观看，并勾选「已检查，未发现边界变化」或填写带说明的边界；未核验或空记录不得伪装为已完成。不提交这些参考不阻塞阶段 0，已选困难窗口也不会自动计作已标片段。
5. 导入无提示帧后执行 `export`，再打开辅助页。预标用 `propose` 生成。人工修订后才是参考。
6. 地标页每帧至少六个分散静态地标。九张地标帧复用至少六个稳定 ID，并确认它们没有参与拟合。
7. 最后打开 `skills.html`。在现有 46 项上核对小地图是否见到及条件、形状或对象类别、几何、技能类型、施放者，以及可见、生效和消失边界。证据不足保持 `unverified`，并写明缺什么。这六个回合没出现，不能写成没有小地图表现。RIB 施放点和 HUD 资源减少只作线索。

## 导入、检查与冻结

```powershell
py -m src.vod_enrichment.trajectory_stage0 import-setup PATH_TO_SETUP_REVIEW.json --batch <batch>
py -m src.vod_enrichment.trajectory_stage0 import PATH_TO_REFERENCE_REVIEW.json --batch <batch>
py -m src.vod_enrichment.trajectory_stage0 import-skills PATH_TO_SKILLS_REVIEW.json --batch <batch>
py -m src.vod_enrichment.trajectory_stage0 propose --batch <batch>
py -m src.vod_enrichment.trajectory_stage0 export --batch <batch>
py -m src.vod_enrichment.trajectory_stage0 report --batch <batch>
py -m src.vod_enrichment.trajectory_stage0 check --batch <batch>
py -m src.vod_enrichment.trajectory_stage0 freeze --batch <batch>
```

导入拒绝草稿、预标、非人工参考、源图变化、旧时间修订和跨批次冲突。正式导入、报告、批次检查和冻结使用同一套时间检查、正式采样门禁和 `acceptance-config.json`。正式采样会复核 manifest、`source-plan.json`、六回合边界确认和每来源十个原视频困难窗口；只改 manifest 的 `formal_sampling=true` 不能通过。`prepare` 将完整 source-plan 的 canonical SHA-256 写入 `run-manifest.json.source_plan_sha256`；`report`、`check` 和 `freeze` 每次重算，任何边界、困难窗口、选择证据或来源配置变化都会拒绝。

报告单列 reviewed 项目、可评分中心、具名身份、生命状态条目、生命判定、负样本、不确定项和不可读中心。只有完成且合格的 `confirmed` 参考进入可评分中心、具名身份和生命判定；`uncertain` 单列，不计入充分性。

生产协议 `trajectory-stage0-5` 的参考充分性阈值为每来源至少 150 个可评分圆心、100 个具名身份、100 个生命判定；三个门槛按来源分别统计并须同时达标。可评分圆心只计布局有效、`center_readable=true` 且有原生 `center_px` 的 `confirmed` 帧标注；具名身份只计带有效 1–10 `player_slot` 的 `confirmed` 帧标注；生命判定只计 `confirmed` 参考中的 `alive/dead`，`unknown` 不计。`uncertain`、负样本、不可读中心和未知生命分别计入独立字段，不进入相应正例门槛；原 `required_nonempty` 仍要求三类正例非空。

依据是每来源 50 张帧、每帧最多十个目标：150 个圆心约为每帧 3 个可用目标；100 个身份约覆盖十名选手各十次观测；100 个生命判定可由 50 帧中的有效人工生命状态提供；已有合格的可选片段参考仍可贡献真实判定，但不要求新增片段标注。任一来源不足时状态保持 `reference_pending` 并拒绝冻结。不得为通过而降低阈值，也不得用测试、合成材料、草稿或助手观看补数。普通正式路径拒绝 `fixture_only`；测试专用 `approved` 低阈值只在测试进程生效；`synthetic_validation_only` 可以生成验证报告，但不能冻结或进入 `ready_for_stage1`。

纯视频入口是 `trajectory_schema.load_video_input(path)`。单文件 `check` 可以读取 v1、v2 和 v3，只验证结构，`formal_acceptance` 始终为 false；对输入 Schema 而言，只有当前 v3 具备正式验收资格，`formal_schema_eligible` 单独表示该资格。正式结论仍须核对批次清单、人工参考和全部验收门槛。`trajectory_hud_adapter.state_frames` 仍只输出没有位置的单帧。`trajectory_rib_adapter.assisted_context` 是显式辅助入口。

冻结同时要求：批次由通过一致性复核的正式采样生成；六个回合已确认且 `unclassified_ms=0`；20 个困难窗口满足原视频选取、来源、时间范围和素材契约；100 帧和 18 张地标帧满足分组与核验状态，片段详细标注不作为冻结条件；每个来源的可评分中心、具名身份和生命判定分别达到 150/100/100；技能行都有检查状态；回归、浏览器、源视频和素材摘要通过；报告没有阻断错误。然后才写入不可变 `snapshots/<digest>/reference.json`，状态为 `ready_for_stage1`。这只表示阶段 1 的输入和验收基础就绪，不是阶段 1 跟踪已经实现。人工材料不存在时，冻结保持拒绝，不为真实视频写这个快照。模型准确率、覆盖率与性能仍未测量，`model_metrics` 保持空对象，`model_thresholds` 保持 null。

### 会话阵容确认

人工在对话中已经完成的阵容确认可以由 `apply_conversation_roster_confirmation` 适配：它校验 `roster-confirmation.json` 的人工来源、非空 statement、地图范围、`source_review_sha256`，并把 `original-review.json` 和 sidecar 的绝对路径与摘要共同绑定进 `trajectory-input-3.roster_confirmation`。原始 `roster_verified=false`、空 `roster_evidence` 和空 `roster_reviewer` 必须保留；不得生成视频时间、帧证据、审核人或复核时间，也不得要求用户重复确认。旧 v2 没有该 provenance 字段，仍可读取，但不能据此正式验收。

## 验证

```powershell
py -m pytest tests/test_trajectory_stage0.py tests/test_trajectory_successor.py tests/test_trajectory_assisted.py tests/test_trajectory_life_hints.py tests/test_player_icon_rib_review.py tests/test_vod_alignment_lifecycle.py tests/test_hud_assisted.py tests/test_hud_candidates.py tests/test_hud_full.py -q
py -m web.tests.verify_trajectory_stage0 --isolated
py -m web.tests.verify_challenge_selector
```

浏览器检查只对隔离的临时批次运行，不把 fixture 导入真实参考批次。它覆盖桌面和手机宽度下的播放、逐帧、编辑、导出、恢复、重新导入，以及无提示与辅助数据包隔离。浏览器通过不代表人工参考或阶段 0 已经完成。

## 归档批次状态

批次 `9a0743834e8c36624b2c` 是 `trajectory-stage0-1` 候选材料：两个来源、100 张帧、20 段片段、18 张地标帧、46 项技能。它只可归档读取，没有正式通过阶段 0；这些历史数量不计入 `trajectory-stage0-5` 新批次。`trajectory-stage0-4` 及更旧批次同样只归档，不迁移为当前正式结论。

当前 `stage0_coordination_20261024` intake 已收到六个回合的人工边界确认和对应视频证据，并收到两个来源的会话阵容确认；这些是人工运行记录，不代表正式批次已创建。现在仍缺每来源十个原视频困难窗口，正式 `prepare` 因而不就绪；随后还需在新批次中完成 100 帧、18 张地标帧、46 项技能和每来源 150/100/100 参考充分性；20 段详细片段标注不再是必需项。这里的窗口缺失是原 intake 的历史状态，不能代替对后来导出的检查，也不能据此要求用户重新选择。现有 sidecar 和原始导出只作为输入；适配派生文件必须写到忽略的验证 repair 目录，不改原件。
