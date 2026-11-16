# VOD 技能补充：本地运行与验收

此功能读取 rib.gg 回放作为选手、地图和施放线索，单独处理 vods.space 指向的视频。不会改写原始回放、训练快照或胜率输入。

## 当前交付边界

两场真实录像已缓存，均为 1920×1080、60000/1001 fps：

| 用途 | vods.space | RIB | 完成地图 | 总回合 |
|---|---|---|---|---:|
| 标定 | https://vods.space/1714 | 270 | Split 13–15，Breeze 11–13（100T 在前） | 52 |
| 独立验收 | https://vods.space/1740 | 274 | Summit 8–13，Haven 10–13（LOUD 在前） | 44 |

**处理进度和实测状态以 `exports/vod_enrichment/reports/quality.json` 为准。候选输出不是验收完成。** 目前尚没有独立人工参考标注，不能宣称达到 99%、0.1 秒或 0.5% 的目标。烟墙形状提议还需要关联实际技能、区分部署与生效；视频未显示的状态保留未知。

2026-09-21：4 张地图全部 96 个回合已完成候选扫描及原帧率边界细化。十人行动时段检测器可读覆盖约 77.2%，不是独立测得的准确率；1,040 条独立参考项仍待人工标注，目前尚无已确认烟墙生效实例。报告保留这些缺失项。

源网站索引并非完整真值：1714 的 Split 缺少第 24–28 回合；Breeze 漏掉第 4 回合，第 2 回合的入口落在插播中。程序通过画面回合号与比分重新建立入口，独立保存原始网站索引和 OCR 读数。加时回合用比分合计加一识别。换图可能交换 HUD 左右球队，每张地图重新绑定稳定 `player_id`，并核对第 13 回合的名字模板。

## 环境与命令

在仓库根目录运行 PowerShell：

```powershell
python -m venv .venv-vod
python -m pip --python .venv-vod install -r requirements-vod.txt
```

OpenCV 使用 `opencv-contrib-python`，不要额外安装另一份提供 `cv2` 的包。PaddleOCR 首次运行会下载开源模型到用户缓存。当前 Windows Paddle 组合关闭 `enable_mkldnn`，避免实际遇到的 PIR/oneDNN 算子错误。FFmpeg 使用 `imageio-ffmpeg` 附带版本；原始 PTS 由 PyAV 保留。

现有两场录像已经下载，不必重复获取。重新准备与运行：

```powershell
.venv-vod\Scripts\python.exe -m src.vod_enrichment.align_pilot
.venv-vod\Scripts\python.exe -m src.vod_enrichment.pilot
.venv-vod\Scripts\python.exe -m src.vod_enrichment.pipeline
.venv-vod\Scripts\python.exe -m src.vod_enrichment.quality report
```

限定地图、回合或恢复中断：

```powershell
.venv-vod\Scripts\python.exe -m src.vod_enrichment.pipeline --maps 270-m1 --rounds 2 13
```

再次运行会跳过同一素材、标定和识别版本下已经发布的回合；扫描和原帧率细化分别缓存，单回合未完成时可以使用已经落盘的阶段结果。`--no-refine` 只用于诊断，具有独立的处理版本，不能作为完整提取结果。程序串行处理地图，不落盘整场逐帧图片。

写入使用操作系统持有的进程锁，中断后由系统释放。升级到该锁实现时需重启旧 API/处理进程，不能同时运行旧版文件存在锁与新版进程锁。新自动结果改变大招记录 ID 或时间边界时，人工区间仍保留，重叠的自动区间会被裁切；撤销后恢复该版本的自动观测。人工区间相互矛盾时继续报错，不静默覆盖。

增加其他比赛时，先调用 `discovery.fetch_pages` 保存公开页面数据，再用 `match_catalog` 搜索候选、`media.acquire` 下载。匹配候选必须继续核对实际地图顺序、比分、选手和视频清晰度；这些函数不会把仅同名同日期的比赛判定为已验证。

## 数据与时间

所有补充结果都位于 `exports/vod_enrichment/`：

| 路径 | 内容 |
|---|---|
| `pilot.json`、`sources/` | 双站 ID、原始索引、视频信息、OCR 对齐证据 |
| `media/`、`assets.json` | 原始视频与受限素材 ID；不通过 API 接受任意磁盘路径 |
| `configs/{map_id}.json` | 十人槽位、实读大招分母、小地图变换、底图 SHA256、分段时间映射 |
| `cache/{map_id}/` | 5 fps 扫描及原帧率细化的数值观测，随版本缓存 |
| `maps/{map_id}/rNNN/automatic.json` | 自动结果，包括无法判读的时间段 |
| 同目录 `corrections.jsonl` | 追加式人工修正和撤销，带版本与修订号冲突检查 |
| 同目录 `published.json`、`generations/` | 修正后版本及自动版本存档 |
| `validation/` | 固定的独立验收清单与参考标注 |
| `reports/` | 可复现质量报告和浏览器检查结果 |

`action_ms = raw_t - raw_freezetimeEndT`。预备阶段允许负值；不使用压缩暂停后的旧时间轴。`Evidence.video_ms` 是真实源视频 PTS，`frame_ms` 是原生帧间隔；二者不是同一种时间。对齐段明确区分 `live`、`pause`、`replay`、`missing`，非直播段不映射为行动时间。当前自动入口仍是整数时钟级标定，报告中的粗定位 allowance 不是实测误差上界。

几何始终使用现有 PNG 底图的 `plot_percent`：左上为 `(0,0)`，右下为 `(100,100)`。视觉几何不会再次调用 `ribToPlot`；只有原有玩家位置继续沿用 RIB 转换与存活、2 秒位置时效规则。底图内容哈希保存在标定中，模板拟合分数不代表独立空间精度。

大招环使用空环的周期性标定分母、亮格计数和名字模板检测。死亡或遮挡后缺失的环不能记成零；满点后的重置仅标记为候选使用窗口，不能自动等同于释放时刻。`charges` 不参与大招点数推断。

`observed_intervals` 只表示形状在画面上可见。`active_intervals` 才表示技能生效；自动线条/圆形提议不会自动填入生效区间。圆拟合明确使用 `inferred` 来源，不能作为已确认轮廓。已知施放记录单独作为复核线索，不复制施放者的位置作为落点。Sage 阻挡墙不在技能范围内。

### RIB 事件时钟与技能生成过程

击杀、施放等已有事件以原始 RIB 时间为基准，不用击杀栏或血条动画出现、消失的时刻重写事件或平移整条时间轴。`boundary_audit` 的 HUD 差值包含显示延迟和视频对齐误差，只用于诊断，不能充当独立对齐真值或验收误差。视频仍需映射到 RIB 回合时钟；画面时钟的拟合一致性不是绝对事件精度。

技能实例通过 `cast_id` 关联只读的 RIB 施放记录；API 核验其回合、选手、技能与类别。分别保留施放时间、`deployed_ms`（已部署）、`observed_intervals`（画面可见）、`active_intervals`（实际遮挡）及展开/移动时的几何关键帧。首次被识别到的形状不代表生成开始，完整轮廓首次可见也不自动代表刚刚完全展开；看不到的阶段保持未知。

大招点数时间线同样是映射到 RIB 时钟上的 HUD 观测，不自动等同于服务器中点数实际变化的时间。点数显示的滞后不会移动 RIB 击杀或施放；若另行根据事件回推点数变化，需要明确原因关联、推算来源与不确定时间区间，不能把回推结果冒充直接观测。

详情页展示每次开始遮挡到原始施放的时间差，包含负差值以暴露错配或对齐问题，不裁成零，也不统一减去 1 秒。该差值可能包含飞行、生成展开、预部署后的等待开启以及观测/对齐误差，不能直接称为转播延迟或技能固定生成耗时。反复开关的墙逐次记录生效区间，后续开启到初次施放的间隔也不是生成耗时。只有技能实例关联和两端时间均得到核验后，才能研究实际耗时分布。

## 回放和复核

API：

```text
GET  /api/maps/{map_id}/rounds/{round_num}/enrichment
POST /api/maps/{map_id}/rounds/{round_num}/enrichment/corrections
GET  /api/enrichment/assets/{asset_id}
```

已有本地前端开发配置代理到 `127.0.0.1:8001`。正常启动 API 后运行 `web` 目录的 `npm run dev`，打开：

```text
http://127.0.0.1:5173/?view=replay&map=270-m1&round=2&event_t=15
```

十人大招、站位、几何与轨道复用同一游标。进入“疑难复核”查看未确定生效的灰色可见轨道；可修改点数、归属、时间，拖动形状/顶点，补充遗漏观测及几何帧，或标记无法判断。新增形状是手工标注占位，保存前必须核对录像并调整。保存必须提供复核依据；历史修正通过追加撤销记录恢复。

接口未处理时返回 `absent`；损坏结果返回单独的 422 错误，不影响原始回放接口。模型不可用时，模型接口返回 503，视频补充仍可加载。复核写入是本地功能，限制浏览器来源为本地开发端口。

## 独立验收

固定清单包括第二场的 20 个分层回合、1,000 个十人状态检查点、30 个烟和 10 个墙参考项。遮挡、同时施放和墙开关的分层覆盖仍需在标注时核验；施放线索不能保证本身是一个可独立识别的烟/墙实例。

在 `validation/reference.jsonl` 中独立填写实际视频证据、人工确认的行动时间、可读性、点数/分母或几何/生效区间、标注者及耗时。不能复制自动或修正后结果充当参考真值。无法判读的项保留原 ID 并标记可读性；待标注或缺失项不会从报告中消失。

重新运行 `quality report` 会分别评估自动结果与修正后结果，输出未知预测、未处理回合、缺失实例、整数准确率、中心/轮廓/线形/端点误差和时间误差。没有参考标注时相应精度为 `null`，状态保持未验收；不会写成 100%。

检查命令：

```powershell
python -m pytest tests/test_vod_enrichment.py -q --basetemp=.cache/vod_enrichment/tests
cd web
node --test --test-isolation=none tests/enrichment.test.mjs tests/workspace.test.mjs
npm run build
```

真实浏览器脚本为 `python -m src.vod_enrichment.browser_check`，保存/撤销检查需另启 `python -m uvicorn src.vod_enrichment.qa_server:app --host 127.0.0.1 --port 8002`。该服务使用研究目录下的隔离临时存储。实际截图与检查细节保存在 `research/` 和 `reports/browser.json`，构建通过与浏览器通过分别记录。


## 独立烟墙归属阶段

使用现有候选，补读原视频颜色、轮廓与连续画面：

```powershell
.venv-vod/Scripts/python.exe -m src.vod_enrichment.attribution --maps 270-m1 270-m2
.venv-vod/Scripts/python.exe -m src.vod_enrichment.attribution --maps 274-m1 274-m2
python -m src.vod_enrichment.attribution_report report
```

`--rounds 1 2 13` 可限定回合，默认跳过同版本缓存。不要为运行归属而重跑旧 `pipeline`；该阶段复用原自动几何，只有 native 特征缓存缺失时读取视频。标定/算法调整只使用第一场，第二场启动前固定算法文件哈希；独立样本不反向调参。

`attribution.json` 是独立覆盖层，存档于 `attribution-generations/`；底层 automatic 内容变化后旧归属失效。读取顺序为原自动结果、自动归属、追加式人工修正。并发版本包含归属版本。归属仅写 player/ability/cast 和 attribution，不推断生效、不改 RIB 时间、不复制施放者位置。

归属状态有 unknown / ambiguous / inferred / reviewed，独立于整体 quality.status。agent/team 从本地图 player_id 阵容派生；同一选手多次兼容施放时，cast_id 可为空。红/青按本回合具名 HUD 与小地图选手标记交叉标定，不固定绑定 A/B。颜色不可靠、外观似头像/端点、多个施放者兼容时保留未知或歧义。

回放默认显示归属位置，可按选手、特工、归属状态筛选。灰色轨道表示原画面观测，不能当作遮挡生效；生效图层仍只使用 active_intervals。复核可选择具体 RIB 候选、选手或无法判断，并将归属修正应用到同组碎片；其余片段的几何、时间及质量字段不变。整组修正使用单一历史修订，可以一次撤销。

归属统计排除无几何的施放线索，按 group_id 去重。未归属的形状提议不等同于真实技能总数，不能直接拿候选数计算召回率。原视频证据抽查发现的误检（例如墙端点误作烟）必须退回未知，不能保留为成功数。

`validation/attribution-reference.jsonl` 固定第二场 20 个待核对项；目前清单由 RIB 线索分层选取，仍需落实到真实、去重的视觉实例。原视频缺失或不可读的项保留，不能复制自动结果充当参考。报告要求记录真实 reviewer_type；程序或助手查看不冒充人工标注。`research/attribution/` 是带预测的排查图，不能称为盲评参考。

工程检查：

```powershell
.venv-vod/Scripts/python.exe -m pytest tests/test_vod_attribution.py tests/test_vod_vision.py -q --basetemp=.cache/vod_enrichment/ownership-vision-tests
python -m pytest tests/test_vod_enrichment.py tests/test_vod_locking.py -q --basetemp=.cache/vod_enrichment/ownership-api-tests
python -m src.vod_enrichment.attribution_browser_check
```

浏览器脚本需要 5173 前端、8001 API 和 8002 隔离 QA API，只在隔离库保存/撤销，不把 QA 记录算作真实归属成果。输出 `reports/attribution-browser.json`。归属质量看 `reports/attribution-quality.json/md`；原有大招、空间精度和生效时间验收仍独立保留。

独立检查的原图在 `validation/attribution-evidence/`，不显示自动预测。`attribution_compare_reference` 只比较已独立记录的归属参考，2% 几何检索容差和 1 s 时间检索窗不是精度测量结果。`attribution_publish_reviews` 可将已查看并记录 reviewer_type 的助手参考作为追加式修正发布：几何仍是未测精度的候选，仅覆盖该原生帧，生效区间保持为空。助手复核不计为人工验收。

### 2026-09-22 原视频恢复后的检查

两份原始视频已恢复并核对原有素材元数据，归属批处理已跑完四张地图的 96 回合。第二场固定的 20 个参考项均已查看并完成程序对照，其中 7 个能确定视觉归属，13 个保持未知。自动结果与 4 个可辨认参考一致；发布修正后与 7 个一致。修正使用了这些参考，因而后一个数字只是修正落地检查，不能作为独立准确率。

可在 `http://127.0.0.1:5173/?view=replay&map=274-m1&round=2&event_t=6.825` 选择 Darker，查看 Omen / dark-cover 的原生帧证据。该例仅确认归属，几何精度未验收，生效时间仍未知；视频已经实际解码并定位到源时间 151.835016 秒。

复算归属报告时，先比较固定参考，再生成覆盖报告：

```powershell
.venv-vod/Scripts/python.exe -m src.vod_enrichment.attribution_compare_reference
.venv-vod/Scripts/python.exe -m src.vod_enrichment.attribution_report report
```

验收仍未通过：可靠归属的烟样本和独立可辨认参考实例不足。第一场发现的烟归属疑似错配已通过追加修正退回歧义；重新运行自动阶段不会覆盖该修正。完整统计以 `reports/attribution-quality.json` 为准，不能把已处理回合数或带归属的墙候选数当作已确认生效技能数。

### 2026-09-23 烟展开过程补读

烟归属由 2 个增加到 12 个，墙仍为 164 个。新增阶段在原有暗圆盘候选附近补读原生帧，连接同一位置的队伍色圆环和随后连续出现的灰烟。原有识别要求已展开的灰烟同时保留强队伍色，是漏掉这些实例的主要原因。新阶段不根据弱色偏猜队伍，也不按最近一次施放强行确定选手。

第一场用于确定规则，第二场运行前固定 `validation/smoke-transition-freeze.json`。第二场沿用旧参考标签，不是一份重新盲选的验收集。新增结果的 19 条轨迹归为 11 个实例，其中一个原已通过修正归属，因此最终净增加 10 个烟。预测证据检查记录在 `validation/smoke-transition-prediction-review.json`；该检查展示过预测，不能作为独立真值。

```powershell
# 默认仅缓存候选和诊断；--publish 发布自动归属覆盖层，随后仍应用原修正日志
.venv-vod/Scripts/python.exe -m src.vod_enrichment.smoke_transition --maps 270-m1 270-m2 274-m1 274-m2 --publish
.venv-vod/Scripts/python.exe -m src.vod_enrichment.attribution_compare_reference
.venv-vod/Scripts/python.exe -m src.vod_enrichment.attribution_report report
python -m src.vod_enrichment.smoke_transition_browser_check
```

重复运行复用数字特征缓存；彩圈到灰烟的持续性不能跨插播、暂停或较长缺帧。已有同施放记录的冲突落点、同队多选手候选仍保留歧义。人工修正和撤销历史不会被此阶段覆盖。复核页新增“归属证据”按钮，点击可同步定位源视频和回合游标。例：`http://127.0.0.1:5173/?view=replay&map=270-m1&round=2&event_t=43.7`，筛选 v1c，查看 dark-cover。

机器本地缓存目录可通过不提交的 `exports/vod_enrichment/storage.local.json` 配置绝对路径 `cache_directory`。未配置时使用 `exports/vod_enrichment/cache`。本机磁盘布局和实际缓存位置仅保存在本地配置；共享文档使用默认相对路径举例，不代表迁移了原有证据。原视频、已发布数据和修正日志仍保留。

目前满足烟至少 10 个、墙至少 10 个的数量门槛，但独立可辨认参考仍仅 7/20，整体验收状态仍为 NOT_ACCEPTED。生效区间、几何精度和大招精度的验收没有被本次归属提升替代。
