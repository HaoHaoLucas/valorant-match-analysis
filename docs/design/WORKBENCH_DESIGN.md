# Tactical Studio · 正式前端设计方案与开发入口

版本：2026-11-23（正式迁移版）· 本文是 `web/`（React + TypeScript + Vite）正式前端**唯一的设计与实现入口**。早期 `FIELDWORK` 版本文档已标记为历史记录，详见 [历史文档与沿用边界](#10-相关文档与历史版本标注)。

---

## 1. 产品定位与信息架构

**Tactical Studio** 面向 Valorant 赛后复盘与备战研究，将战队表现统计、空间站位/阵型聚类、二维回合回放、实时胜率曲线、选手档案与外部赛事转播组织为可追溯的单一工作台。

核心工作循环是：**确定样本范围 → 识别可复盘指标或阵型 → 查看分子/分母与来源回合 → 跨组挑选片段进回放室对照 → 保存带分母与时间点的备战观察 → 携带筛选与勾选状态返回原处**。

### 1.1 四个工作区

| 工作区 | 路由参数 (`view`) | 核心入口模块 | 职责边界 |
|---|---|---|---|
| **工作台** | `home` | `web/src/views/Home.tsx` | 非对称编辑式总览：内联切换战队/地图/攻防、常打地图切换条、右侧实时二维切入预览（Live Dossier）、三核心指标账本、优先复盘线索、备战观察列表与续看入口、CSV 导出。 |
| **战队研究** | `team` | `web/src/views/TeamAnalysis.tsx` | 共享 8 维筛选栏（战队、地图、最近 N 图、起止日期、赛事级别、对手、攻防）与样本分母条，下设 6 个页签：`表现概览 (overview)`、`空间观察 (spatial)`、`阵型聚类 (clusters)`、`进攻节奏 (tempo)`、`关键局面 (situations)`、`回合样本 (samples)`。 |
| **回放室** | `replay` | `web/src/views/RoundReplay.tsx` | `100dvh` 零留白 NLE 工作站：支持纯二维三栏回放、在线真实转播分屏（按需外链 Bilibili / YouTube 备用）、本机视频手动对齐分屏、底部整宽胜率曲线与三轨时间轴、队列切换、事件 ΔWP 与同图同类回合、备战观察保存（`M`）以及既有视频补充数据（Enrichment）抽屉。 |
| **选手档案** | `player` | `web/src/views/PlayerResearch.tsx` | 顶部双源页签隔离两套独立数据源：`比赛表现 · VLR.gg`（`PlayerStats.tsx`，目录/特工总览/独立主页/同范围双栏对比）与 `回合影响与残局 · rib.gg`（`PlayerWpa.tsx`，左侧 WPA 榜单 + 右侧档案/同范围对比/1vX 残局证据抽屉/待复盘回合队列）。 |

全局固定工具：左侧持久导航栏（含 `备战观察` 计数入口、`快捷键`、`数据口径`）、全局搜索（`Ctrl / ⌘ + K`，支持战队、RIB 选手及 `360-m1 R11` 地图回合直达）与暗色/浅色/跟随系统主题切换。

---

## 2. 三条优先核心动线

### 2.1 动线一：战队研究 → 来源回合 → 回放室 → 备战观察 → 返回原处

1. **指标可追溯**：表现概览与关键局面中的每个指标均展示百分比、**分子 / 分母**及与同地图参考的差值。小样本（`d < 5`）直接以 `n/d` 强调避免百分比误导。
2. **来源抽屉（`EvidenceDrawer`）**：点击任意指标卡片（如 `首杀后丢局率 3 / 10`）从右侧滑出抽屉，冻结当前筛选范围与口径说明；抽屉按命中/对照两组拆分（例如 `丢局 3` / `赢局 7` / `全部 10`；后端 `man_adv_loss` 仅返回输局时，前端主动以 `situation=5v4` 拉取完整首杀分母再分组，确保可跨胜负选片）。
3. **跨组编排队列**：勾选框状态在 `丢局` / `赢局` / `全部` 页签间保持累加；底部按钮显示「带 N 段进回放」或「播放当前 M 段」，将有序 `FilmClipRef[]` 送入回放室（带默认事件预播窗口：击杀前 5s、下包前 8s、阵型观察点 0s）。
4. **看片与记观察**：回放室支持 `J` / `K` 切换队列、`[` / `]` 跳关键事件、`Space` 播放暂停、`M` 打开 `SaveNoteModal`，把结论、补充说明、冻结分母、样本范围、勾选片段起止秒及当前批注时刻写入本浏览器 `localStorage`（`tactical-studio.v2.notes`）。点击任意观察以暖纸简报卡（`BriefModal`）展示并支持回放任意片段。
5. **返回恢复**：点击回放室左上角 `← 返回来源回合` 时，`App.tsx` 恢复进入前的完整 `Source`（URL 查询参数、页面与容器滚动位置、焦点以及 `EvidenceDrawerReturn` 抽屉分组、已勾选片段与抽屉滚动条）。

> 选手档案同样遵循证据动线：`PlayerWpa.tsx` 中 `对比选手`、`1vX 残局校准` 每行的 `看残局` 及 `待复盘回合` 的 `勾选对比片段` 均可打开 `EvidenceDrawer`，携带残局起始行动时刻（`action_s`）进入回放室，返回时恢复对比选择与证据抽屉。

### 2.2 动线二：战队研究 → 阵型聚类 → 代表回合

- 独立页签：`panel=clusters`，实现位于 `web/src/views/ClusterExplorer.tsx` 与纯计算模块 `web/src/lib/clusters.ts`。
- **可调参数**：观察时刻滑块（`0–120s`，快捷按钮 `5s / 10s / 15s / 25s / 35s`，默认 `T+00:15`）与目标簇数 `k ∈ {2, 3, 4}`（默认 `3`），受 URL 参数 `cluster_at`、`cluster_k`、`cluster_pick`、`cluster_lineup` 持久化。
- **统计与聚类口径**（与验收标准一致）：
  1. 按**地图、战队、可比较五人阵容（`lineup_id`）及攻守（ATK / DEF 严格分离）**分组，不跨攻守混合聚类。
  2. **合格条件**：在观察时刻 `t` 回合尚未结束、该五人阵容全部 5 名选手生命状态已知存活，且具备当前生命内 ≤ 2000ms 的新鲜位置采样（由 `/api/analysis/stances` 与 `clusters.ts` 双重校验）。页面显式列出 `合格样本 X / Y 局` 与 `已排除 Z 局`。
  3. **距离度量**：按稳定 RIB `player_id` 顺序对齐 5 位选手身份，计算单位归一化地图坐标 `[0, 1]` 下的 5 人平均二维欧氏距离（两人互换站位会体现真实距离差，不作匿名集合匹配）。
  4. **k-medoids 算法**：确定性贪心初始化 + PAM 1-medoid 交换迭代；每个簇的代表阵型始终来自**真实回合（medoid）**，不合成虚假平均站位。
- **地图与交互**：左侧深色地图渲染代表回合 5 人位置与成员密度热雾，下方列出离散度、胜负与代表回合 5 人阵容芯片；右侧按簇列出占比、胜负、小样本斜纹提示（`< 3` 局）及成员回合清单。点击任一成员跳到该回合的 `T+观察秒` 回放，点击「整簇队列」批量看片，返回时恢复原簇。

### 2.3 动线三：回放室 → 纯二维三栏 / 真实赛事转播 / 本机视频

1. **桌面纯二维三栏（`viewMode = "map"`）**：左栏 `选手状态`（攻守 10 人实时血量、武器、血条与 `5 v 5` 存活计数，点击可在地图高亮轨迹与朝向）、中栏恒定深色二维地图（图层开关：`轨迹 / 朝向 / 姓名 / 施放` + 快捷 `转播`）、右栏 `关键事件`（点击跳转对应行动时刻）。
2. **底部整宽胜率带（`FilmProbabilityBand`）**：显示攻方（或切换守方视角）队名标签、当前胜率百分比、占优状态、快照时间；右侧为可点击/拖动的阶梯胜率曲线（快照间隔 > 1500ms 断线留白，不伪造插值；终局点以菱形标记真实回合结果），下方三条严格左对齐轨道：`行动时钟` 滑块、`事件 / 预播` 标记条与 `双方存活` 条带。
3. **真实赛事转播（`viewMode = "vod"`）**：
   - **存储原则**：项目仅在 `web/src/lib/broadcast.ts` 保存公开转播链接、地图分 P 映射（`bvid`、`page`、`cid`）、官方 YouTube 备用链接与人工核实的回合行动零点秒数（`anchors`），**不存储赛事视频二进制文件**，也不在未点击 `赛事录像` 时预加载外链 `<iframe>`。
   - **三种清晰状态**：
     - **已核实回合锚点**（如 `360-m1` Sunset R02=71s、R11=1166s）：顶栏提示「已定位到本回合附近，两个播放器独立播放」，显示当前地图时刻映射的转播时间（如 R11 `00:41.3` → `20:07`），提供 `回到当前地图时刻` 按钮（按当前行动时钟重新定位外链播放器）及 `B站原页` / `YouTube 备用` 外链。
     - **仅地图级映射**（如 `360-m2` Haven 或 `360-m1` 未核实回合）：提示「逐图入口，两个播放器独立播放」，打开对应地图分 P 且不伪造回合秒数，不显示 `回到当前地图时刻`。
     - **暂无登记录像**：展示明确空态「当前比赛暂无已登记的赛事录像」，提供 `载入本机录像` 与 `返回三栏地图`。
   - **联动边界说明**：转播底栏常驻提示「二维行动时钟与外部转播播放器独立运行，不自动双向同步」。
4. **本机录像并排看片（`viewMode = "split"`）**：支持通过本地文件选择器在浏览器内存加载视频（不上传服务器），手动点击 `对准当前时刻` 建立偏移并随地图时钟同步。

---

## 3. 桌面与手机响应式布局规格

所有核心页面在 `1440×900`、`1280×720` 与 `390×844` 下均不允许出现整页横向滚动条（宽表格仅在 `.ts-table-scroll` / `.ps-table-scroll` 内部滚动）。

| 视口断点 | 导航壳层 | 回放室布局 | 其他工作区 |
|---|---|---|---|
| **桌面标准 (`1440×900`)** | 左侧 `188px` 固定栏；进入回放室时自动收窄为 `54px` 图标栏（`.ts-shell.filming`）并隐藏顶部面包屑栏。 | `100dvh` 四行网格：`38px` 顶栏 / `30px` 回合条 / 三栏舞台 `[196–256px | 1fr | 232–304px]` / 自适应底部时间轴与胜率带。分屏模式 `[360px..46vw | 1fr]`。 | 工作台双列不对称布局；战队筛选 8 列；阵型聚类左右双列；选手档案 `280px` 左栏 + 右侧双列。 |
| **矮屏桌面 (`1280×720`)** | 同上；`max-height: 740px` 媒体查询自动压缩回放室顶栏（`34px`）、回合条（`26px`）、选手行距与胜率画布高度（`70px`），保证一屏完整无裁切。 | 完整展示三栏舞台 + 底部胜率曲线与三轨时间轴。 | 战队筛选自动折为 4 列。 |
| **中窄屏 (`≤ 1120px` / `≤ 820px`)** | 左侧栏恒定 `54px` 图标模式；`≤ 820px` 回放室切换为纵向流，分屏模式通过「切回地图 / 切到录像」单屏切换。 | 顺序重排：顶栏 → 回合条 → 地图 → 胜率与时间轴 → 选手状态 → 关键事件。 | 指标账本、阵型聚类与选手分栏折为单列；筛选折为 2 列。 |
| **手机 (`390×844`, `≤ 620px`)** | 左侧栏变为底部 `54px` 固定 4 项导航（`工作台 / 战队研究 / 回放室 / 选手档案`），正文底部预留 `58px`。 | **首屏硬约束**：纯二维回放室在 `390×844` 首屏不滚动即可**同时完整看到二维战术地图与底部胜率数值、胜率阶梯曲线及三条时间轨道**（实测：地图底边 `387px`，胜率画布底边 `575px`，控制区底边 `651px < 844px`）。 | 筛选与指标单列排布，回合条可横向滑动。 |

---

## 4. 视觉语言与颜色语义（Obsidian Cartography）

默认采用暗色战术制图工作台（`parseTheme` 默认 `"dark"`），同时支持用户切换 `浅色` 或 `跟随系统`；无论界面浅色或暗色，**所有战术地图画布与胜率绘图区保持恒定深色底 (`#08090B`)**，保证低反光与高辨识度。

| 语义角色 | 暗色令牌 (`studio.css`) | 浅色令牌 | 使用规则与冗余编码 |
|---|---|---|---|
| 主底 / 工作面 / 凹槽 | `--bg: #0D0F12` / `--desk: #13161B` / `--well: #090B0E` | `#F4F2EC` / `#FFFFFF` / `#EAE7DF` | 1px 细线分隔，避免重卡片嵌套与高光渐变。 |
| 主字 / 次字 / 注释 | `--ink: #F2EFE9` / `--ink-2: #B3B8C2` / `--ink-3: #7E8591` | `#16181D` / `#474E5A` / `#6F7785` | 数字与时钟使用等宽 `tabular-nums`；展示标题使用 `Rajdhani`。 |
| 进攻 / 丢局 / 击杀 | `--atk: #E88264` | `#C75133` | 地图上进攻选手始终为**方形**，与色盲冗余区分。 |
| 防守 / 赢局 / 拆包 | `--def: #4FC4B6` | `#1E8A7E` | 地图上防守选手始终为**圆形**，不能与正负模型贡献混淆（贡献始终带 `+` / `-` 符号）。 |
| 焦点 / 下包 / 观察 | `--amber: #E5B45B` | `#B57816` | 当前选中页签、选中选手高亮、安包菱形与备战观察标记。 |
| 技能施放 | `--cast: #B696F2` | `#7A55C7` | 地图施放空心圆与事件轨紫标（仅开启 `施放` 图层时显示）。 |
| 备战简报纸卡 | 固定暖纸 `#F3F0E7` / 墨字 `#15181C` | 同左 | 仅用于 `BriefModal` 归档简报，与暗色剪辑台形成明确层级区分。 |

---

## 5. 共享组件与核心前端模块

| 路径 | 职责 |
|---|---|
| `web/src/App.tsx` | 全局壳层、持久侧栏/移动端底栏、`filming` 全屏态、URL 与 `history.state` 历史栈、返回来源（含 `EvidenceDrawerReturn` 恢复）、全局搜索 `Ctrl+K`、备战观察与 Toast 管理。 |
| `web/src/lib/workspace.ts` | 查询参数解析与边界裁剪（`readQuery`、`queryUrl`、`sourceFromUrl`、`parseTheme`、`rememberResearch`），严格隔离 VLR（`vlr_player`/`compare_vlr`）与 RIB（`player`/`compare`）参数。 |
| `web/src/lib/projection.ts` | 十张地图统一的 `ribToPlot`、`ribToUnit` 与 `ribHeadingToPlotAngle`（精确匹配 `src/team_analysis/minimap.py` 的 `(u,v)` 与 `(v,1-u)` 映射及边距，支持精确朝向角计算）。 |
| `web/src/lib/studioMap.ts` | 恒定深色二维战术 Canvas 渲染器（`drawStudioMap`、`getStudioBasemap`），按需加载 `/minimaps/<map>.png` 并缓存深色制图着色底图，支持热雾密度、站点字标、轨迹、朝向扇区、碰撞避让姓名、事件标记及点击命中检测。 |
| `web/src/lib/clusters.ts` | 确定性阵型聚类引擎（`computeFormationClusters`），直接消费 `/api/analysis/stances` 生产数据。 |
| `web/src/lib/broadcast.ts` | 外部赛事录像来源注册表（`getBroadcastInfo`、`broadcastVideoSec`、`registerBroadcastSeries`）。 |
| `web/src/lib/studioStore.ts` | 片段引用（`FilmClipRef`）、观察快照（`ObservationSnapshot`）、备战观察本地持久化与上次看片续看（`RecentFilmSession`）。 |
| `web/src/components/EvidenceDrawer.tsx` | 右侧滑出式来源回合抽屉，支持跨分组多选累加、样本冻结摘要、抽屉滚动位置回调与一键进回放队列。 |
| `web/src/components/FilmProbabilityBand.tsx` | 回放室底部整宽胜率读数、阶梯曲线 Canvas（空段留白、拖动定位）及三轨对齐时间轴。 |
| `web/src/components/RoundRibbon.tsx` | 无框转播风格回合条，自动划分上半场/下半场/加时与半场比分，区分赢/输/样本外斜纹与手枪局圆点。 |
| `web/src/components/StudioDialogs.tsx` | 备战观察清单、暖纸简报卡、保存观察弹窗（`M`）、全局搜索弹窗（`Ctrl+K`）、快捷键与数据口径说明。 |
| `web/src/components/TacticalMap.tsx` | 供既有空间热力/交火（`HeatmapExplorer.tsx`）与自定义区域绘制（`EventExplorer.tsx`）复用的 SVG/Canvas 复合地图组件，共享 `projection.ts`。 |

---

## 6. 数据来源、接口契约与缺失状态

### 6.1 生产 API 依赖

| 能力 | 后端接口 | 底层数据来源 |
|---|---|---|
| 战队目录、分析指标、来源回合与 CSV 导出 | `GET /api/teams`, `/api/teams/{team}/maps`, `/api/analysis`, `/api/analysis/rounds`, `/api/analysis/export.csv` | `exports/team_analysis/rounds.parquet`（`round_rows` 含 `got_fk`、`lost_fk`、`win_type`、`is_pistol`、`duration_s` 等扩展字段） |
| 空间站位与阵型聚类 | `GET /api/analysis/stances` | 原始 RIB 2D 回放（经 `src/team_analysis/stances.py` 采样与生命状态解析） |
| 交火事件与进攻节奏矩阵 | `GET /api/analysis/events` | 原始 RIB 回放 + `src/team_analysis/regions/polygons.json` |
| 全量二维回合回放 | `GET /api/maps/{map_id}/rounds/{round_num}/replay` | `src/api/round_replay.py` 直接解析规范 RIB 回放 JSON，返回 10 人位置/朝向轨迹、生命/血量/武器状态、关键与施放事件、局前比分与地图几何 |
| 胜率曲线与模型列表 | `GET /api/models`, `/api/maps/{map_id}/rounds/{round_num}/curve` | `exports/winprob/lightgbm/snapshots.parquet` + `models/*.pkl`（默认 `enhanced`） |
| RIB 选手 WPA 与残局案例 | `GET /api/player-filters`, `/api/players`, `/api/players/{id}` | `exports/wpa/player_rounds.parquet`, `clutches.parquet`（`clutch_summary` 含逐局 `cases` 列表及 `action_s`） |
| VLR 选手比赛表现 | `GET /api/vlr/player-stats/*` | `exports/vlr/vct_2026.sqlite`（与 RIB ID 严格分离） |
| 视频补充证据（按需） | `GET /api/maps/{map_id}/rounds/{round_num}/enrichment` | `exports/vod_enrichment/`（仅在打开「补充数据」抽屉或 URL 含 `enrichment_*` 深链时请求） |

> 本地多工作树运行时，可通过环境变量 `VLR_DATA_ROOT` 指向规范数据目录（未设置时默认使用当前仓库根目录）；Vite 代理目标默认为 `http://127.0.0.1:8001`，可通过 `VITE_API_TARGET` 覆写。

### 6.2 缺失、降级与边界处理

- **API 或模型暂不可用**：工作台与战队/选手/回放均呈现可读错误提示与「重试」操作；模型未就绪时二维地图、事件与补充数据仍可独立使用，胜率带显示「本回合缺少模型快照」。
- **胜率曲线采样空段**：相邻快照间隔 > 1500ms 时阶梯曲线留白且读数提示「此处缺少模型快照」，不插值伪造连续曲线。
- **阵型聚类样本不足**：无 5 人完整存活回合时给出明确排除原因（如观测秒过晚已减员）与一键回退 `5s / 15s` 快捷按钮；单簇 `< 3` 局以斜纹与「小样本」标识提醒。
- **无登记录像 / 仅地图级录像**：见 [2.3 节](#23-动线三回放室--纯二维三栏--真实赛事转播--本机视频)，不伪造跳转秒数。
- **未覆盖数据声明**：rib.gg 二维回放不含 3D 高度、逐次伤害量、爆头标记或完整烟雾/闪光几何；VLR 记分板不与 RIB 按昵称猜测合并。

---

## 7. 扩展指南（面向后续开发者）

1. **新增一个可下钻指标**：
   - 在后端 `src/team_analysis/metrics.py` 中补充指标计算及对应的 `situation_mask(...)` 规则，必要时在 `round_rows(...)` 增量附加字段。
   - 在 `web/src/views/TeamAnalysis.tsx` 的 `METRIC_META` 注册 `apiSituation`、`hitLabel`、`otherLabel`、`unit`、`desc` 和 `isHit` 判断函数；在指标账本或关键局面表中绑定 `openEvidence(metricId, title)`，即可自动接入 `EvidenceDrawer` 跨组选片、回放队列、观察保存与返回恢复。
2. **新增一个二维回放地图图层**：
   - 在 `web/src/lib/studioMap.ts` 的 `StudioMapOptions` 扩展图层字段并在 `drawStudioMap` 中按层级（底图 → 密度热雾 → 站点字标 → 标记/新图层 → 轨迹 → 选手点与标签）绘制，统一使用 `projection.ts` 的 `ribToUnit`。
   - 在 `web/src/views/RoundReplay.tsx` 的 `.ts-film-tools` 增加 `.ts-tooltoggle` 开关并传入计算好的图层数据即可（若需与时间轴同步，在 `FilmProbabilityBand.tsx` 的事件轨增加对应色标）。
3. **登记新的外部赛事录像或回合锚点**：
   - 在 `web/src/lib/broadcast.ts` 的 `REGISTRY` 追加条目，或于初始化阶段调用 `registerBroadcastSeries({ seriesId, bvid, youtubeUrl, castLabel, matchLabel, maps })`。
   - 每个 `map_id` 填写 B 站分 P 序号 `page` 与 `cid`；仅将**经人工与二维行动零点核实**的回合秒数写入 `anchors: { [roundNum]: zeroSec }`，未核实回合留空以自动降级为逐图入口。后续若接入后端元数据接口，可直接将接口返回值喂给 `registerBroadcastSeries`。

---

## 8. 保留的既有研究能力映射

| 原 FIELDWORK 能力 | Tactical Studio 入口位置 |
|---|---|
| 原有研究 URL 深链（`?team=...`, `?view=replay&map=...`, `?view=player&source=vlr/rib`） | `workspace.ts` 完整向后兼容 |
| 8 维战队筛选、CSV 导出 | `战队研究` 顶栏筛选 + 「导出当前分析 CSV」；`工作台` 页脚同样保留 CSV 导出 |
| 空间观察（站位热力/散点、交火图层、存活人数筛选、自定义矩形/多边形区域） | `战队研究 → 空间观察`（复用 `HeatmapExplorer.tsx` + `TacticalMap.tsx`，视觉同步暗色制图） |
| 进攻节奏（首杀时间矩阵、分布直方图、包点下包分布与区域击杀节奏） | `战队研究 → 进攻节奏`（保留 `TempoEvidence` 与自定义区域分类） |
| 独立双源选手研究（VLR 比赛表现 + RIB 回合影响） | `选手档案` 双页签，并新增双栏对比与 RIB 残局证据抽屉 |
| 视频补充数据与源视频盲标深链（`enrichment_review` / `enrichment_reference` / `omen_smoke` / `smoke_location`） | `回放室` 顶栏「补充数据」抽屉，盲标 URL 自动直达 `EnrichmentReferences` |

---

## 9. 实测验收记录（2026-11-23）

以下“已实现 / 已通过”均基于正式前后端（Vite `127.0.0.1:5173` + FastAPI `127.0.0.1:8001` 连接本地真实归档数据）的实测结果：

- **自动化单测与构建**：
  - `web/`: `npm test` **67 / 67 通过**（含新增 `clusters.test.mjs`、`broadcast.test.mjs`、`projection.test.mjs` 及更新后的 `workspace.test.mjs`）；`npm run build`（`tsc -b && vite build`）**0 错误通过**。
  - `tests/`: `pytest tests/test_round_replay_api.py tests/test_team_analysis.py tests/test_stances.py tests/test_stances_life.py tests/test_analysis_events.py` **55 / 55 通过**。
- **真实 API 浏览器端到端验收（`1440×900`、`1280×720`、`390×844`）**：
  1. `360-m1` Sunset（`Wolves Esports` vs `Titan Esports Club` 防守）：实测 **12 回合**、首杀 **10 / 12（83%）**、首杀后丢局 **3 / 10（30%）**；抽屉跨组勾选丢局 `R11` 与赢局 `R02` 组成 `队列 1/2` 进入回放室，按 `M` 保存备战观察，返回战队研究后筛选、抽屉分组与 `R11、R02` 勾选完整恢复。
  2. 同范围 `阵型聚类` `T+00:15`：实测 **`合格样本 8 / 12 局`**（排除 4 局）、3 个防守代表阵型（`R03` 4/8、`R09` 3/8、`R11` 1/8）；点击成员回合跳转 `00:15.0` 回放，返回精准回到原簇。
  3. 转播边界：`360-m1` R11 行动 `00:41.3` 打开 B 站转播落至 **`20:07`**（`page=1&t=1207`），显示独立播放提示、`回到当前地图时刻（20:07）`、B 站原页与 YouTube 备用链接；`360-m2` Haven 显示「逐图入口」（`page=2`，无 `&t=` 且不显示假同步按钮）；未登记比赛（`361-m1` DRG vs BLG）显示「当前比赛暂无已登记的赛事录像」与本机录像入口。
  4. 非演示样本：`Team Heretics`（Sunset，60 回合）工作台、战队研究、CSV 导出、阵型聚类（21/28 局）与 `361-m1` / `571-m2` 回放均由实时 API 驱动，无演示硬编码；`选手档案` 实测 VLR（`ZmjjKK` vs `Alfajer` 对比）与 RIB（`batujnax` vs `Kachoww` 对比 + `1v1` 残局抽屉跳转回放）均无布局溢出与重影。
  5. 移动端 `390×844`：纯二维回放室首屏不滚动即可同时完整呈现二维地图与攻方胜率读数/曲线/三轨时间轴，页面宽度 `≤ 390px` 无横向溢出。

---

## 10. 相关文档与历史版本标注

- [SPACE_TEMPO_IMPLEMENTATION.md](./SPACE_TEMPO_IMPLEMENTATION.md)：**部分持续适用**——后端 `/api/analysis/events` 数据口径、十图保守核心分区边界（`polygons.json`）及前端自定义矩形/多边形区域算法继续在 `战队研究 → 空间观察 / 进攻节奏` 中生效；文中的旧界面端口说明与 FIELDWORK 视觉描述已由本文替代。
- [FIELDWORK_IMPLEMENTATION.md](./FIELDWORK_IMPLEMENTATION.md)：**历史归档**——记录 2026-09-17 初代 `FIELDWORK` 前端迁移与对比度验证，其界面壳层、浅色默认主题与旧版纯曲线复盘页已被 Tactical Studio 正式替换。
- [PLAYER_STATS.md](../PLAYER_STATS.md)：**持续适用**——VLR 比赛统计 SQLite 构建、API 与部署运维说明。
- [RIB_DATA_FORMAT.md](../RIB_DATA_FORMAT.md)：**持续适用**——rib.gg 2026 二维回放 JSON 结构与覆盖范围说明。
