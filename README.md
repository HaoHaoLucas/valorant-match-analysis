# Valorant Match Analysis

面向 Valorant 比赛复盘、战队研究与选手表现分析的工具项目。

目标是把比赛统计、二维回放和赛事录像组织成可追溯的分析工作流：**选择比赛与研究对象 → 确定样本 → 观察表现、空间和节奏 → 回到具体回合核验**。录像识别、小地图轨迹恢复和 HUD 读取用于补充分析所需的数据，是整体比赛分析中的一个模块。

## 分析方向

- **战队研究**：按赛事、地图、攻守方和样本条件观察表现，分析站位分布、进攻节奏、下包后与回防等关键局面。
- **选手研究**：查看逐图统计、特工池、近期比赛，以及基于回放与模型计算的事件贡献和残局样本。
- **回合复盘**：将二维位置、击杀与下包等事件、胜率曲线和视频证据放在同一研究上下文中。
- **数据补充与核验**：整合不同来源，保留出处、冲突、缺失和不确定性，让分析结果能够回到原始证据。

## 当前实现

以下描述已有代码入口，不代表所有功能在缺少本地数据时均可直接使用，也不代表研究模型已通过独立准确率验收。

| 模块 | 已有实现 | 主要依赖或边界 |
|---|---|---|
| 比赛目录与回放 | 赛事、系列赛、地图和回合查询，二维回放与事件浏览 | RIB 回放覆盖范围有限；不是完整 3D demo |
| 战队研究 | 地图表现、空间分布、阵型与节奏观察、来源回合和样本导出 | 需要构建相应的分析事实表 |
| 选手比赛统计 | VLR 选手目录、筛选、资料页、逐图数据和特工汇总 | 需要单独准备 VLR SQLite 数据库 |
| 胜率与事件贡献 | 胜率模型接口、曲线、事件 WPA 和残局分析入口 | 需要匹配的模型、快照及派生数据；结果属于模型估计 |
| VOD 数据补充 | 视频对齐、HUD 读取、身份候选、轨迹重建与人工复核工具 | 仍处于开发和验证阶段；独立准确率尚未验收 |

前端当前使用 **Tactical Studio** 作为正式研究工作台（参见 [界面设计与开发入口](docs/design/WORKBENCH_DESIGN.md)），部分视频模块保留 `valoscribe` 命名；仓库名称描述整体比赛分析方向。

## 数据来源与解释边界

| 来源 | 主要用途 | 使用边界 |
|---|---|---|
| rib.gg 二维回放 | 位置与朝向、击杀、技能施放、经济和状态时间线 | 位置通常约 1 Hz；没有高度、逐次伤害量、爆头标记或完整技能几何 |
| VLR 比赛统计 | 阵容、逐图记分板和选手统计 | 与 RIB 使用各自的 ID 和统计口径；不是 Riot 官方接口 |
| 赛事录像 | HUD、身份、位置、技能及时间对齐的补充证据 | 受遮挡、镜头切换和画质影响；识别结果保留来源与不确定性 |
| 本地派生数据与模型 | 分析事实表、胜率和事件贡献 | 不冒充官方统计；样本覆盖、模型误差和验证状态需单独说明 |

实际赛后分析采用有出处的多来源辅助输入；独立评估保留 `video_only` 分支。机器之间的一致、输出覆盖率和测试通过不能替代准确率验证。RIB 文件格式与历史覆盖说明见 [数据格式文档](docs/RIB_DATA_FORMAT.md)。

## 后续规划

1. **完善比赛数据基础**：统一样本筛选和来源说明，明确跨来源身份映射、覆盖缺口与冲突处理。
2. **加深战队与选手分析**：加强空间、节奏、关键局面与选手表现之间的关联，并提供可比较的样本口径。
3. **补齐录像中的结构化证据**：继续推进位置、身份与生命状态恢复，以及 HUD 和技能信息的核验。当前轨迹主线服务于这一数据补充目标。
4. **完善复盘工作流**：打通统计、来源回合和录像之间的跳转，逐步建设对比、批注和报告能力。
5. **建立持续评估与交付流程**：分别验证软件行为、数据一致性和模型准确率，明确模型与数据版本。

以上是建设方向，尚未完成的报告、协作或识别能力不作为已交付功能宣传。详细设计与研究计划见文末导航。

## 本地运行

以下命令从仓库根目录执行。基础分析服务与视频识别可以使用不同的 Python 环境，视频环境另见 `requirements-vod.txt` 及对应模块文档。

### 安装依赖

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

前端安装：

```powershell
cd web
npm ci
```

### 启动服务

仓库根目录启动 API：

```powershell
.venv/Scripts/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

另开终端启动前端：

```powershell
cd web
npm run dev
```

前端默认地址为 `http://localhost:5173`，开发代理将 `/api` 转发到 `http://127.0.0.1:8001`。缺少模型或派生数据的功能需要补齐相应输入；启动服务不等于已经具备全部分析数据。

### 准备分析数据

- 原始 RIB 回放及目录索引位于 `exports/vct_2026/`。刷新入口为 `python src/refresh_vct_2026.py`；浏览器采集使用 `src/vct_browser_job.js`、`src/vct_harvest_bundle.py` 与 `src/vct_save_server.py`。
- 战队事实表可用 `python -m src.team_analysis build-facts` 构建。
- VLR 统计库通过 `python -m src.vlr fetch` 准备；已有数据库的 API 索引初始化使用 `python -m src.vlr prepare-api`。详见 [选手统计文档](docs/PLAYER_STATS.md)。
- 胜率曲线与 WPA 需要匹配的快照和模型；相应数据就绪后使用 `python -m src.wpa build` 构建贡献事实表。
- 录像、运行批次、人工核验记录、数据库和非最终模型不随 Git 自动分发，需在本地配置或单独准备。不要把生成结果当作原始数据重新提交。

## 目录

```text
src/api/              API 与模型服务接口
src/team_analysis/    战队分析事实表与统计
src/vlr/              VLR 数据采集、存储与查询
src/wpa/              事件贡献与残局分析
src/lightgbm/         胜率数据处理与模型相关代码
src/nn/               神经网络模型研究
src/vod_enrichment/   录像补充、识别与复核工具
web/                  React / TypeScript 前端
tests/                Python 测试
docs/                 数据契约、设计与模块说明
exports/vct_2026/     原始 RIB 回放与目录索引
```

## 开发与文档

开发遵循 [GitHub Flow 与分支规范](CONTRIBUTING.md)。原始回放和必要配置保留版本管理；非最终大文件和个人配置留在本地，具体见 [存储规则](docs/GIT_LFS_STORAGE.md)。

- [战队研究与复盘界面设计](docs/design/WORKBENCH_DESIGN.md)
- [选手统计与部署](docs/PLAYER_STATS.md)
- [录像多来源辅助分析](docs/VOD_HUD_ASSISTED.md)
- [HUD 信息模块](docs/HUD_INFORMATION_MODULE.md)
- [录像轨迹转化计划](docs/VOD_MINIMAP_CONVERSION_PLAN.md)
- [阶段 1 工程入口](docs/VOD_TRAJECTORY_STAGE1.md)
- [轨迹重建与验证边界](docs/TRAJECTORY_RECONSTRUCTION.md)
