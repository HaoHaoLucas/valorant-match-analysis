# 选手比赛统计与部署

选手研究默认进入 VLR 比赛统计。目录可按赛事、起止日期（含两端）、战队、特工、选手名称、最少地图数筛选，并支持排序和分页。选择选手后进入独立资料页，保留赛事/日期/战队/特工范围，展示统计汇总、近期系列赛、逐图记分板及特工池。特工总览可反向筛选使用该特工的选手。筛选状态保存在 URL，支持刷新、分享及返回目录。

VLR 比赛统计存放于 `exports/vlr/vct_2026.sqlite`。现有 rib.gg 回放/WPA 保留在选手研究的另一个入口；两种来源使用独立 ID，不通过昵称猜测身份对应关系。VLR 的 ACS/ADR/HS 不能作为 rib.gg 回放提供逐次伤害、爆头或射击轨迹的证据。

## 统计口径

- ACS、ADR、KAST 按包含该指标的地图回合数加权。上游记分板已四舍五入，汇总也会有相应误差。
- K/D 为总击杀 / 总死亡；分母为 0 时返回空值。缺失指标不当作 0。
- HS 为单图百分比均值。没有全样本各类命中次数，不能重建精确的全样本 HS%。
- 特工总览的出场数是选手地图出场人次，同图双方相同特工分别计数。
- 日期沿用数据库保存的比赛日期，不额外假设上游缺少的时区。
- 系列赛比分始终按页面显示的双方顺序呈现。数据库选手战队常为缩写，系列赛战队为全名，不用字符串猜测选手胜负。

## 查询与缓存

新增接口在 `src/api/vlr_routes.py`：

| GET 路径 | 用途 |
| --- | --- |
| `/api/vlr/player-filters` | 数据覆盖、赛事、日期范围与筛选选项 |
| `/api/vlr/player-directory` | 有界分页选手统计 |
| `/api/vlr/players/{id}/profile` | 单选手汇总、特工、分页比赛与逐图数据 |
| `/api/vlr/agents` | 当前范围内的特工汇总 |

数据库读取使用只读连接和独立事务，SQL 使用参数绑定，日期过滤保留索引可用性。写入连接启用 WAL，读取与采集写入可并行。索引覆盖赛事/时间、选手/地图和特工/地图访问路径；目录不会返回全量逐图明细。

缓存保存已序列化 JSON，按数据库与 WAL 文件版本失效，TTL 为 60 秒；每个进程最多 256 项 / 32 MiB。同一进程同一查询的同时缓存未命中会合并执行，避免重复计算。HTTP 支持 ETag、30 秒浏览器/代理缓存及 30 秒 stale-while-revalidate。采集后的页面更新可能受 HTTP 缓存延迟影响。

## 启动与发布

开发仍使用现有完整 API：

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
cd web
npm run dev
```

首次发布已有 SQLite 数据库时，执行一次 schema/index 初始化（不会重采集或重写比赛）：

```powershell
python -m src.vlr prepare-api
```

为独立扩展选手统计流量，可启动不加载胜率模型的轻量服务：

```bash
python -m uvicorn src.api.player_service:app --host 127.0.0.1 --port 8002 --workers 4 --no-access-log
```

部署时由 Nginx/CDN 提供 `web/dist` 静态资源，将以上四种选手 API 路由转到 8002，其余 `/api/` 继续转到完整 API。worker 数按 CPU/内存和压测确定；缓存为每 worker 独立。独立服务只提供新增统计接口。应在发布前完成索引初始化，服务请求不执行 DDL。

SQLite/WAL 使用同一台机器的本地磁盘，采集保持单写入进程；不要将 WAL 库置于跨机器共享网络文件系统。多机扩展可发布 SQLite backup API 创建的一致性快照到各只读实例，由代理分流；需要多机持续写入或更高容量时，再迁移到 PostgreSQL，并按实测考虑共享缓存。复制数据时不能只拷贝正在写入的主数据库文件而遗漏 WAL。

## 验证与容量边界

```powershell
python -m pytest tests/test_vlr_parse.py tests/test_vlr_player_stats.py -q
python src/benchmark_player_api.py --base http://127.0.0.1:8002 --requests 400 --concurrency 32 --output docs/design/player-api-benchmark.json
python src/benchmark_player_api.py --base http://127.0.0.1:8002 --requests 400 --concurrency 32 --cold --output docs/design/player-api-cold-benchmark.json
```

`docs/design/player-api-benchmark.json` 记录本机 HTTP 并发结果，包括实际样本范围、并发数、延迟、吞吐和错误数。另一个 `player-api-cold-benchmark.json` 覆盖不预热、不同赛事/特工组合的查询。两者都不能当作生产 QPS 保证。上线前应对目标服务器、真实筛选分布、缓存未命中、持续采集和网络延迟重新压测。

前端研究页面按需加载，选手页不会提前下载团队空间分析和回放图表代码。浏览器验收脚本为 `python web/tests/verify_player_stats.py`，输出桌面、平板、手机及明暗主题截图和交互检查记录。

完整 API 已改用此前的 Miniconda Python 3.10.13 环境（`python`），LightGBM 4.6.0 及训练所需依赖均已存在，不需要在系统 Python 3.12 中重装。保留默认 lifespan 加载模型。已验证 `enhanced`、`l1l2l3`、`l1l2`、`l1` 四个模型对 360-m1 的第 1 / 13 回合实际预测，曲线非空、概率有限且在 0–1 内、时间有序、终局概率与回合结果一致。新增选手统计同时可用。启动时应显式指定这套解释器，避免 PATH 中的系统 Python 覆盖项目环境。
