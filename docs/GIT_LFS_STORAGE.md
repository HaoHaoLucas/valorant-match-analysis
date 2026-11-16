# Git 与数据存储规则

## 纳入版本管理的内容

| 内容 | 方式 |
|---|---|
| 源码、测试、项目文档、依赖声明与锁文件 | 普通 Git |
| `exports/vct_2026/` 原始 RIB 回放、索引和比赛元数据 | 普通 Git，保持采集字节；大型回放关闭逐行 diff |
| `exports/vod_enrichment/configs/`、`sources/` 与必要的小型素材清单 | 普通 Git；引用的媒体需另行准备 |
| 既有 `exports/winprob/lightgbm/map_meta.parquet` | 小型部署元数据，使用 Git LFS |
| 既有小型 `artifacts/match_winprob_v1.joblib`、`artifacts/round_winprob_v1.joblib` | 保留既有部署文件；不代表其他模型自动获准入库 |

## 留在本地的内容

- 非最终模型、训练快照、生成数据库、视频、依赖下载缓存和临时训练目录。
- 轨迹批次、预测结果、验证证据、运行报告和人工核验记录；人工记录需要独立备份，不能假设重跑即可恢复。
- `exports/winprob/lightgbm/models/`、`snapshots.parquet`、`ability_cds.jsonl` 等未确认最终状态的模型或派生数据。
- 个人助手配置、用户目录、机器路径、凭据与本机设置。

非最终版大文件不得提交。确认最终版本后，也应明确版本、用途和发布方式，再决定单独发布数据或模型；不能因为文件已在磁盘或旧历史中就自动上传。不要整体忽略 `exports/`，其中的原始 RIB 回放和必要配置仍需保留版本管理。

新克隆不包含完整运行环境或所有分析数据。数据库、模型、视频、分析事实表及运行批次需构建或单独准备。视频依赖按 `src/vod_enrichment/valoscribe.lock.json` 下载并校验，依赖缓存不重复提交。

## 安全检查

只暂存明确文件，不在根目录盲目执行 `git add .`。代码工作只查看指定路径的差异和状态；大型 LFS 文件的 clean filter 可能在宽泛的 Git 检查中产生昂贵的临时副本。

```powershell
git status --short -- src web tests docs README.md CONTRIBUTING.md requirements.txt .gitignore .gitattributes
git diff --stat -- src web tests docs README.md CONTRIBUTING.md requirements.txt .gitignore .gitattributes
git ls-files -ci --exclude-standard
git check-ignore -v -- exports/winprob/lightgbm/snapshots.parquet
git check-ignore -v -- exports/vod_enrichment/trajectory/runs/example/observations.jsonl
```

已跟踪但匹配忽略规则的文件应核查；`.gitignore` 不会自动取消跟踪。需要取消跟踪时保留本地文件，不通过强制添加绕过存储规则。

检查暂存对象大小可使用 `git ls-files --stage` 与 `git cat-file --batch-check`。提交前检查凭据、个人路径、缓存及超过 50 MiB 的普通 Git 文件。

不要将 `snapshots.parquet` 重新加入跟踪，也不要关闭全局 LFS filter 来绕过大文件处理。其他 Parquet 部署文件沿用明确的 LFS 规则。

不要为释放磁盘而删除 `.git`、`.git/lfs/objects` 或原始回放。LFS 临时清理只针对逐个核实、不再使用的 `.git/lfs/tmp` 文件；工作区和人工核验记录的清理必须先确认备份与归属。

开发与提交流程见 [CONTRIBUTING.md](../CONTRIBUTING.md)。
