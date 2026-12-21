# 回合胜率离线验证

`experiments/winprob` 从一个不可变的 Enhanced 发布包开始实验。所有处理后的数据、权重、预测、实验报告和新增回放都写到独立目录。服务仍读取原来的 schema 4 发布包。实验的特征和神经网络张量使用 schema 5。

## 评测约定

| 项目 | 规则 |
| --- | --- |
| 样本 | 行动期开始后、终局前的 1 秒格点。事件与格点重合时计一次。排除纯事件和终局。 |
| 主指标 | 每回合先平均格点平方误差，再对回合等权平均。切片只在该切片内重算每回合均值。 |
| 方向 | 候选减当前 Enhanced，负数表示改善。开发对照复核发布包的折外预测，盲测直接加载发布权重。 |
| 训练 | 继承发布包的五个时间前向折，按整日、整系列切分。VCT 每回合总权重 1，VCL 为 0.25。早停只用训练段尾部，选定轮数后用完整外折训练段重拟合。 |
| 选择 | 只在第 2 折起的 VCT 折外样本上比较。某折只有 VCL 时不贡献 VCT 选择分。校准、融合与残差训练只读取更早的折外预测。 |
| 区间 | 在每个时间折内对系列有放回配对重采样 1,000 次，保留系列内所有回合及重数。盲测作为单一时间段。使用 2.5% 和 97.5% 分位数，种子 42。 |
| 通过 | 整体差值区间上限严格小于 0。未下包 5v5、第 1 或 13 回合、已下包三项上限分别不超过 +0.002。缺失切片或不足两个独立系列无法通过。 |
| 辅助指标 | LogLoss 和等宽 10 箱 ECE 按时点评分。耗时是批量模型预测的每时点均值，包含所需父模型，排除数据投影和训练。不同硬件及并行负载会影响结果。 |

开发集用于选型。所有新发现的组合也属于探索性结果，区间没有针对多次候选筛选做校正。按主指标从通过全部门槛的 RIB 候选中选一个。如果没有模型整体通过，只记录守住三个关键场景的最佳诊断候选，禁止给出切换建议。实际切换需要独立决策，任何命令都不会写默认权重。

## 输入和环境

从仓库根目录运行。树模型使用项目 Python 依赖。完整神经网络训练另需支持 CUDA 的 PyTorch。采集器另需 Playwright 和可用的浏览器。以下 PowerShell 示例使用这些环境变量，路径均指向本地数据。

| 变量 | 内容 |
| --- | --- |
| `WINPROB_ARTIFACT` | 含 `COMPLETE`、清单、词表、快照、折外预测和三份树模型的 Enhanced 发布目录 |
| `WINPROB_RUN` | 全新的独立输出目录。保留冻结记录、权重和预测以便复核。 |
| `RIB_ROOT` | 含 `catalog.jsonl` 及原始回放的输入根目录 |
| `VLR_DB`、`VLR_CROSSWALK` | 只读 SQLite 与 RIB 身份映射，用于独立历史实验 |
| `HUD_INPUT` | 含来源哈希和逐回合路径的 `analysis-input.json`，可一次提供多份 |
| `BROWSER_PYTHON` | 装有 Playwright 的 Python 解释器 |

### 1. 冻结开发样本并复现基线

```powershell
$run = $env:WINPROB_RUN
$artifact = $env:WINPROB_ARTIFACT
$rib = $env:RIB_ROOT
python -m experiments.winprob.data --run $run --artifact $artifact
python -m experiments.winprob.tree --run $run
python -m experiments.winprob.audit --run $run --artifact $artifact
python -m experiments.winprob.revival --run $run
python -m experiments.winprob.ablation --run $run --models l3 enhanced
```

`control_check.json` 要求重训对照和发布时的原始折外概率在同键上误差不超过 1e-12。首次观测前不回填状态。显式复活后，五秒前的 HP 按当时存活状态重新计算。原始矩阵仅用于复核旧发布包。修复矩阵另存，差异保留键和摘要。

### 2. 序列与残差

```powershell
$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path (Get-Location) 'src'
    python -m experiments.winprob.sequence_inputs --run $run --artifact $artifact
    python -m experiments.winprob.sequence --run $run --artifact $artifact
    python -m experiments.winprob.sequence --run $run --artifact $artifact --tree-name v5_enhanced --models residual_mlp residual_tcn --with-snapshot
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
```

旧快照缺少逐槽存活位时使用 HP，并对每个时点核对两队存活数。生命未知、活着但缺少位置、有效位置各自保留。位置使用归一化坐标，速度仅在训练前缀估算尺度。每回合抽取最多 32 个训练时点后恢复完整回合的权重。早停和预测使用完整格点。SetTCN 的两个版本使用 7 和 21 帧感受野，SetGRU 使用相同的因果窗口。残差网络不接收树在自身训练集上的拟合值。第一折没有更早的树预测可供训练，直接沿用树预测。

### 3. 单源空间、局前先验和已施放大招

```powershell
python -m experiments.winprob.replay --run $run --rib $rib
python -m experiments.winprob.spatial --run $run --artifact $artifact
python -m experiments.winprob.ablation --run $run --models clean_xy position age_remove age_quality regions formation approach tactical invariant invariant_no_age
python -m experiments.winprob.prior --run $run
python -m experiments.winprob.mixture --run $run --name v5_prior_fusion --base v5_enhanced
python -m experiments.winprob.ablation --run $run --models prior_feature prior_offset
python -m experiments.winprob.ultimate --run $run
python -m experiments.winprob.ablation --run $run --models ultimate age_ultimate seeds_345 seeds_678
python -m experiments.winprob.ensemble --run $run
python -m experiments.winprob.parity --run $run --rib $rib --artifact $artifact
python -m experiments.winprob.audit --run $run --artifact $artifact
```

- 位置超出边界 10% 以上且观测前 20 秒内有 `kill-contract` 的记录标成疑似场外决斗。异常、决斗和未知位置不参与正常地图计算。该规则是可核查的近似判断，无法确定每名决斗参与者。Abyss 几何取自 [Valorant API 地图报点](https://valorant-api.com/v1/maps)，只对新空间处理生效。
- 复用现有二维区域多边形。区域装备总值作为火力代理。局部支援按归一化二维距离计算，不表示有视线或可穿墙。分别试验保留位置年龄、移除、只保留缺失或超过两秒的标记。空间聚合版去除每个槽位的 XY，保留原有特工及武器信息。
- 先验按回合生成一次，队伍强度、地图攻防、阵容连续性和选手表现只使用比赛日之前的历史。每个验证折固定系数。分阶段融合使用更早 VCT 折外数据。外部初始分只在原始 margin 上加一次。
- 大招来自已发生的 RIB 施放事件，技能表依据 [Valorant API 特工技能](https://valorant-api.com/v1/agents?isPlayableCharacter=true)。缺失的就绪状态不从未来施放推断。
- `v5_nine_seeds` 和 `v5_spatial_mean` 都平均九份模型，前者只改变随机种子，后者采用三种空间表示。`v5_postplant` 是探索性组合，只在已经下包的格点改用移除位置年龄的模型。
- `parity.json` 逐图验证旧版基线、复活修复、空间及大招特征与实际推理顺序。任何缺键、标签或折号错配都应先查明原因。不要把旧结果复制为新缓存。

### 4. 独立数据源对照

```powershell
python -m experiments.winprob.prior --run $run --database $env:VLR_DB --crosswalk $env:VLR_CROSSWALK
python -m experiments.winprob.hud --run $run --inputs $env:HUD_INPUT
python -m experiments.winprob.sources --run $run
python -m experiments.winprob.export --run $run --contrasts
python -m experiments.winprob.stability --run $run --models v5_postplant v5_age_remove
```

A 是按固定规则选择的 RIB 模型。B 补充 VLR 历史，排除已映射或存在歧义的系列及相同队伍日期相差一天以内的重复赛程。身份关联只在已知日期之后生效。若 A 没有历史先验，再用同一方法增加只含 RIB 的历史对照，以区分算法和数据源的收益。报告全样本、至少一队有新增历史、两队都有新增历史三种覆盖。

C 读取身份一致且已确认直播的 HUD 数据。拒绝身份或特工冲突，即使合并结果中的标准名称与名册一致。只有对齐窗口的最晚可能时刻已过去、延迟上界已知且置信度达标的读数可以参与。窗口误差必须覆盖对应视频片段的时钟拟合误差与延迟不确定性之和。只保留最近两秒的读数，按当前时刻构造大招和技能资源。若无合格读数或没有更早的训练折，报告原因和覆盖率，不产生效果分数。B 与 C 分别通过后才计算 D。在完全相同的 HUD 子集上比较各组。

`report/ablations.csv` 记录相对默认模型的结果，`slices.csv` 保留各场景及每张地图，`contrasts.csv` 记录消融间的直接差值。`sensitivity` 使用另一随机种子和 10,000 次重采样，并记录逐次去掉一个系列的影响及下包瞬间概率跳变。此诊断不改动门槛。

### 5. 全新系列盲测

```powershell
python -m experiments.winprob.blind --run $run --artifact $artifact --rib $rib --freeze
$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path (Get-Location) 'src'
    foreach ($eventId in 151, 43, 85) {
        & $env:BROWSER_PYTHON -m experiments.winprob.acquire --run $run --artifact $artifact --event-id $eventId
    }
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
python -m experiments.winprob.inventory --run $run --artifact $artifact
python -m experiments.winprob.blind --run $run --artifact $artifact
```

采集和结构清点可提前进行，预测效果必须在冻结后才允许读取。采集器使用比赛页实际回放标识，限速访问并处理服务端重试提示。遇到访问限制时保留已取得的文件。2026 赛事表之外的新 VCT 赛事可用 `--event-json` 传入经核对的 `event_id`、`event_name`、`slug`、`tier` 和 `circuit`。同一赛事的完整清单不可重复写入。

冻结前从带键的预测重新评分，核验默认包，按开发数据重拟合并重新载入唯一候选，使用开发回放核对服务概率和标签独立性。保留同一代码版本和环境。冻结清单包含规则、数据、处理代码、词表、权重和开发证据的摘要。

只接收严格晚于 2026-08-31 和所有已登记比赛、系列完整且具备行动时钟与独立位置快照的 VCT 回放。少于 30 个有效系列时，`blind/status.json` 明确记录零预测，并允许补充其他赛事。当数量足够时，先封存样本，再将两组预测与校验值一起发布到本地不可覆盖的目录，最后评分一次。若预测已经封存而报告尚未完成，重启只读取原预测。旧锁定集、事件时点、推算的行动期起点和不合格回放均不能补数。

每张地图至少需要一次独立位置观测。该坐标必须属于存活的在场选手，且在至少一个终局前评分格点仍为该选手的最新观测。这项最低要求用于排除仅有事件画面的回放，不能保证每秒覆盖完整。达到系列数门槛后，程序会在封存样本前逐图检查实际特征投影，不调用模型。

旧 Phase 2 报告与这一轮分开解释。新版 Phase 2 工具从清单重建整日分配、核对来源和行身份，按键排序后冻结开发选择与输入摘要，再保存逐时点预测。若历史运行缺失预测记录，验收命令拒绝重新训练旧候选来替代当时的结果。旧 NN 单模型诊断同样要求明确的排除清单、日期、来源和可评分格点。两条路径均不能用旧系列替代新盲测，也不能给出正式切换建议。
