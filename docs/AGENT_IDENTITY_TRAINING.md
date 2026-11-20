# 29 特工身份训练与验收

本实现新增独立的 29 类数据契约、训练/推理包和评估入口，不修改旧权重、`labels.json` 或 active 指针。模型身份输出仍不是玩家 UID 绑定结果。公开框不能证明圆心几何正确。

## 已执行与当前阻塞

`exports/vod_enrichment/trajectory/agent-identity/20261115/public-v7-audit-03/` 已实际审计 3,546 张公开图片、21,643 个有效候选框、1,211 个父帧和 17 组完全相同的解码图片。公开原始 split 不代表独立比赛隔离。类别规范化保留 Ally/Enemy 原类别、原框、来源、文件及像素 hash；无法证明来源的内容只能进入训练候选。

当前公开候选全部保持 pending，未伪造人工标签或启动正式训练。所有 29 类已核验训练/验证/独立测试样本数均为 0。`evaluation-readiness-03.json` 是对该真实 manifest 的正式门槛检查：失败原因是 29 类样本门槛均未满足，准确率和正式验收为 null。

`evaluation-smoke-01/` 实际执行了随机初始化 ResNet18 → 包导出 → CPU 图片推理 → 预测冻结 → artifact hash 核对 → 评估 JSON。未校准模型全部拒绝，accepted_count=0，formal_acceptance=null。该链路验证只说明接口可运行，没有真实训练或准确率证据。单元测试还覆盖错误类别/非玩家 FP、正确覆盖率与接受率区别、缺类 null、series bootstrap、泄漏和篡改拒绝。

## 数据与人工清洗

29 类顺序唯一来自 `src/vod_enrichment/agent_identity_data.py:MODEL_AGENTS`，模型另加 `non_player`，与检测器旧 54 类严格分开。每条记录保留 `sample_id`、source/series/group、父帧、原类别和框、来源 SHA256、裁剪像素 SHA256、split、readability、is_player、review_state、identity_eligible、geometry_eligible 和候选暴露状态。

审核页展示原图红框和放大 crop，每项需明确确认/更正或拒绝；未操作保持 pending。导入绑定原记录 protected hash，不能修改来源、split、几何合格或已有参考。候选已展示必须保留 prediction_seen=true，不能重新包装为盲测。公开 player-minimap、翻转/旋转、HUD 和过小不可读图应分别标注；公开框即使身份确认，仍不能填补真实比赛圆心几何验收。

正式每类训练至少 300 张，其中真实比赛至少 100 张且覆盖至少 3 个 series；首轮可执行门槛为每类 100 个已审阅唯一 crop，仍需验证集含全部类别、非玩家和可读性监督。正式验证每类至少 60 个未用真实 crop；独立测试每类至少 100 个未用真实 crop，至少两个保留 series。未知 series、父帧、source-family 或像素跨 split 一律阻塞。重复 crop 和增强副本不能填数量门槛，旧开发集不得重命名为独立测试。

## 可运行命令

以下在仓库根目录的 PowerShell 运行。输出目录使用新的名称，模型和证据保持在被忽略的 `exports/vod_enrichment/`；不要覆盖原数据。训练命令在当前 pending 数据上会明确阻塞，这是预期行为。

```powershell
$py = '.\.venv-smoke\Scripts\python.exe'
$run = 'exports/vod_enrichment/trajectory/agent-identity/20261115'
$manifest = "$run/public-v7-audit-03/manifest.json"
& $py -m src.vod_enrichment.agent_identity_train readiness --manifest $manifest --output "$run/training-readiness-new.json"
& $py -m src.vod_enrichment.agent_identity_evaluate readiness --manifest $manifest --output "$run/evaluation-readiness-new.json"

# 导入逐项人工结果到新快照，保留原始manifest。
& $py -m src.vod_enrichment.agent_identity_data import-review --manifest $manifest --review 'review-result.json' --out "$run/reviewed-new.json"

# 以下使用真正清洗且分割隔离的新manifest；当前候选不满足训练门槛。
$clean = "$run/clean-reviewed.json"
& $py -m src.vod_enrichment.agent_identity_train train --manifest $clean --output "$run/resnet18-seed42-new" --architecture resnet18 --seed 42 --microbatch 16 --device cuda
& $py -m src.vod_enrichment.agent_identity_train train --manifest $clean --output "$run/convnext-tiny-seed42-new" --architecture convnext_tiny --seed 42 --microbatch 8 --device cuda

# 仅用validation拟合温度和拒识阈值，必须有全29类每类60个唯一crop及负例。
$package = "$run/resnet18-seed42-new"
$val = "$run/validation-predictions-new"
& $py -m src.vod_enrichment.agent_identity_train predict --manifest $clean --package $package --split validation --output $val --device cpu
& $py -m src.vod_enrichment.agent_identity_evaluate calibrate --predictions "$val/predictions.json" --metadata "$val/freeze.json" --manifest $clean --model "$package/model.pt" --output "$run/calibration-new.json"

# 独立预测阶段只使用图片白名单字段；不读取agent/readability参考。
$pred = "$run/predictions-new"
& $py -m src.vod_enrichment.agent_identity_train predict --manifest $clean --package $package --split independent_test --output $pred --device cpu --calibration "$run/calibration-new.json"
& $py -m src.vod_enrichment.agent_identity_evaluate freeze --predictions "$pred/predictions.json" --receipt "$pred/evaluation-receipt.json"
& $py -m src.vod_enrichment.agent_identity_evaluate evaluate --predictions "$pred/predictions.json" --metadata "$pred/freeze.json" --receipt "$pred/evaluation-receipt.json" --manifest $clean --model "$package/model.pt" --classes "$package/package.json" --policy "$run/calibration-new.json" --output "$pred/evaluation.json" --seed 1729 --bootstrap 1000
```

`--policy` 也可传独立校准 JSON，与预测时 `--calibration` 指向相同内容。classes/calibration/preprocessing 按规范化 JSON hash 校验，权重、manifest、package 和 predictions 按文件 bytes hash 校验。预测或权重被修改会先于参考加载而报错。receipt 为独占新建，已经存在就拒绝重写。receipt 证明评估前绑定了预测 bytes，不能单独证明操作者或模型从未见过参考；需要独立的预注册和保留来源审阅证据。

训练默认 ResNet18/ConvNeXt-Tiny ImageNet 初始化；预热 5 epoch、最多微调 60 epoch、patience10、AdamW、effective batch64，种子 42/43/44。身份与可读性为独立监督头，不可读玩家不能强行赋身份类别。

当前预处理已升级 v2：玩家身份 crop 通过共享 `agent_identity_geometry.render_aligned_crop`，从下载图片的源像素圆心/直径做一次浮点 affine 采样，圆直径外每侧保留15%上下文，输出128×128 RGB，图外填127灰。不再把公开bbox拉伸到128。原框只用于搜索ROI与原crop展示。non_player/unreadable 的原框监督通过显式负例路由保比例处理，不能冒充已对齐的玩家身份 crop。训练/推理校验原始文件、原框crop和规范crop的像素 hash；旧预处理包与v2明确分开。

YOLO 入口为 `prepare-yolo` 和 `train-yolo`，仅接受完整原帧、穷尽标注、已验证几何记录，不能把 crop 改当全图。缺少任一类或误用旧 54 类权重会阻塞。公开候选目前不能支持该正式检测训练。

## 指标与验收解释

| 指标 | 分母/含义 | 点估计目标 |
|---|---|---|
| clean macro top1 | 可读、已审阅玩家，每类 top1 recall 后对全部29类平均 | ≥97% |
| 每类 recall | 该类所有可读参考，包括被拒绝样本 | ≥90% |
| accepted precision | 所有接受输出，包括其他类别、非玩家和未支持标签造成的 FP | ≥99% |
| reliable coverage | 正确且接受的可读身份 / 可读身份参考 | macro ≥85%，每类 ≥70% |
| accepted coverage | 所有接受输出 / 所有评估记录；只表示接受率 | 不作为正确覆盖率 |
| negative false accept | 被接受的已审阅非玩家 / 已审阅非玩家 | ≤1% |

不存在的类别、无接受输出、无负例或未测层一律 null，不能记为 0 或通过。输出分别保留 readable/unreadable/unknown 分层。unknown/unsupported 接受尝试保留在精度分母并阻塞，不会偷偷删除错误。

置信区间按 series 整组 bootstrap，固定 seed1729，保留组内全部相关帧，禁止 frame IID。点估计门槛、统计样本门槛与 95% 区间门槛分别报告。若某些 bootstrap draw 缺类，则相应区间 null；只有一个 series 或来源未知也无法生成有效区间。少量 series、全成功样本产生退化区间仍不是“99% 保证”。

`evaluation_layer` 为 `gt_crop`、`detected_crop` 或 `trajectory_segment`。三层分别出报告，默认缺省字段只归入 gt_crop。detected-crop 需提供检测匹配和漏检记录；trajectory-segment 需要真实轨迹段、时间关联和身份连续性参考，不能把逐帧 crop 换个名字等价为轨迹能力。当前评估器计算身份聚合指标，尚不独立证明检测漏检、UID绑定或轨迹稳定性，formal_acceptance 始终保留 null 等待外部协议审阅。

温度和阈值只允许使用 validation；独立测试不能参与拟合、超参选择或失败后原地调阈值。`calibrate` 固定温度 grid 为 0.5/0.75/1/1.5/2/3/5，用原始 softmax 的 log(p)/T 后重新 softmax，按 NLL 选温度；不能直接对概率除温度。置信阈值 grid 为 0.5/0.6/0.7/0.8/0.9/0.95/0.97/0.98/0.99，non_player 上限和 readability 下限固定 0.5。先满足 precision≥99%，再选 macro reliable coverage 和最弱类别覆盖率；跨候选时再比较运行成本。缺类、负例、完整验证预测或无可行阈值时不授予 calibrated policy。输出绑定模型、manifest、validation predictions hashes。

当前候选默认 uncalibrated，会全部拒绝，尚无可用的实测校准阈值。测试只在选择和冻结后运行一次正式验收。开发结果、随机模型 smoke 和公开待清洗标签均不能宣称 independent test 通过。

## 圆心对齐与人工校正（2026-11-16）

`20261116/alignment-002/` 在原2475个审阅代表上实际提出圆/ellipse候选，仅6个通过当前保守启发规则，2469个拒绝。这6个仍是机器候选，未完成圆心/直径误差阈值校准，也没有人工确认；当前可用于身份训练的已确认圆心数量为0。邻居/头像内部小圆、框目标关联不明、圆弧不完整、多圆及非圆形拉伸必须继续隔离。统计只覆盖这2475个代表，不代表21643个公开框都已完成对齐。

新审阅入口位于 `exports/vod_enrichment/trajectory/agent-identity/20261116/alignment-review-003/index.html`，基于002提案，保留旧页面和原始manifest。页面显示原框、机器ellipse、候选圆、原crop、共享renderer生成的规范crop以及修改预览。原crop保持源像素宽高比；共享规范crop具有精确pixel hash。浏览器修改预览明确标为候选，不能与后端OpenCV采样结果默认为逐像素相同。

点击原图设置源像素圆心，浏览器以canvas原宽/显示宽还原坐标；直径输入单位为下载图片像素。人工需勾选“逐项确认当前像素圆心/直径”；修改坐标或直径会清除确认。可只确认几何而不修改身份：导出 `decision=alignment_only`，导入后身份仍pending。机器失败也可经此入口人工纠正，不能自动把bbox中点作为真圆心。

导入核验protected hash、原图SHA256、坐标空间、有限圆心/正直径及圆半径不越过源图边界。圆本身合法但15%上下文越界时允许灰pad，并保留truncated=true。人工校正重新调用共享renderer并记录 `alignment.aligned_pixel_sha256`；原机器提案、置信度和拒绝原因放入 `review_provenance.original_machine_proposal`，不能混作人工几何属性。训练读取规范crop时校验同一hash。

`human_confirmed=true` 仅表示审核者确认当前下载图像里的圆，不证明源视频原生分辨率、地图homography或真实比赛圆心误差。`geometry_verified`、`native_geometry_known` 和 `geometry_eligible` 仍为false，不能用人工像素对齐结果擅自打开检测器几何训练资格。机器accepted而无人确认时，正类训练与预测接受均需继续阻塞。

```powershell
$py = '.\.venv-smoke\Scripts\python.exe'
$align = 'exports/vod_enrichment/trajectory/agent-identity/20261116'
& $py -m src.vod_enrichment.agent_identity_data alignment-review --manifest "$align/alignment-002/manifest.json" --out "$align/alignment-review-new" --limit 30
& $py -m src.vod_enrichment.agent_identity_data import-review --manifest "$align/alignment-review-003/manifest.json" --review 'agent-alignment-review.json' --out "$align/alignment-human-reviewed-new.json"
```

浏览器已实际验证003首屏、原crop以128容器contain放大、canvas从源640显示为420时点击换算到源坐标384/352、导出alignment_only并在内存导入。JS错误为0，导入后身份仍pending、几何资格仍false，规范crop像素与训练loader完全相同。证据在003目录下 `browser-protocol-fixture-02/`；导出的确认字段仅为自动交互fixture，没有保存成正式人工参考或训练manifest。

待完成：真实人工校准和身份清洗；用独立实测圆心/直径参考建立机器接受误差门槛；补齐全29类真实比赛隔离训练/验证/独立测试；完成三层正式验收。浏览器自动测试中的人工确认字段只验证交互与数据导入，不属于人工标注或训练标签。

## 现有数据清洗快照（2026-11-16）

`20261116/public-clean-001/` 对21,643条公开候选实际校验原图、裁剪像素、类别映射和框范围，输出9,702条结构候选、31条优先复查、52条同像素身份冲突隔离，以及11,858条冗余记录。四个分区完整覆盖输入，原始标签不变。`manifest.json`保留每条分配原因；`candidate.json`是后续身份清洗的输入，仍不是已确认训练集。`index.html`可按类别和分区浏览全部非冗余裁剪，展开原图核对红框。

对于已知文件名前缀、同父帧且类别多重集合一致的增强版本，按可保留框数和头像清晰度选择整张代表图，保留该图所有玩家，包括敌我相同特工。未知来源的帧号不用于自动合并。完全相同像素的不同类别全部隔离，不以多数标签决定身份。助手视觉检查覆盖216个样本，标记51个问题候选；观察标记不等于人工身份真值，未被标记也不意味着已验证。原下载36张空标签图未自动转为非玩家负例。

```powershell
.\.venv-smoke\Scripts\python.exe -m src.vod_enrichment.agent_identity_clean `
  --manifest exports/vod_enrichment/trajectory/agent-identity/20261115/public-v7-audit-03/manifest.json `
  --visual-review exports/vod_enrichment/trajectory/agent-identity/20261116/cleaning-visual-001/assistant_visual_review.jsonl `
  --out exports/vod_enrichment/trajectory/agent-identity/20261116/public-clean-new
```

本地既有人审资料另存于`20261116/local-clean-inventory-001/`：170个唯一裁剪中，86个可读已知特工头像（81训练来源、5开发集），77个HUD任务，5个明确非玩家、1个不可读玩家、1个其他身份。历史九类训练75条的资格不变，额外6个Vyse标签保留供新契约适配；不能把旧数据“未接入新训练入口”误述成“没有人工身份标签”。原文件、原split及人审记录均保留。旧像素哈希按OpenCV BGR裸bytes验证，新精确去重哈希额外包含shape/dtype；详见本地快照的`hash-contract.json`。

本轮未恢复公开图片的未知增强方向或原生比例，未补充Veto/Miks，未启动真实训练。下一步是对保留候选完成身份/方向清洗、对接现有圆心裁剪，并适配既有人审标签；不要将结构清洗状态或助手观察直接作为训练真值。

## 已有圆心模型生成正方形裁剪

`agent_identity_square.py`使用当前active `circle-center-v2` 权重，在每张完整源图上运行一次推理，保留并核对权重、源图和推理参数hash。模型中心必须落在原头像框内，与框中心的距离不超过短边的0.35倍，并且是唯一、一对一关联；模型漏检、多个中心或共享中心均不回退到原框中心。

正方形以模型中心定位，边长至少为原框长边的1.3倍，并扩大到能包住整个原框。这里是依据原框范围确定裁剪尺度，不把检测器18像素位置代理框当成头像真实直径。中心取整每轴最多偏移0.5像素，源图内像素原样保存为RGB PNG，越界仅补127灰色。没有输出经插值放大的128图；图库的128尺寸只用于显示，默认最近邻，可切换平滑。

模型分数>=0.75列为高置信候选，0.25–0.75的匹配裁剪另列待复查；这是未经独立校准的分数分层，不是准确率承诺。主manifest保留全部原字段，在`square_crop`记录衍生路径、大小、源像素方框、检测结果索引、置信分层和hash；失败记录没有伪造图片。原始身份、人审资格与未知增强方向不变。

```powershell
.\.venv-smoke\Scripts\python.exe -m src.vod_enrichment.agent_identity_square `
  --manifest exports/vod_enrichment/trajectory/agent-identity/20261116/public-clean-001/candidate.json `
  --out exports/vod_enrichment/trajectory/agent-identity/20261116/model-square-new `
  --active exports/vod_enrichment/yolo/player-icons-finetune/active.json --device 0
```

`--limit-images N`可运行小批次；`--detections PATH`复用经过来源、模型及参数核对的检测缓存。该原像素正方形策略与前述ring直径归一化v2策略不同，未静默修改旧分类包的预处理；新分类训练必须显式接入本策略，才能保证训练和实际检测裁剪口径一致。

完整实跑位于`20261116/model-square-001/`：1,545图、9,702候选全部处理，保存8,237个正方形（7,790高分候选、447低分待复查）；1,282歧义关联与183未匹配记录不生成裁剪。根代理独立核验全部8,237个文件与源图有效区域像素相同，差异0；边长26–72像素、中位43，中心取整每轴最大0.5像素。12项测试和浏览器筛选/分页/预览切换通过。详情见该目录`report.md`、`root-acceptance.json`和`gallery.html`。

## 紧凑头像裁剪

`agent_identity_compact.py`在原圆心模型产物上调整裁剪尺度，不重新推理。常规边长为原框短边的1.10倍向上取整，替代上一版长边1.3倍并包住整个标注框的宽裁剪。该短边是实用尺度候选，不是经过测量的头像圆盘直径。27类92个样例的四方案对照显示，短边1.00倍容易裁掉头发/圆环，1.10倍更合适；原图拉伸、遮挡、误框和错误圆心仍需单独处理。

原框长宽比大于1.5或机器目视明确发现裁脸风险时，使用长边1.05倍的保守收紧版本，标记`geometry_review_required=true`，默认不列入图库主列表；疑似圆心偏移同样要求复查。原模型置信度分层保持不变，不能把高分等同于几何通过。长宽比大于1.3、较大偏心、邻近头像等另列风险标记。

每个新PNG仍是源图整数像素的正方形切片，取整最多造成每轴0.5像素中心偏移，没有插值放大。原`model-square-001`及其所有字段/图像均保留；新metadata写入`compact_crop`，原检测receipt的哈希、模型、检测索引、圆心、置信度和源图均核对后才允许复用。

```powershell
.\.venv-smoke\Scripts\python.exe -m src.vod_enrichment.agent_identity_compact `
  --manifest exports/vod_enrichment/trajectory/agent-identity/20261116/model-square-001/candidate.json `
  --visual-flags exports/vod_enrichment/trajectory/agent-identity/20261116/compact-probe-001/visual-flags.json `
  --out exports/vod_enrichment/trajectory/agent-identity/20261116/compact-square-new
```

新图库三列为原标注框、旧宽方图、紧凑方图，统一显示为128大小以比较头像占比；实际图片保留源像素尺寸。显示几何待复查项需启用对应开关。这个裁剪版本不等于已确认身份标签，也不代表已训练或已证明识别效果提升。

完整输出为`20261116/compact-square-001/`：8,237张新PNG全部通过根代理独立逐像素核验，圆心和旧文件不变。8,073张常规紧裁、164张保守收紧，165项强制几何复查包含后者及1项疑似偏心。边长中位43→32像素，第一张Sova为51→32；默认图库显示7,640个高分且无需强制几何复查的候选，其他风险仍以标记保留。新增8项测试及原square12项回归通过。最终对照、限制和检查结果见该目录`report.md`、`gallery.html`、`root-acceptance.json`。

## 统一数据包与实验读取入口（2026-11-16）

当前整理入口为 `exports/vod_enrichment/trajectory/agent-identity/20261116/unified-bundle-001/manifest.json`，配套 `index.html`、`counts.json`、`labels.json`、`preprocessing.json` 和分区清单。它合并公开紧凑裁剪与已有人工数据，完整保留 21,643 条公开来源及 170 条本地记录的去向。旧导入批次的修订版不重复计算；77 条 HUD 标注单列为另一任务，保留原文件路径、哈希和人审记录。

新范围为 28 名目标特工，排除 Miks 和 Hush（遐思）；当前实际有数据的为 27 名，Veto 缺失。`experimental_classes` 只包含有训练数据的特工及 `non_player`，`target_agents` 保留目标范围。旧训练器的 29 类定义与正式验收协议不在本轮修改。

本地 93 条头像相关记录含 86 条可读特工标签（81 条训练、5 条开发，包括新增接入的 6 条 Vyse）、5 条明确非玩家、1 条不可读玩家、1 条可读但身份未知玩家。后两条只训练可辨认性，身份目标为 ignore；未知不能当非玩家。59 张用已确认圆心和直径从原帧紧裁，先核对原帧哈希并精确复现旧 patch 来验证坐标空间；34 张旧 patch 保留原像素，仅补成方图，标明尺度未经验证。

每张已物化样本提供 `images/native/` 原生 RGB 方图，以及 `images/rgb128/` 标准输入。`compact-square-rgb128-v1` 只做一次 Pillow BILINEAR 缩放到 128×128，不额外裁剪、不拉伸宽高比、不灰度化。原生文件保留源像素；128 图是插值结果，不等于增加图像细节。这里的 `geometry_eligible` 只表示可用于此实验输入契约，不等于检测几何或正式验收通过。

公开高分、无强制几何复查的候选可以显式用于弱监督实验，`trust=public_weak`、`review_state=pending` 保持不变；助手检查和圆心模型分数不产生人工真值。其余有裁剪的样本在 review，未物化、冲突、冗余等在 excluded，并保留原因。原始 public train/valid/test 划分不被宣称为独立比赛测试；既有人审开发集仍隔离。原生和标准输入的相同像素跨标签冲突隔离，同标签重复保留一个主样本及别名来源；来源组不得跨训练／开发。

```python
from torch.utils.data import DataLoader
from src.vod_enrichment.agent_identity_bundle_loader import AgentIdentityBundleDataset

manifest = "exports/vod_enrichment/trajectory/agent-identity/20261116/unified-bundle-001/manifest.json"
human_train = AgentIdentityBundleDataset(manifest)  # 默认仅人审训练数据
mixed_train = AgentIdentityBundleDataset(manifest, allow_weak=True)
development = AgentIdentityBundleDataset(manifest, split="development")
batch = next(iter(DataLoader(mixed_train, batch_size=32)))
# image: N×3×128×128 RGB [0,1]
# 分别使用 identity_mask / readability_mask；保留 label_trust。
```

读取器验证相对路径、文件与像素哈希、共享缩放结果、标签掩码、分区和来源组。没有自动启动训练、选择模型或改动 active 检测器。该包使实验数据可直接读取；Veto 缺样、公开标签噪声、真实比赛来源的独立评估缺口仍需后续解决，不能据此宣称全特工识别达标。

## 辅助复核导入与批量确认

`agent_identity_assisted_review.py` 将带 packet 哈希的复核 JSON 导入新的本地目录，并生成预填复核页面。已确认项直接保留，可一次确认当前筛选，只修改例外项；默认可读仅是待确认建议，不能自动产生人工标签。改动身份字段后需再次确认，未知身份、不可读和几何问题不会被批量操作覆盖。草稿同时绑定 packet 和本次导入状态，避免旧草稿覆盖新导入的记录。

```powershell
python -m src.vod_enrichment.agent_identity_assisted_review `
  --packet './data/veto-collection-001' `
  --review './data/veto-collection-001-human-review.json' `
  --output './data/veto-human-import-new'
```

只有用户明确说明整批已复核玩家的可读性时，才添加 `--readability-statement '用户的原话'`。它补齐这些已提交记录中的空可读性字段，保留原值及声明来源；显式“不可读”、未提交项、未知身份和未确认的几何状态不被改写。原复核 JSON 按字节保存为 `original-review.json`。

导入检查 packet、清单和图片哈希、完整行 provenance、比赛划分及原帧裁剪像素；全部通过后才原子发布新目录。输出 `human-reviewed-manifest.json`、`summary.json` 和 `review.html`。身份、可辨认性和几何资格分别记录；几何未确认不擦除已确认身份，但阻止该裁剪进入可训练区。未勾选几何确认不等于人工判定裁剪错误。导入不修改原批次、现有训练集、模型或 active 指针，也不会因看见建议而把 pending 当作已确认。

复核页默认导出已确认的导入记录；新增候选必须经过明确确认。导出继续携带 packet、源帧与裁剪哈希，可再次通过同一导入器核验。输出批次保持本地忽略，人工记录需在工作树之外另行备份。

## Veto 补样与固定轮次更新训练

`agent_identity_veto_refresh` 在新目录生成自包含数据包，复用旧原生方图及 RGB128 文件，不覆盖旧数据、人工复核记录或模型。新增人工记录按已确认身份、可读性和几何状态导入；人工纠正的 Sova、Omen、Viper 保持原标签，身份未知只监督可读性。几何未确认、待复核、冲突及重复样本保留在记录中，不自动放入训练。原开发比赛仍隔离，新增来源先按整场比赛分配用途。

助手从新视频采集的头像单独标为 `assistant_weak`，只有显式 `--allow-assistant-weak` 才能训练，不能转成人工参考或开发集。其身份损失权重默认 0.25；公开弱标签为 0.5，人工标签为 1.0。弱标签不监督可读性。每张新增原生裁剪应记录原帧、裁剪坐标、文件哈希和标签来源；圆心检测器的代理框不用于推断头像直径。

以下命令中的路径应替换为对应本地绝对路径；每次使用新的输出目录：

```powershell
$py = '.\.venv-smoke\Scripts\python.exe'
& $py -m src.vod_enrichment.agent_identity_veto_refresh `
  --old-manifest $oldManifest --human-manifest $reviewedManifest `
  --weak-manifest $redManifest --weak-manifest $newSourceManifest `
  --allow-assistant-weak --out $bundleOut

& $py -m src.vod_enrichment.agent_identity_bundle_train train `
  --manifest "$bundleOut/manifest.json" --out $trainingOut `
  --warm-start $parentCheckpoint --epochs 20 --device cuda `
  --allow-assistant-weak --assistant-weak-weight 0.25 --weak-weight 0.5

& $py -m src.vod_enrichment.agent_identity_bundle_eval `
  --manifest "$bundleOut/manifest.json" --checkpoint "$trainingOut/epoch-020.pt" `
  --parent-checkpoint $parentCheckpoint --out $evaluationOut --device cuda
```

训练模型为 ResNet18 特工身份头和可读性头，目标为 28 名特工加 `non_player`，排除 Miks/Hush。从旧模型按类别名称复制权重，因此新增 Veto 不会造成 Viper、Vyse 等分类行错位。使用全量混合训练数据、类别平衡抽样和固定 20 epoch，选择最后一轮；开发集不选轮次、不拟合阈值。训练记录绑定数据、源代码、父模型及最终模型哈希，保存严格校验后的输入快照。

评估分别报告旧人工训练、旧开发集、新 Veto 人工训练及开发集、公开弱标签拟合和助手弱标签拟合；父模型未支持 Veto，比较时记为不支持。训练拟合与少量开发观察不代表独立比赛准确率。输出 `report.md`、`comparison.json` 和 `gallery.html`，不会自动修改 active 模型；这次训练也不新增阵营分类头。

## 固定圆心的边界重裁候选

`agent_identity_recrop` 针对某次真实训练快照中的公开弱标签生成独立重裁批次。旧标签框只限制边缘搜索范围；输出边长由固定圆心周围的径向边缘、表观椭圆及同源图至少三个独立目标的尺度一致性决定，不再直接使用标签框短边乘系数。原生图仍从源图整数坐标逐像素截取，RGB128 使用既有的一次双线性缩放。公开下载图的拉伸不被当作已恢复的原视频几何。

紧凑裁剪不再增加比例或固定像素的背景余量，只为整数中心取整保留总边长一像素余量。测量结果如果需要扩大旧框，标记 `compact_crop_would_expand_old_box` 并隔离，不强行截断，也不作为紧凑候选放行。饱和边缘分数相同时用未截断的边缘分数排序，避免搜索顺序偏向较小的内缘。正方形裁剪仍可能保留圆形头像四角的背景及原图圆环，不能视为头像分割。

```powershell
& $py -m src.vod_enrichment.agent_identity_recrop `
  --manifest $trainingManifest --snapshot $trainingSnapshot --out $newRecropDirectory
```

偏心风险、已有邻居风险、当前圆盘重叠、疑似黄色头像区域遮挡、低边界支持及缺少同帧尺度依据的目标进入隔离区。遮挡检查覆盖头像边缘，避免仅检查中心漏掉偏侧的 Spike；黄色规则只是遮挡候选，不产生技能或身份标签。旧圆心不移动；已有人工和新来源裁剪保持原样，开发资料不参与尺度选择。新像素的同标签重复、异标签冲突及与原开发/验证/独立测试图像的像素重合会阻止进入新训练候选。

输出保留每条原记录的身份、信任等级、分区、原图与旧裁剪哈希，另附新候选几何、原生图、标准输入及隔离原因。`candidate` 是可供显式弱监督实验选择的机器几何候选，不是人工确认或准确率验收；`quarantined` 的身份训练资格为假。该 manifest 是重裁覆盖清单，**不能直接替换原训练 bundle manifest**。训练前应显式应用候选清单并保留既有分区/掩码规则。命令不会启动训练、改动旧数据集或切换默认模型。`review.html` 提供状态和特工过滤以及新旧图对照。

## 裁剪后的模糊候选筛选

`agent_identity_quality` 读取固定的重裁清单，在原生裁剪的中央区域测量细节。仅为测量将亮度图统一到 32 像素，使用中央半径 10 像素的区域，减少圆环与地图线条对锐度的干扰；训练 PNG 不被重写或锐化。中央高频残差与拉普拉斯方差同时偏低时标为 `blur_suspect`，暂时关闭该覆盖清单的身份训练资格。边界细节、低对比度、小尺寸仅列为复核提示，不单独触发模糊隔离。阈值来自暴露样本的筛选性观察，未通过独立可读性标注验证，不能当作语义可读性分类器或准确率指标。

```powershell
& $py -m src.vod_enrichment.agent_identity_quality `
  --manifest $recropManifest --geometry-followups $geometryFollowups --out $qualityDirectory
& $py -m src.vod_enrichment.agent_identity_quality `
  --manifest "$qualityDirectory/manifest.json" --review $qualityReviewJson --out $reviewedQualityDirectory
```

`review.html` 默认仅显示疑似过糊样本，提供当前/原裁剪对照、特工与原训练候选过滤、逐张保留/隔离、本页批量保留、浏览器草稿和 JSON 导出。批量保留不会覆盖已有逐张隔离决定，未操作项仍未审。导入校验批次哈希、样本令牌、像素哈希和重复记录，记录 assisted/prediction-seen 来源；人工确认可读只解除模糊限制，不能解除原几何/身份门槛或明确的几何待查记录。

原身份、可读性标签、分区和文件保持不变；人工可读标签与自动筛选冲突单独报告。输出是可撤回的质量排除覆盖清单，仍不能直接替代训练 bundle，不启动重训或默认模型切换。未触发模糊筛选不代表图片已清晰、身份正确或几何验收通过。

## 将清洗覆盖清单合并为训练数据包

`agent_identity_clean_bundle` 将原训练 bundle 与最终质量覆盖清单合并，校验重裁清单的父级哈希以及原训练样本的完整覆盖。只替换仍可训练的公开候选原生图，并从新原生图生成一次 RGB128；既有人工/新来源图和开发图保持原字节。用户拒绝模糊、几何隔离和视觉过裁待查记录均不得重新进入训练，边界清晰度提示本身不排除样本。

```powershell
& $py -m src.vod_enrichment.agent_identity_clean_bundle `
  --parent $originalBundleManifest --quality $reviewedQualityManifest --out $cleanBundleDirectory
& $py -m src.vod_enrichment.agent_identity_bundle_train train `
  --manifest "$cleanBundleDirectory/manifest.json" --out $candidateTrainDirectory `
  --epochs 20 --batch-size 64 --device cuda --allow-assistant-weak
```

新数据包保留完整样本台账；排除项的有效 `split` 置空、`pool` 设为 `excluded`、监督掩码关闭，原分配保存在 `cleaning_parent_allocation`。原身份、可读性、信任等级和来源组保留；训练与开发之间不迁移样本。新旧原生像素及 RGB128 像素分别检查重复、冲突和开发集泄漏，开发记录优先保留。训练器的严格 loader 验证通过且全部目标类别仍有训练样本后才可开训。少量类别覆盖不代表该类别效果已达标。

如目标是验证排除坏数据后的重新学习，应从通用 ImageNet 权重开始，不传入旧身份 checkpoint 进行 warm start；否则旧身份权重仍可能包含被排除数据的训练影响。预先固定轮数，比较同一开发样本和完整视频片段，不按这些开发结果反复选轮次或阈值，也不自动激活新模型。

## 完整片段接入与轨迹归属对照

`trajectory_compact_video` 重读完整回合视频的原生帧，校验媒体与已有圆心检测/HUD 证据哈希及逐帧 PTS，用明确测量的头像直径生成原生紧凑方图，再调用共享 RGB128 模型。缓存复用范围为同一圆心模型的中心、布局检查、具名 HUD 队伍色证据及匿名几何短轨迹；不会重训检测器或读取 RIB 位置。配置明确列出模型哈希、`baseline_predictions`、`center_model_sha256`、`sources`（媒体、配准、阵容、头像直径/测量记录）、`clips`（键、证据路径/哈希）及 `identity_policy`。

逐帧身份与轨迹汇总分别保存。同特工出现在双方时，必须有独立队伍证据；单一特工也不能违背明确的队伍证据。轨迹汇总要求不同时间窗及不同像素的清晰支持，可向同一连续轨迹的前段传播；强身份冲突、同时占用同一 UID 的轨迹和无效布局会阻止传播。所有结果仍是机器候选，不转成人工标注或已校准概率。

```powershell
& $py -m src.vod_enrichment.trajectory_compact_video --config $clipConfig --out $clipRun --device cuda
& $py -m src.vod_enrichment.trajectory_compact_evaluate --run $clipRun `
  --selection $selection --reference $frozenHumanReference --config $clipConfig --out $clipEvaluation
& $py -m src.vod_enrichment.trajectory_compact_review --run $clipRun --config $clipConfig

# 使用含 OR-Tools 的现有环境；复用原生点追踪几何，不重新跑 GPU 跟踪。
& $trackingPython -m src.vod_enrichment.trajectory_compact_association `
  --predictions "$clipRun/predictions.json" --key $roundKey `
  --tracking $nativeTracking --validity $nativeValidity --config $clipConfig `
  --direct-bindings $rawDirectBindings --out $associationOut
```

全局关联先去除旧追踪中的身份/种子提示，再以当前模型清晰的逐帧结果作为机器身份依据；已传播的结果不能重新成为身份锚点。没有当前身份依据的求解路径不作为已归属追踪结果发布。原生逐帧位置、未知生死条件、推测位置和实测观测保持区分；求解器得到可行解不等于身份正确或遮挡位置准确。当前桥接拒绝含旧 UID 成员的群组输入，不能声称已解决三人完全重叠。

评估必须在 `frozen.json` 生成后执行，采用准确 PTS 下的一对一圆心匹配。分别报告特工分类、选手 UID 输出精度（含检测假阳性）、正确 UID 覆盖率及各来源结果；漏检保留在覆盖率分母，不可辨参考不当成负例。现有参考是已暴露的开发资料，部分来源也参与过训练。连续身份切换、真实不可见位置和全部 28 类的独立表现仍需另外核验；完整片段覆盖哪些特工由本场阵容决定。

## 独立阵营颜色模型与队伍绑定

`agent_team_color` 训练独立的轻量 RGB 卷积网络，输出 `red` / `teal`，低分或边际不足时拒识。缺失颜色标签不被训练成第三个 `unknown` 类；二分类高分也不保证能识别所有分布外输入。原特工分类权重保持不变，颜色与身份分开记录。

公开数据的 `Ally_` / `Enemy_` 原始类别经分来源视觉抽查后映射为青／红弱标签；不是具体组织名称，也不是攻防方的永久定义。当前固定实验按文件来源族留出 `public-v7:KruvsEG`，未知来源仅进入训练；文件族并非已验证的比赛标识，因此结果不能称为独立跨比赛泛化。新增助手颜色标签单列外部弱标签诊断，不参与训练；旧人工身份确认不能自动升级为人工颜色确认。原生及 RGB128 文件/像素哈希和二者单次缩放等价必须全部通过。

```powershell
& $py -m src.vod_enrichment.agent_team_color prepare --bundle $identityManifest --out $colorData
& $py -m src.vod_enrichment.agent_team_color train --manifest "$colorData/manifest.json" --out $colorTrain --epochs 20 --device cuda
& $py -m src.vod_enrichment.agent_team_color evaluate --manifest "$colorData/manifest.json" --checkpoint "$colorTrain/epoch-020.pt" --out $colorEvaluation --device cuda
```

固定最后一轮，不用开发集选轮次或阈值。完整片段配置显式添加 `team_color_checkpoint` 和 `team_color_checkpoint_sha256` 后，`trajectory_compact_video` 将颜色规则替换为模型读取，保留规则输出供比较。仍须经过具名 HUD 提供的颜色到队伍映射，才可绑定到具体选手；换边使用当前映射，缺映射、冲突或拒识不会沿用旧队伍。已有身份、几何、重复 UID 和轨迹冲突保护继续生效。

评估同时报告匹配人工选手参考上的队伍绑定正确率及覆盖率，并最终检查选手 UID 精度与覆盖率。模型颜色输出增多本身不算成功；与同一特工模型加旧颜色规则对照时，要验证原生裁剪和身份概率不变。六回合参考仍是已暴露开发资料，默认部署切换与独立验收另行判断。

## 回合队伍映射与全局头像归属

完整片段配置可显式启用以下两个步骤，保持已有特工／颜色模型、裁剪和识别门槛不变：

```json
{
  "round_team_mapping": {"min_slots": 2},
  "global_association": {
    "time_limit_s": 30,
    "top_k": 1,
    "max_sample_gap_ms": 250,
    "max_gap_ms": 600,
    "max_step_percent": 3
  }
}
```

`round_team_mapping` 按回合、有效视图分段处理已有具名 HUD 证据。红／青两侧都需要至少两个已核验具名槽位；同一有效段内的映射必须一致。满足条件后可向前、向后补齐映射，保留原始 HUD 证据时刻和槽位 ID。反复读取缓存不会变成多次证据，换回合重新初始化；显式冲突隔离整段，切镜／无效注册隔断传播。它不会从特工预测反推队伍，也不会把缺少映射的颜色直接当作组织名称。

`global_association` 把匿名检测轨迹分成短段，依据当前强特工和独立队伍证据限制可分配的选手；遇到互斥身份便拆段。既有 CP-SAT 图统一处理时间连接、同一时刻选手唯一性及共用像素资源。只有连到本轮原始逐帧身份锚点的路径才可传播，且至少需要两个时间分箱、两个不同原生裁剪支持。未连到身份证据的任意求解归属被剔除，传播结果不再充当新锚点。清晰逐帧结果不会因为整段投票冲突而一起丢失。

需要独立 OR-Tools 环境时，在本地配置中添加 `global_association.solver_python` 指向该环境解释器。它通过图 JSON 调用同一源码中的求解器，保存实际后端、可行性／最优性、目标值和界。该路径只关联已有检测坐标，不创建遮挡位置；`max_sample_gap_ms` 是输入采样间隔容限，并不把 5 fps 变为原生帧率。

每个回合输出 `round-team-mapping.json` 和 `global/` 的图、解与报告；原始逐帧绑定、最终绑定和准确 PTS 的诊断输出分别保存。只读页面显示队伍证据时刻。先冻结输出，再对照人工参考，同时报告漏检、错误 UID、正确覆盖率和同帧重复身份。输出数量增加或求解最优不代表识别准确。

原生点追踪桥接仍可单独运行。它先从原始逐帧绑定重建身份锚点，避免被先前短轨迹拒绝结果压掉，再按原始分类／可读性／队伍证据过滤；仍不允许传播身份成为独立锚点。已有重建层的观测、跟踪、插值和仅先验位置需要分别评估，不能把原生帧输出完整度当作位置验收。
