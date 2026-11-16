# 公开头像数据集本地训练试验

数据来源：[Minimap_Player_Detection v7](https://universe.roboflow.com/minimapplayerdetection/minimap_player_detection/dataset/7)，作者 Minimapplayerdetection，CC BY 4.0。通过 Roboflow 插件导出 YOLOv8 格式，下载约 116 MB。训练与截图推理全部在本机进行，不上传截图，不调用云端推理或训练。

## 数据与验证边界

- 原导出：3,546 张，54 类；根据 `.rf.` 前文件名识别出 1,211 个原图族。训练图包含翻转、亮度变化等预生成增强，不能将 3,546 当成独立烟或头像实例数。
- 上游划分为 train 3,504 / valid 32 / test 10。格式检查没有无效标签，也没有原图族或文件摘要跨集合；但 `chamb`、`Pearl` 等文件名前缀跨集合，不适合直接声称视频独立验收。
- 本地试验按 `_frame_` 前缀分组：`icebox` 整组作为开发验证、`Pearl` 整组保留测试，其余用于训练；没有可识别前缀的帧合并为一个训练组。验证/测试每个原图族只取一个确定性导出副本，不把三份增强计成三份独立参考。
- 最终试验划分：训练 2,821 张 / 54 类，开发验证 155 张 / 14 类，保留测试 109 张 / 19 类。保留测试不在初次训练和 18 图试跑中使用。
- 文件名前缀不是经过核实的系列赛/视频 ID；不同前缀间的相邻帧泄漏仍未排除。因此这些数据只支持本地预标注模型开发，不能证明 54 类全面达标。
- 公开标注不是本项目人工核验记录；它们独立存放，不绕过已有烟体/时序训练的人工核验门槛。已抽查的标注包含双方头像以及头像重叠画面，也有黑屏负例；未宣称完成逐图人工审核。

数据保存在 `exports/vod_enrichment/yolo/player-icons-public/v7/`：

- `dataset.zip`、`raw/`、`download-receipt.json`：原始数据与来源/摘要；保留上游 README 署名。
- `initial-audit.json`：上游划分、标签数量和分组审计。
- `grouped-pilot/manifest.json`：冻结输入、逐图/逐标签摘要、分组和类分布。
- `training-status.json`、`training.log`：实际进度；不能用启动记录当作训练完成证明。
- 成功后生成 `candidate-model.json`、`runs/*/weights/best.pt`；训练失败则记录错误。
- 成功后自动在已固定的 18 张本地开发截图上推理，生成 `probe/review.html` 和 `probe/predictions.json`。这 18 张没有完整人工真值，预测数量不等于召回率。

## 运行

```powershell
.venv-smoke/Scripts/python -m src.vod_enrichment.player_icon_public_pilot prepare
.venv-smoke/Scripts/python -u -m src.vod_enrichment.player_icon_public_pilot train --epochs 20
.venv-smoke/Scripts/python -m src.vod_enrichment.player_icon_public_pilot predict
```

YOLO11s、640、batch 8（OOM 时 4 / 2）、最多 20 epoch、patience 8、seed 42、AMP 关闭。使用已下载的通用预训练权重初始化，关闭 Mosaic、MixUp、强色相扰动和额外翻转；保留轻微亮度、模糊与 JPEG 扰动。上游已做的翻转仍在源像素中，没有将其冒充未增强原图。

训练依赖使用现有 `.venv-smoke`（Ultralytics 8.3.203、CUDA 可用），额外绘图依赖只装入 `exports/vod_enrichment/yolo/player-icons-public/tools/`，不改 OCR 环境：Supervision 0.26.1、defusedxml 0.7.1、tqdm 4.67.1。

54 类原名保留，包括上游拼写 `Ally_Brimstione`；输出单独规范为 `brimstone`，保留原类别和分数。所有框统一作为未经复核 `player_icon` 候选；`Ally/Enemy` 不直接映射 RIB 的 A/B，选手 ID 留空。模型不会替换烟体检测器，不写回既有人工标签，不将头像队伍自动视为烟雾归属。

下一步是核验本地 18 图的头像漏检、误检、框位置、类别与队伍标签，再决定是否为 716 张时序截图生成初标。新的 54 类头像模型不检测 Omen 飞行亮环，也不能代替烟体时序关联。

## RIB 引导的本地比赛头像核验

入口：`exports/vod_enrichment/yolo/player-icons-rib/review.html`。

2026-10-20 首批复用原生时序 PNG 和已有前后帧视频，共 116 张、29 个回合：
Split `270-m1` 60 张训练，Summit `274-m1` 26 张开发验证，Haven `274-m2` 30 张开发验证。
原计划 120 张；Summit 在有效画面、两秒间隔和去重条件下只够 26 张，不用相邻帧补足配额。
系列赛 270 和 274、两个源视频分别属于训练和验证，不互相混入；继续排除保留回合。
素材来自 Omen 事件附近，有选择偏差，尚未覆盖所有地图、特工和完整比赛场景。

- `selection.json` 冻结图像摘要、源视频/系列赛、回合、裁剪起点、当前时间映射、RIB/配置摘要和权重摘要。输入变化要求新目录，不覆盖原人工记录。
- 绿色框来自本地模型，`conf=.20, iou=.85, agnostic_nms=True`，只压制高度重合的重复框；不是按阵容删除检测框。
- 蓝色十字来自 RIB 的存活状态、附近 600ms 内的位置快照和地图投影，**不是检测标签**。投影从完整视频坐标减去每张 PNG 的原始裁剪起点，不能减去后来修改的标定裁剪起点。
- 24px 内的 RIB 选手列为候选，保留距离和快照时间差；不依赖模型的特工名称或 Ally/Enemy 分配身份。人工点击“确认所选身份”才写入 player_id / agent / A/B；未确认可留空。
- 当前选中回合的对齐记录仍保留 1500ms 误差上限，空间标定也为 candidate。页面明确显示；这些提示尚不能作为精确身份真值，尤其注意快移、重叠、准备阶段和死亡前后。
- 全图人工检查完成、遮挡程度明确之后，才导入正式记录。不确定帧不作为负例；不可见人物不画框。首次生成只有候选，没有可训练标签。
- 标注页面复用烟体核验画布的拖动、补框、数值编辑、撤销、源帧/视频逐帧、浏览器进度和 JSON 备份；旧烟体页面及人工修正不变。

```powershell
# 首次准备；已有相同输入时复用逐帧推理缓存
.venv-smoke/Scripts/python -m src.vod_enrichment.player_icon_rib_review prepare
# 修改页面或导入新复核后重新生成，带入已有人工修正
py -m src.vod_enrichment.player_icon_rib_review pages
# 用户导出的 rib-player-review-*.json
py -m src.vod_enrichment.player_icon_rib_review import "<downloads>\rib-player-review-....json"
# 仅将整图核验通过的记录生成新的单类 player_icon YOLO 快照
py -m src.vod_enrichment.player_icon_rib_review freeze
```

`freeze` 保留身份属性在 manifest 中，检测标签统一为 `player_icon`。未核验候选和不确定帧不会进入快照。
输入变更使用 `--root` 指向新目录；同一包允许较新的纠正，旧时间或跨包冲突拒绝覆盖。历史复核追加保存。
局部完成也可冻结，实际启动训练前还需检查训练/验证均有足够覆盖；本命令不启动训练、不提升生产模型。

### 直接按 RIB 位置画框（当前核验批次）

按用户要求新增 `exports/vod_enrichment/yolo/player-icons-rib/rib-only/review.html`。
保留同一批 116 张源图及冻结的 RIB 投影，完全丢弃 YOLO 框，得到 799 个 RIB 初始框。
默认以投影中心画 22×22 原生像素框，边界裁剪到图内；RIB 不提供头像尺寸，因此尺寸明确记为估计。
每框显示其 RIB 选手/特工提示，人工确认状态仍单独保留。
缺少有效快照时不凭空生成框；同点或重叠选手保留各自的 RIB 框，不做 YOLO/NMS 筛选。
该批次单独保存，旧批次及浏览器修改不覆盖。原时间对齐与空间标定的不确定性仍然保留。

```powershell
# 无模型加载、无推理；复用已冻结的源图和 RIB 位置，生成独立批次
py -m src.vod_enrichment.player_icon_rib_review rib
# 新批次导入/生成页面/冻结时指定其目录
py -m src.vod_enrichment.player_icon_rib_review import "<downloads>\rib-player-review-....json" --root exports/vod_enrichment/yolo/player-icons-rib/rib-only
py -m src.vod_enrichment.player_icon_rib_review pages --root exports/vod_enrichment/yolo/player-icons-rib/rib-only
```
