# Omen 落定中心与归属

2026-10-08 已增加逐帧像素支持的连续跟踪及小地图出现边界，见 [跟踪修复说明](VOD_OMEN_TRACKING_FIX.md)。本页 2026-10-07 的数量与冻结评估保留为历史基线；当前结果见 `reports/omen-tracking-fix.json/md`。

此阶段只交付中心、身份和证据。完整飞行路径、实测圆周、完整生命周期不是前提。旧标记点不会自动变成烟体中心；经验时间参数不在本阶段调整。

## 处理顺序

1. `omen_positions` 合并施放检索窗口，并扫描已标定的全部直播段。没有 Omen 的地图登记空结果，不进行其他特工的扩展处理。
2. `smoke_centers.detect` 在原生小地图直接提出灰色烟体圆弧中心，不接收路径、旧烟圆或施放位置。局部灰色填充、不同方向的圆弧、头像颜色/亮度排除及底图边缘共同约束；连续帧稳定后保存点。内部搜索半径不发布为实测轮廓。
3. 彩色 Omen 环形标记保持独立入口。当回合 HUD/小地图队伍颜色交叉标定通过时，外观、颜色、时间兼容集合可以确定选手；多个同一选手的施放仍全部保留。颜色未标定时不采用队伍推断。
4. 烟体归属可以使用当前有效的短段动画证据，或唯一、连续的标记到烟体转换。没有身份依据的灰色烟体保留其他烟技能作为候选，不按最近时间选择 Omen。
5. 只有一对一、近邻时间且中心兼容的标记/烟体转换创建别名。其他观测碎片仍保留，不凭位置相近强行合并，不用记录数量冒充烟实例数。
6. 结果先合成自动位置层，最后应用人工日志。中心上游变化保留人工结果并产生复核冲突；修正版本变化使旧时间预测失效。

`landing_status` 区分 `body_supported`、`marker_inferred`、`needs_review`。它不代表研究确认；`quality.status`、身份状态、几何依据仍分别保留。身份由同一候选集合的选手和技能派生，多个 `cast_id` 不阻止显示选手。

## 产物与复现

生成数据留在 `exports/vod_enrichment`，帧数值缓存留在本机 C 盘，不加入 Git。没有持久化全场逐帧图片。

```powershell
.venv-vod/Scripts/python -m src.vod_enrichment.omen_positions
# 单回合重跑/恢复
.venv-vod/Scripts/python -m src.vod_enrichment.omen_positions --maps 270-m1 --rounds 2
.venv-vod/Scripts/python -m src.vod_enrichment.omen_center_report
.venv-vod/Scripts/python -m src.vod_enrichment.omen_center_evaluate
.venv-vod/Scripts/python -m src.vod_enrichment.omen_center_evaluate --launch
.venv-vod/Scripts/python -m src.vod_enrichment.omen_position_audit
.venv-vod/Scripts/python -m src.vod_enrichment.omen_provisional_timing
```

- `reports/omen-centers.json/md`：四图逐回合版本、全部 298 条线索、自动/含人工修正的中心和归属状态。
- `reports/omen-center-frame-regression.json`：冻结检测器的第二场原帧抽样诊断。
- `reports/omen-center-launch-regression.json`：固定 20 回合释放片段的中心和选手归属核对，只评价自动层。
- `validation/omen-centers/frozen-algorithm.json`：冻结代码摘要与样本用途。
- `validation/omen-centers/prior-timing-baseline.json`：此前 57 条时间候选的 ID 和参数摘要，供回归核对。
- `maps/{map_id}/rNNN/smoke-positions.json`：独立位置结果层；每条含源 PTS、证据、中心、候选施放及归属理由。

2026-10-07 已完成四图 96 回合当前版本处理和 298 条线索登记。自动层得到 60 条烟体中心与选手归属均有支持的观测、1,038 条归属未定的烟体观测及 142 条标记/待核验观测。**这些记录含重复观测碎片和其他特工的烟，不是去重后的 Omen 烟数量。** 新灰色烟体入口不要求飞行轨迹；灰色形状本身仍不能识别特工。

第二场固定 20 回合，先隐藏检测输出查看原视频。在施放后 3/5/7 秒的单帧诊断中，17 个灰色中心参考命中 12 个。随后检查这 20 回合的释放片段，并利用原始 HUD 核对特工、选手与换边颜色，固定 16 个可辨认的中心和选手参考，另 4 个保留无法判断。冻结后的自动流程在 16 个可读片段中找到 14 个中心；选手归属 6 个正确、0 个错误或冲突、10 个未知。没有用人工修正后的结果提高此统计。

**每回合仅选择一个释放片段，这不是全回合 Omen 实例检出率或整体归属准确率。** 匹配容差为原生小地图 5 像素，参考自身约有 3–4 像素不确定性；0.5% 空间精度仍未验收。`launch-reference.json` 保存逐项 PTS、中心、选手与无法判断原因。第一条 RIB 施放只用于检索，参考没有强行确定具体 `cast_id`。

经验时间计算优先采用人工位置，其次采用具体施放唯一的烟体中心，再回退到旧标记依据；多个中心仍停止该条计算。此次只改变位置输入优先级，不改变公式参数，也不把推算写入已确认区间。

## 已知缺口

头像短暂遮挡仍会打断烟体观测；无连续证据的碎片没有全部合并。灰色烟体类型不能只靠形状确认，标记转换不可见且路径不可靠时身份仍未知。完整的隐藏预测实例参考、误检/漏检分母和选手准确率仍需补齐，不能用人工修正后一致替代自动验收。

原视频生效片段、原始 RIB 时间、人工修正历史及 272-m1 留出图不由此阶段改写。

## 本轮工程核对

`validation/omen-centers/final-checks.json` 记录 96 回合缓存续跑、298 个唯一线索 ID、原有 57 条候选无状态退步、37 份人工日志摘要不变及经验参数摘要不变。Python 81 项、前端 51 项测试和生产构建通过。实际浏览器检查覆盖深链接刷新、原生视频证据、选手选择、1440/390 宽度及明暗主题；保存与撤销在独立临时数据副本上验证，未写入正式修正历史。
