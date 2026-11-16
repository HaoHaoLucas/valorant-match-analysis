# Omen 烟体跟踪与出现时间修复

后续逐施放关联、遮挡恢复和机制估算已实现，当前结果与验收边界见 [VOD_OMEN_INSTANCES.md](VOD_OMEN_INSTANCES.md)。下文保留上一轮修复的历史统计。

2026-10-08，处理版本 `omen-position-discovery-4`。

旧流程把每帧 Hough 圆提案当作烟体是否存在的唯一入口。270-m1 R2 的烟体在原视频 134.284 / 134.484 秒仍可见，但没有 Hough 提案，因而被切断；短片段后来再次出现时，也丢失了从施放标记传来的归属。另一个问题是标记在 128.478 秒结束检测，灰色烟体到 129.079 秒才被提出，超过原有 450 ms 转换阈值。

现在只在当前帧仍有灰色填充、分布圆弧、非底图边缘和头像排除证据时，保留上一帧烟体中心。检测阈值没有放宽；旧位置只是提出检查范围。直播画面失效、时间跳跃、像素证据消失或同位置出现新施放标记时停止连续跟踪。中心没有被平均到不同施放之间。

对标记转烟体的转换，先在 5 Hz 扫描中寻找连续证据，再解码该小段的原生帧。上述 R2 样例中，128.6285 秒仍显示彩色标记，128.645183 秒已显示灰色烟体。这个约 16.7 ms 的窗口是**小地图图标转换**；它没有标定小地图相对世界画面开始遮挡的延迟。行动时间另计对齐误差，当前样例约为 21.371–24.421 秒，不能写成“生效精度 16.7 ms”。

## 数据与使用

接口原有 `smoke_position_candidates` 增加可空的 `appearance`：

```json
{
  "semantics": "minimap_body_appearance_proxy",
  "video_window_ms": {"earliest_ms": 128628.5, "latest_ms": 128645.18333333333},
  "action_window_ms": {"earliest_ms": 21370.85, "latest_ms": 24420.9},
  "evidence": ["边界前与边界后的原生视频帧引用"]
}
```

上面的 evidence 为说明占位；真实结果中保存完整 `asset_id`、`video_ms`、`frame_ms` 和 `crop` 对象。只有看到标记转为烟体才生成此字段。没有边界证据的片段保持左删失，片段最后一帧不作为消散时间；没有新增已确认生效区间。

页面提供出现前后两帧的定位按钮，分开显示原视频时间、行动时间范围和观测片段。点位编辑会立即移除旧出现窗口。被连续像素证据覆盖的旧片段 ID 保留为别名；人工日志仍最后应用，自动结果改变时沿用已有复核冲突机制。

```powershell
py -m src.vod_enrichment.omen_positions --workers 2
py -m src.vod_enrichment.omen_center_evaluate --launch --candidate
py -m src.vod_enrichment.omen_center_report
py -m src.vod_enrichment.omen_provisional_timing
py -m src.vod_enrichment.smoke_tracking_report
```

只处理四张开发地图；272-m1 不运行。缓存与临时图像沿用本机 C 盘配置。烟体内部像素检查改为局部小块，原生解码只用于确实存在标记转换的边界；普通左删失片段不再重复读取视频做无用的起始检查。

## 结果与验证边界

- `exports/vod_enrichment/reports/omen-tracking-fix.json/md`：96 回合修复前后统计、人工日志摘要核对，以及包含坐标、施放候选、视频片段、出现窗口、证据和别名的 `positions` 导出。
- `reports/omen-position-time-candidates.json`：只包含自动层有 Omen 归属依据的烟体记录，附选手、队伍、二维中心与 `effect_start_candidate_window_ms`。无出现证据时开始窗口为 `null`；`effect_end_ms` 保持 `null`，不能将其作为已确认生命周期数据。记录仍可能包含同一颗烟的多个片段。
- `reports/omen-center-launch-candidate.json`：当前算法对既有 20 回合参考的回归结果。旧 `omen-center-launch-regression.json` 和冻结参考不覆盖；重复使用旧参考不能称为新的独立盲测。
- `web/tests/verify_smoke_tracking.py`：真实 API、原视频定位、旧 ID 刷新、1440/390 宽度、明暗主题和点位草稿修改导致时间失效的浏览器检查，不写入正式修正日志。

观测片段数量不是独立烟实例数。灰色烟体还可能来自其他技能；没有归属证据的记录保持未知。当前仍缺全回合穷尽误检/漏检验收，以及世界画面生效、消散和独立时钟精度标定。

本次已完成四图 96 回合。全部观测记录由 1,240 条降到 881 条，有归属的烟体观测由 60 条增至 111 条；Omen 专用导出中 104 条有原帧出现窗口。固定参考的 16 个可判读片段中，中心命中由 14 增至 15，正确归属由 6 增至 9，错误或冲突归属保持 0，其余 7 个归属未知。中心匹配容差为原生小地图 5 像素。

回归时补修了 `merge_markers` 的身份判断：空候选路径不再被视为反对身份的证据；有交集的未定路径与独立颜色标记可以取共同候选；真正不相交的身份仍保留冲突。原有 160 条历史规律时间候选没有退步，现为 163 条；公式参数摘要不变，这些推算仍未标定误差。37 份人工日志摘要保持一致。

96 项相关 Python 测试、51 项前端测试、生产构建及真实 Edge 检查通过。工程检查不作为识别精度验收，明细分别见 `validation/omen-tracking-fix/final-checks.json` 与本机 `qa/omen-fix/browser.json`。
