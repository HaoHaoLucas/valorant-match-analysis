# `match_details.json` 字段字典（前端友好 / 中文注释）

> 数据源结构：顶层包含 `id`, `events`, `locations`, `economies`, `playerStats`。  
> 时间单位默认是毫秒（`roundTimeMillis` / `playtimeMillis`）。

## 1) 顶层字段

| 字段 | 类型 | 说明 | 典型值 |
|---|---|---|---|
| `id` | `number` | 当前 map 对应的 `matchId` | `100315` |
| `events` | `array<object>` | 回合事件时间线（击杀、下包、拆包等） | `[...]` |
| `locations` | `array<object>` | 选手轨迹采样点（位置+朝向） | `[...]` |
| `economies` | `array<object>` | 每回合每位选手经济/装备信息 | `[...]` |
| `playerStats` | `array<object>` | 整张图（match/map）级选手统计 | `[...]` |

---

## 2) `events[*]` 事件字段

| 字段 | 类型 | 说明 | 常见值/备注 |
|---|---|---|---|
| `roundId` | `number` | 回合唯一 ID | `1603852...` |
| `roundNumber` | `number` | 回合序号（1 开始） | `1~24` |
| `roundTimeMillis` | `number` | 回合内发生时间（毫秒） | `0, 10419, ...` |
| `eventType` | `string` | 事件类型 | `start`, `kill`, `plant`, `defuse`, `revival` |
| `playerId` | `number/null` | 主体选手 ID（如击杀者/施法者） | 可能为 `null` |
| `referencePlayerId` | `number/null` | 关联选手 ID（如被击杀者） | 可能为 `null` |
| `killId` | `number/null` | 击杀事件 ID | 仅 `kill` 相关 |
| `tradedByKillId` | `number/null` | 此击杀被谁反补（反补击杀ID） | 可空 |
| `tradedForKillId` | `number/null` | 当前击杀是否为反补某击杀 | 可空 |
| `bombId` | `number/null` | 下包/拆包相关事件 ID | `plant/defuse` 常见 |
| `resId` | `number/null` | 复活等资源事件 ID | `revival` 相关 |
| `damageType` | `string/null` | 伤害来源类型 | `weapon`, `ability`, `bomb`, `null` |
| `weaponId` | `number/null` | 武器 ID | `10,11,12...` |
| `ability` | `string/null` | 技能名 | `Aftershock`, `Mosh Pit`, `Showstopper` |
| `assists` | `array<object>` | 助攻数组 | 可能为空 |
| `assists[*].assistId` | `number` | 助攻记录 ID |  |
| `assists[*].assistantId` | `number` | 助攻选手 ID |  |
| `assists[*].damage` | `number` | 助攻伤害值 |  |
| `attackingTeamNumber` | `number` | 进攻方队伍编号 | `1/2` |
| `attackingWinProbabilityBefore` | `string/null` | 进攻方胜率（事件前） | 当前数据多为 `0/null` |
| `attackingWinProbabilityAfter` | `string/null` | 进攻方胜率（事件后） | 当前数据多为 `0/null` |
| `impact` | `string/null` | 事件影响分（提供方字段） | 当前数据多为 `0/null` |

---

## 3) `locations[*]` 位置轨迹字段

| 字段 | 类型 | 说明 | 备注 |
|---|---|---|---|
| `roundNumber` | `number` | 回合序号 | `1~24` |
| `playerId` | `number` | 选手 ID | 10 名选手 |
| `roundTimeMillis` | `number` | 回合内时间（毫秒） | 可用于回放/插值 |
| `locationX` | `number` | 地图原始 X 坐标 | 尚未做地图像素投影 |
| `locationY` | `number` | 地图原始 Y 坐标 | 尚未做地图像素投影 |
| `viewRadians` | `number/null` | 朝向弧度 | 可空 |

---

## 4) `economies[*]` 经济与装备字段

| 字段 | 类型 | 说明 | 备注 |
|---|---|---|---|
| `roundId` | `number` | 回合 ID | 与 `events.roundId` 对齐 |
| `roundNumber` | `number` | 回合序号 | `1~24` |
| `playerId` | `number` | 选手 ID |  |
| `agentId` | `number` | 英雄 ID |  |
| `weaponId` | `number` | 本回合武器 ID | 常用于“起枪”分析 |
| `armorId` | `number/null` | 护甲类型 ID | 可空 |
| `spentCreds` | `number` | 本回合花费经济 |  |
| `remainingCreds` | `number` | 本回合剩余经济 |  |
| `loadoutValue` | `number` | 当前装备总价值 |  |
| `score` | `number` | 统计分（提供方字段） | 非比分 |
| `survived` | `null` | 存活标记 | 当前样本全为 `null` |
| `kast` | `boolean/null` | KAST 标记 | 当前多为 `null` |

---

## 5) `playerStats[*]` 整图选手统计字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `matchId` | `number` | match/map ID |
| `playerId` | `number` | 选手 ID |
| `score` | `number` | 总分 |
| `roundsPlayed` | `number` | 回合数 |
| `kills` | `number` | 击杀 |
| `deaths` | `number` | 死亡 |
| `assists` | `number` | 助攻 |
| `playtimeMillis` | `number` | 游戏时长（毫秒） |
| `impact` | `string` | 影响值（提供方字段） |
| `rating` | `string` | 综合评分 |
| `attackingRating` | `string` | 进攻评分 |
| `defendingRating` | `string` | 防守评分 |

---

## 6) 前端使用建议（实战）

- 时间轴主键建议：`roundNumber + roundTimeMillis`
- 击杀面板：优先用 `events` 里 `eventType='kill'`，并关联 `playerId/referencePlayerId`
- 下包/拆包提示：用 `eventType in ('plant','defuse')`
- 小地图回放：用 `locations`，按 `roundTimeMillis` 分帧
- 经济面板：用 `economies` 的 `weaponId/armorId/loadoutValue/spentCreds/remainingCreds`
- 字段容错：大量字段可能为 `null`，前端需做兜底展示（`--`）
