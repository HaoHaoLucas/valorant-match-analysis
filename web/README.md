# 胜率浏览

前后端分离。前端不依赖 LightGBM；曲线接口只返回 `p_atk` 时间序列。换深度学习模型时在 `src/api/models/` 注册新 adapter，前端 `GET /api/models` 会自动出现。

## 启动

仓库根目录，当前 Windows 机器复用已有 Miniconda 环境（已安装 LightGBM）：

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

其他机器先在项目 Python 环境中执行 `python -m pip install -r requirements.txt`，再使用同一解释器运行 `python -m uvicorn`。完整服务保留默认 lifespan 加载模型。

另开终端：

```
cd web
npm install
npm run dev
```

浏览器打开 Vite 提示的地址（默认 http://127.0.0.1:5173）。`/api` 由 Vite 代理到 8001，与 `vite.config.ts` 一致。

赛事按 [VLR.gg 级别](https://www.vlr.gg/events) 筛选：VCT、VCL、T3、Game Changers、Collegiate、Offseason。顶部级别按钮会按当前数据出现；`catalog.jsonl` 更新后 `/api/events` 会自动刷新。

重训写出新的 `models/*.pkl` / `metrics.json` / `snapshots.parquet` 后，API 约 3 秒内会自动重新加载并切到 `accepted_model`。前端每 5 秒问一次 `/api/models`，曲线会跟着刷新。若在下拉里手动选过模型，不会被默认模型抢走。
