"""Glacier 量化主控终端 FastAPI 服务（冰川恒静，默有千钧 / REST API + SSE 实时推送 + 精密金融终端托管）。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
import asyncio
import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import numpy as np
import pandas as pd

from src.dashboard.scheduler import QuantScheduler
from src.dashboard.store import (
    append_log,
    get_market_phase,
    load_config,
    read_logs,
    save_config,
)
from src.models.v2_engine import SIGNAL_PATH, run_0925_rescore

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
STATIC_DIR = Path(__file__).resolve().parent / "static"
HIST_V1 = PROC / "forecast_history.parquet"


class EventHub:
    """线程安全的 SSE 事件广播中心（把调度线程消息实时推给所有浏览器客户端）。"""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queues: set[asyncio.Queue] = set()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._queues.discard(q)

    def broadcast(self, event: str, data: dict[str, Any]) -> None:
        if self._loop is None:
            return
        payload = {"event": event, "data": data}
        for q in list(self._queues):
            def _put(queue=q, msg=payload):
                try:
                    queue.put_nowait(msg)
                except asyncio.QueueFull:
                    pass
            try:
                self._loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass


hub = EventHub()
scheduler = QuantScheduler(broadcaster=hub.broadcast)


def _load_v2_signal() -> dict[str, Any]:
    if SIGNAL_PATH.exists():
        try:
            return json.loads(SIGNAL_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return run_0925_rescore(mode="replay", save_signal=True)


def _load_v1_watchlist() -> dict[str, Any]:
    """加载 V1 T+1 涨停概率观察榜（只读参考策略）。"""
    out: dict[str, Any] = {
        "id": "v1_limit_watch",
        "name": "V1 T+1 涨停概率观察榜",
        "role": "只读参考（不下单）",
        "status": "观察参考",
        "data_day": "",
        "pool_mode": "full",
        "extreme": False,
        "metrics": {
            "top1_limit_pct": 59.9,
            "top3_limit_pct": 51.1,
            "top1_5pct": 65.4,
            "auc_limit": 0.7722,
            "pool_base_pct": 16.6,
        },
        "picks": [],
    }
    if not HIST_V1.exists():
        return out
    try:
        h = pd.read_parquet(HIST_V1)
        if h.empty:
            return out
        h["上榜日"] = pd.to_datetime(h["上榜日"])
        last_d = h["上榜日"].max()
        day = h[h["上榜日"] == last_d].sort_values("s_5pct", ascending=False).head(8)
        out["data_day"] = str(last_d.date())
        if "pool_mode" in day.columns:
            out["pool_mode"] = str(day["pool_mode"].iloc[0])
        if "extreme" in day.columns:
            out["extreme"] = bool(int(day["extreme"].iloc[0]) == 1)

        rows = []
        for idx, (_, r) in enumerate(day.iterrows(), 1):
            sealed = int(r.get("p_is_zt", 0) == 1)
            broke = int((not sealed) and (r.get("s_is_zt", 0) == 1))
            tag = "T日封板" if sealed else ("T日炸板" if broke else "T日未封")
            rows.append({
                "rank": idx,
                "code": str(r["代码"]).zfill(6),
                "name": str(r.get("名称", ""))[:8],
                "p_limit_pct": round(float(r.get("p_limit_cal", 0.0)) * 100.0, 1),
                "p_5pct": round(float(r.get("p_5pct_cal", 0.0)) * 100.0, 1),
                "pred_gap_pct": round(float(r.get("pred_gap", 0.0)), 1) if pd.notna(r.get("pred_gap")) else None,
                "t_pct_chg": round(float(r.get("f_pct_chg", 0.0)) * 100.0, 1) if pd.notna(r.get("f_pct_chg")) else None,
                "actual_ret_t1": round(float(r["ret_t1"]), 2) if ("ret_t1" in r and pd.notna(r["ret_t1"])) else None,
                "tag": tag,
            })
        out["picks"] = rows
    except Exception:
        pass
    return out


def build_dashboard_state() -> dict[str, Any]:
    v2 = _load_v2_signal()
    v1 = _load_v1_watchlist()
    cfg = load_config()
    market = get_market_phase(datetime.now())
    logs = read_logs(limit=150)

    v2_card = {
        "id": "v2_auction_dip",
        "name": "V2 09:25 竞价低吸双轨集成",
        "role": "主交易策略（2槽 × 25% 半仓上限）",
        "status": "停用熔断" if not v2["health"]["can_trade"] else ("警戒减半仓" if v2["health"]["level"] == "警戒" else "运行中"),
        "mode": v2["mode"],
        "mode_label": v2["mode_label"],
        "is_live": v2["is_live"],
        "data_day": v2["data_day"],
        "target_day": v2["target_day"],
        "generated_at": v2["generated_at"],
        "model_version": v2["model_version"],
        "model_cutoff": v2["model_cutoff"],
        "tracking": v2.get("tracking", {}),
        "sizing": v2["sizing"],
        "today_expected_ret_pct": v2["today_expected_ret_pct"],
        "n_candidates_scored": v2["n_candidates_scored"],
        "metrics": v2["oos_metrics"],
        "picks": v2["picks"],
        "near_miss": v2["near_miss"],
        "warnings": v2["warnings"],
    }

    return {
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "market": market,
        "health": v2["health"],
        "health_text": v2["health_text"],
        "strategies": [v2_card, v1],
        "scheduler": {
            "auto_0925_enabled": bool(cfg.get("auto_0925_enabled", True)),
            "auto_1830_enabled": bool(cfg.get("auto_1830_enabled", True)),
            "sound_enabled": bool(cfg.get("sound_enabled", True)),
            "last_auto_runs": cfg.get("last_auto_runs", {}),
            "running_job": scheduler.running_job,
        },
        "logs": logs,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    hub.attach_loop(asyncio.get_running_loop())
    scheduler.start()
    yield
    scheduler.stop()


app = FastAPI(
    title="Glacier 量化主控终端",
    description="冰川恒静，默有千钧 — A股主板龙虎榜 09:25 竞价量化主控",
    version="2.0.0",
    lifespan=lifespan,
)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ConfigPatch(BaseModel):
    auto_0925_enabled: bool | None = None
    auto_1830_enabled: bool | None = None
    sound_enabled: bool | None = None


@app.get("/")
async def index():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="前端文件尚未生成")
    return FileResponse(idx, headers={"Cache-Control": "no-cache"})


@app.get("/api/state")
async def api_state():
    return JSONResponse(build_dashboard_state())


@app.get("/api/logs")
async def api_logs(level: str = "ALL", category: str = "ALL", limit: int = 200):
    return JSONResponse({"logs": read_logs(limit=min(limit, 500), level=level, category=category)})


@app.post("/api/scheduler/config")
async def api_update_config(patch: ConfigPatch):
    cfg = load_config()
    changes = []
    if patch.auto_0925_enabled is not None and cfg.get("auto_0925_enabled") != patch.auto_0925_enabled:
        cfg["auto_0925_enabled"] = patch.auto_0925_enabled
        changes.append(f"09:25:05自动选股={'开启' if patch.auto_0925_enabled else '关闭'}")
    if patch.auto_1830_enabled is not None and cfg.get("auto_1830_enabled") != patch.auto_1830_enabled:
        cfg["auto_1830_enabled"] = patch.auto_1830_enabled
        changes.append(f"18:30自动盘后更新={'开启' if patch.auto_1830_enabled else '关闭'}")
    if patch.sound_enabled is not None and cfg.get("sound_enabled") != patch.sound_enabled:
        cfg["sound_enabled"] = patch.sound_enabled
        changes.append(f"推送提示音={'开启' if patch.sound_enabled else '关闭'}")

    save_config(cfg)
    if changes:
        lvl = "WARN" if (patch.auto_0925_enabled is False) else "INFO"
        entry = append_log(lvl, "MANUAL", "更新自动化调度配置", "；".join(changes))
        hub.broadcast("log_entry", entry)
        hub.broadcast("state_update", {"reason": "config_updated"})
    return JSONResponse({"ok": True, "config": cfg})


@app.post("/api/jobs/{job_name}")
async def api_run_job(job_name: str):
    ok, msg = scheduler.trigger_job(job_name, trigger="MANUAL")
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return JSONResponse({"ok": True, "message": msg}, status_code=202)


@app.get("/api/events")
async def api_events(request: Request):
    q = hub.subscribe()

    async def gen():
        try:
            yield f"event: connected\ndata: {json.dumps({'ok': True})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"event: {msg['event']}\ndata: {json.dumps(msg['data'], ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield f"event: heartbeat\ndata: {json.dumps({'ts': datetime.now().strftime('%H:%M:%S')})}\n\n"
        finally:
            hub.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
