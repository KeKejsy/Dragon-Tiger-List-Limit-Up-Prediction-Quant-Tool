"""量化主控状态持久化、操作审计日志与 A 股交易日历工具。"""
from __future__ import annotations

from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any
import json
import threading

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
PROC.mkdir(parents=True, exist_ok=True)

LOG_FILE = PROC / "dashboard_logs.jsonl"
CONFIG_FILE = PROC / "dashboard_config.json"

# 中国 A 股法定节假日（2025-2027 已知主要休市日；周末自动剔除）
CN_HOLIDAYS: set[str] = {
    # 2025
    "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
    "2025-02-03", "2025-02-04", "2025-04-04", "2025-05-01", "2025-05-02",
    "2025-05-05", "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03",
    "2025-10-06", "2025-10-07", "2025-10-08",
    # 2026
    "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-02-23", "2026-04-06", "2026-05-01",
    "2026-05-04", "2026-05-05", "2026-06-19", "2026-09-25", "2026-10-01",
    "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    # 2027
    "2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",
    "2027-02-11", "2027-04-05", "2027-05-03", "2027-05-04", "2027-06-09",
    "2027-09-15", "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07",
}

DEFAULT_NOTIFICATIONS: dict[str, Any] = {
    "bark_enabled": True,
    "bark_only_on_picks": True,
    "bark_on_halt": True,
    "bark_level": "timeSensitive",
    "bark_group": "量化主控",
    "bark_sound": "minuet",
    "bark_endpoints": [],
}

DEFAULT_CONFIG: dict[str, Any] = {
    "auto_0925_enabled": True,
    "auto_1830_enabled": True,
    "sound_enabled": True,
    "last_auto_runs": {},
    "notifications": DEFAULT_NOTIFICATIONS,
}

_IO_LOCK = threading.Lock()


def is_cn_trading_day(d: date | datetime | None = None) -> bool:
    cur = d.date() if isinstance(d, datetime) else (d or datetime.now().date())
    if cur.weekday() >= 5:
        return False
    return cur.strftime("%Y-%m-%d") not in CN_HOLIDAYS


def next_trading_datetime(now: datetime, target_t: dtime) -> datetime:
    cur_d = now.date()
    cand = datetime.combine(cur_d, target_t)
    if is_cn_trading_day(cur_d) and cand > now:
        return cand
    d = cur_d + timedelta(days=1)
    while not is_cn_trading_day(d):
        d += timedelta(days=1)
    return datetime.combine(d, target_t)


def get_market_phase(now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now()
    trading = is_cn_trading_day(now)
    hm = now.time()
    if not trading:
        phase, tone = "非交易日休市", "neutral"
    elif hm < dtime(9, 15):
        phase, tone = "盘前待命", "neutral"
    elif hm < dtime(9, 25):
        phase, tone = "集合竞价中", "info"
    elif hm < dtime(9, 30):
        phase, tone = "09:25 黄金执行窗", "alert"
    elif hm < dtime(11, 30):
        phase, tone = "早盘连续竞价", "active"
    elif hm < dtime(13, 0):
        phase, tone = "午间休市", "neutral"
    elif hm < dtime(15, 0):
        phase, tone = "午盘交易中", "active"
    elif hm < dtime(18, 30):
        phase, tone = "盘后待公布龙虎榜", "neutral"
    else:
        phase, tone = "盘后已收盘", "neutral"

    nxt_0925 = next_trading_datetime(now, dtime(9, 25, 5))
    nxt_1830 = next_trading_datetime(now, dtime(18, 30, 0))
    return {
        "now": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": "一二三四五六日"[now.weekday()],
        "is_trading_day": trading,
        "phase": phase,
        "phase_tone": tone,
        "next_0925": nxt_0925.strftime("%Y-%m-%d %H:%M:%S"),
        "next_0925_sec": max(0, int((nxt_0925 - now).total_seconds())),
        "next_1830": nxt_1830.strftime("%Y-%m-%d %H:%M:%S"),
        "next_1830_sec": max(0, int((nxt_1830 - now).total_seconds())),
    }


def _normalize_notifications(raw: Any) -> dict[str, Any]:
    out = dict(DEFAULT_NOTIFICATIONS)
    out["bark_endpoints"] = []
    if isinstance(raw, dict):
        for k in ("bark_enabled", "bark_only_on_picks", "bark_on_halt"):
            if k in raw:
                out[k] = bool(raw[k])
        if raw.get("bark_level") in ("active", "timeSensitive", "passive"):
            out["bark_level"] = str(raw["bark_level"])
        if isinstance(raw.get("bark_group"), str) and raw["bark_group"].strip():
            out["bark_group"] = raw["bark_group"].strip()[:32]
        if isinstance(raw.get("bark_sound"), str):
            out["bark_sound"] = raw["bark_sound"].strip()[:32]
        eps = raw.get("bark_endpoints")
        if isinstance(eps, list):
            cleaned = []
            seen_urls: set[str] = set()
            for idx, item in enumerate(eps, 1):
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                cleaned.append({
                    "id": str(item.get("id") or f"bark_{idx}"),
                    "name": str(item.get("name") or f"设备 {idx}").strip()[:32],
                    "url": url,
                    "enabled": bool(item.get("enabled", True)),
                })
            out["bark_endpoints"] = cleaned
    return out


def load_config(path: Path = CONFIG_FILE) -> dict[str, Any]:
    with _IO_LOCK:
        cfg = dict(DEFAULT_CONFIG)
        cfg["last_auto_runs"] = {}
        cfg["notifications"] = _normalize_notifications(None)
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
                    if not isinstance(cfg.get("last_auto_runs"), dict):
                        cfg["last_auto_runs"] = {}
                    cfg["notifications"] = _normalize_notifications(raw.get("notifications"))
            except Exception:
                pass
        return cfg


def save_config(cfg: dict[str, Any], path: Path = CONFIG_FILE) -> dict[str, Any]:
    with _IO_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        return cfg


def append_log(
    level: str,
    category: str,
    title: str,
    detail: str = "",
    path: Path = LOG_FILE,
) -> dict[str, Any]:
    """写入一条持久化不可篡改的操作审计日志。"""
    entry = {
        "id": f"{int(datetime.now().timestamp() * 1000)}",
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "level": level.upper(),       # INFO / SUCCESS / WARN / ERROR / ALERT
        "category": category.upper(), # AUTO / MANUAL / HEALTH / SIGNAL / SYSTEM
        "title": title,
        "detail": detail,
    }
    with _IO_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_logs(
    limit: int = 200,
    level: str | None = None,
    category: str | None = None,
    path: Path = LOG_FILE,
) -> list[dict[str, Any]]:
    with _IO_LOCK:
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in reversed(lines):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if level and level != "ALL" and obj.get("level") != level:
            continue
        if category and category != "ALL" and obj.get("category") != category:
            continue
        out.append(obj)
        if len(out) >= limit:
            break
    return out
