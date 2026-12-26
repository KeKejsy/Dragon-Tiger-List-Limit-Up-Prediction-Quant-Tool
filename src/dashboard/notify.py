"""Apple Bark 多设备推送引擎（用于 09:25:05 竞价下单建议与四层熔断告警）。

安全设计
    - 所有 Bark URL/Key 仅存放在 gitignored 的 data/processed/dashboard_config.json 中；
    - 对外日志与接口回显均提供 mask_bark_url() 脱敏版本，避免日志导出意外泄露设备 Key。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import urlsplit, urlunsplit
import re
import time

import requests

VALID_LEVELS = {"active", "timeSensitive", "passive"}


def normalize_bark_url(raw_url: str) -> str:
    """校验并规范化 Bark 推送地址（支持官方 api.day.app 与自建 Bark 服务）。"""
    s = (raw_url or "").strip()
    if not s:
        raise ValueError("Bark 地址不能为空")
    if not re.match(r"^https?://", s, flags=re.IGNORECASE):
        raise ValueError("Bark 地址必须以 http:// 或 https:// 开头")
    parsed = urlsplit(s)
    if not parsed.netloc:
        raise ValueError("Bark 地址缺少有效域名")
    path = parsed.path.rstrip("/")
    if not path or path == "/":
        raise ValueError("Bark 地址缺少设备 Key 路径（例如 https://api.day.app/你的Key）")
    return urlunsplit((parsed.scheme.lower(), parsed.netloc, path, parsed.query, ""))


def mask_bark_url(url: str) -> str:
    """将 Bark URL 末尾 Key 段脱敏为前 4 后 4 位，便于安全写入审计日志。"""
    s = (url or "").strip()
    if not s:
        return ""
    try:
        parsed = urlsplit(s)
        segs = [p for p in parsed.path.split("/") if p]
        if not segs:
            return f"{parsed.scheme}://{parsed.netloc}/***"
        key = segs[-1]
        masked_key = f"{key[:4]}...{key[-4:]}" if len(key) > 10 else "***"
        segs[-1] = masked_key
        return f"{parsed.scheme}://{parsed.netloc}/" + "/".join(segs)
    except Exception:
        return "***"


def send_single_bark(
    url: str,
    title: str,
    body: str,
    *,
    group: str = "量化主控",
    level: str = "timeSensitive",
    sound: str = "minuet",
    timeout: float = 8.0,
) -> dict[str, Any]:
    """向单个 Bark 设备端点发送推送（采用官方 POST JSON 协议，避免中文/特殊字符 URL 编码问题）。"""
    norm_url = normalize_bark_url(url)
    payload: dict[str, Any] = {
        "title": title,
        "body": body,
        "group": group or "量化主控",
        "level": level if level in VALID_LEVELS else "timeSensitive",
        "isArchive": "1",
    }
    if sound:
        payload["sound"] = sound

    last_err = ""
    for attempt in range(2):
        try:
            r = requests.post(
                norm_url,
                json=payload,
                headers={"Content-Type": "application/json; charset=utf-8"},
                timeout=timeout,
            )
            # 兼容部分旧版/反向代理 Bark 服务端仅开放 POST /push + device_key 的场景
            if r.status_code == 404:
                parsed = urlsplit(norm_url)
                segs = [p for p in parsed.path.split("/") if p]
                if len(segs) == 1 and segs[0].lower() != "push":
                    push_url = urlunsplit((parsed.scheme, parsed.netloc, "/push", "", ""))
                    push_payload = dict(payload, device_key=segs[0])
                    r = requests.post(
                        push_url,
                        json=push_payload,
                        headers={"Content-Type": "application/json; charset=utf-8"},
                        timeout=timeout,
                    )
            if r.status_code == 200:
                try:
                    js = r.json()
                    if js.get("code", 200) == 200:
                        return {"ok": True, "url_masked": mask_bark_url(norm_url), "message": "发送成功"}
                    last_err = f"Bark 返回异常: {js.get('message') or js}"
                except ValueError:
                    return {"ok": True, "url_masked": mask_bark_url(norm_url), "message": "发送成功"}
            else:
                last_err = f"HTTP {r.status_code}: {r.text[:120]}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        if attempt == 0:
            time.sleep(0.5)

    return {"ok": False, "url_masked": mask_bark_url(norm_url), "message": last_err}


def send_bark_batch(
    endpoints: list[dict[str, Any]],
    title: str,
    body: str,
    *,
    group: str = "量化主控",
    level: str = "timeSensitive",
    sound: str = "minuet",
    timeout: float = 8.0,
) -> dict[str, Any]:
    """并发推送至全部已启用的 Bark 设备端点。"""
    active = [ep for ep in endpoints if ep.get("enabled", True) and str(ep.get("url", "")).strip()]
    if not active:
        return {"ok": False, "sent": 0, "failed": 0, "results": [], "reason": "未配置已启用的 Bark 设备"}

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(6, len(active))) as ex:
        fut_map = {
            ex.submit(
                send_single_bark,
                str(ep["url"]),
                title,
                body,
                group=group,
                level=level,
                sound=sound,
                timeout=timeout,
            ): ep
            for ep in active
        }
        for fut in as_completed(fut_map):
            ep = fut_map[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"ok": False, "url_masked": mask_bark_url(str(ep.get("url", ""))), "message": str(e)}
            res["name"] = str(ep.get("name") or "未命名设备")
            results.append(res)

    sent = sum(1 for r in results if r["ok"])
    failed = len(results) - sent
    return {
        "ok": sent > 0 and failed == 0,
        "partial": sent > 0 and failed > 0,
        "sent": sent,
        "failed": failed,
        "results": results,
    }


def build_signal_bark_message(signal_res: dict[str, Any], notif_cfg: dict[str, Any]) -> tuple[str, str, str] | None:
    """根据 09:25 竞价选股结果与用户通知策略构造 Bark 标题、正文与级别；无需推送时返回 None。"""
    if not notif_cfg.get("bark_enabled", True):
        return None

    health = signal_res.get("health") or {}
    can_trade = bool(health.get("can_trade", True))
    health_lvl = str(health.get("level", "正常"))
    picks = signal_res.get("picks") or []
    target_day = str(signal_res.get("target_day") or "")
    pref_level = str(notif_cfg.get("bark_level", "timeSensitive"))
    if pref_level not in VALID_LEVELS:
        pref_level = "timeSensitive"

    # 1) 四层熔断硬锁（禁买强告警）
    if not can_trade:
        if not notif_cfg.get("bark_on_halt", True):
            return None
        reasons = "；".join(health.get("reasons") or []) or "四层风控触发硬熔断"
        title = "【熔断禁买】09:25 策略已锁定空仓"
        body = f"目标日 {target_day} | 仓位乘数 0.0\n原因：{reasons}\n请勿按策略下单，先回主控复核。"
        return title, body, "timeSensitive"

    # 2) 有可执行下单建议（核心推送场景）
    if picks:
        prefix = "【警戒半仓】" if health_lvl == "警戒" else ""
        title = f"{prefix}09:25 下单建议（命中 {len(picks)} 只）"
        lines = [f"目标日 {target_day} | 请在 09:26-09:29 挂限价单"]
        for p in picks:
            px = f"¥{float(p['limit_buy_price']):.2f}" if p.get("limit_buy_price") is not None else "--"
            gap = f"{float(p['t1_gap_pct']):+.2f}%" if p.get("t1_gap_pct") is not None else "--"
            q180 = f"{float(p['q180_pct']):.1f}%" if p.get("q180_pct") is not None else "--"
            alloc = f"{float(p.get('slot_alloc_pct', 25.0)):.1f}%"
            lines.append(f"#{p.get('rank', '')} {p.get('code', '')} {p.get('name', '')} | 限价 {px} | 仓位 {alloc} | 跳空 {gap} | 分位 {q180}")
        lines.append("严禁拖至 09:35 追买")
        return title, "\n".join(lines), pref_level

    # 3) 今日空仓：默认仅命中推送时不打扰
    if notif_cfg.get("bark_only_on_picks", True):
        return None

    n_cand = signal_res.get("n_candidates_scored", 0)
    title = "09:25 竞价扫描完成（今日空仓）"
    body = f"目标日 {target_day} | 扫描 {n_cand} 只候选，无同时满足分位≥95%且低开≤-2%标的，建议空仓观望。"
    return title, body, "passive"


def notify_signal_via_bark(signal_res: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """按当前配置将 09:25 选股结果推送至所有已启用的 Bark 设备。"""
    notif_cfg = (cfg or {}).get("notifications") or {}
    endpoints = notif_cfg.get("bark_endpoints") or []
    if not notif_cfg.get("bark_enabled", True):
        return {"skipped": True, "reason": "Bark 推送未开启", "sent": 0, "failed": 0, "results": []}
    if not any(ep.get("enabled", True) and str(ep.get("url", "")).strip() for ep in endpoints):
        return {"skipped": True, "reason": "未配置已启用的 Bark 设备", "sent": 0, "failed": 0, "results": []}

    msg = build_signal_bark_message(signal_res, notif_cfg)
    if msg is None:
        return {"skipped": True, "reason": "当日无下单建议（已开启仅命中推送）", "sent": 0, "failed": 0, "results": []}

    title, body, level = msg
    res = send_bark_batch(
        endpoints,
        title,
        body,
        group=str(notif_cfg.get("bark_group", "量化主控")),
        level=level,
        sound=str(notif_cfg.get("bark_sound", "minuet")),
    )
    res["skipped"] = False
    res["title"] = title
    return res
