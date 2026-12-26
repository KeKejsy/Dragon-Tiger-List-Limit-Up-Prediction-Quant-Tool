"""全日闭环交易日定时任务调度器（09:25:05 竞价选股 + 18:30 盘后更新与对账）。

设计要点
    - 独立后台线程每秒检查时钟，严格按中国 A 股交易日触发，且同一天同一任务幂等仅自动执行一次。
    - 全局互斥锁确保同一时刻只运行一个作业，杜绝并发写 parquet 损坏数据。
    - 每个阶段开始、进度、完成、告警、异常均写入持久化审计日志并实时广播 SSE 事件。
"""
from __future__ import annotations

from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any, Callable
import subprocess
import sys
import threading
import time

from src.dashboard.notify import notify_signal_via_bark
from src.dashboard.store import (
    append_log,
    is_cn_trading_day,
    load_config,
    save_config,
)
from src.models.v2_engine import (
    run_0925_rescore,
    train_and_freeze_v2_bundle,
    update_v2_live_tracking,
)

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


class QuantScheduler:
    def __init__(self, broadcaster: Callable[[str, dict[str, Any]], None] | None = None):
        self._broadcaster = broadcaster
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._job_lock = threading.Lock()
        self._running_job: dict[str, Any] | None = None

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self._broadcaster is not None:
            try:
                self._broadcaster(event, data)
            except Exception:
                pass

    def log(self, level: str, category: str, title: str, detail: str = "") -> dict[str, Any]:
        entry = append_log(level, category, title, detail)
        self._emit("log_entry", entry)
        return entry

    @property
    def running_job(self) -> dict[str, Any] | None:
        return dict(self._running_job) if self._running_job else None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="quant-scheduler", daemon=True)
        self._thread.start()
        self.log("INFO", "SYSTEM", "Glacier 自动化调度器已启动", "监控交易日 09:25:05 竞价选股与 18:30:00 盘后更新")

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                now = datetime.now()
                if is_cn_trading_day(now):
                    today_key = now.strftime("%Y-%m-%d")
                    cfg = load_config()
                    last_runs = cfg.get("last_auto_runs", {})
                    hm = now.time()

                    # 09:25:05 ~ 09:27:30 窗口内自动触发一次 09:25 竞价重打分
                    if (cfg.get("auto_0925_enabled", True)
                            and dtime(9, 25, 5) <= hm <= dtime(9, 27, 30)
                            and last_runs.get("0925") != today_key):
                        last_runs["0925"] = today_key
                        cfg["last_auto_runs"] = last_runs
                        save_config(cfg)
                        self.trigger_job("rescore_live", trigger="AUTO")

                    # 18:30:00 ~ 18:35:00 窗口内自动触发一次盘后增量与对账
                    if (cfg.get("auto_1830_enabled", True)
                            and dtime(18, 30, 0) <= hm <= dtime(18, 35, 0)
                            and last_runs.get("1830") != today_key):
                        last_runs["1830"] = today_key
                        cfg["last_auto_runs"] = last_runs
                        save_config(cfg)
                        self.trigger_job("post_close_update", trigger="AUTO")
            except Exception as e:
                self.log("ERROR", "SYSTEM", "调度器循环异常", str(e))
            self._stop_evt.wait(1.0)

    def trigger_job(self, job_name: str, trigger: str = "MANUAL") -> tuple[bool, str]:
        valid = {"rescore_live", "rescore_replay", "post_close_update", "retrain_v2"}
        if job_name not in valid:
            return False, f"未知任务: {job_name}"
        if not self._job_lock.acquire(blocking=False):
            cur = self._running_job["name"] if self._running_job else "unknown"
            return False, f"任务 [{cur}] 正在运行，请等待完成后再触发"

        self._running_job = {
            "name": job_name,
            "trigger": trigger,
            "started_at": datetime.now().strftime("%H:%M:%S"),
            "step": "初始化",
        }
        self._emit("job_status", {"running_job": self.running_job})
        t = threading.Thread(
            target=self._run_worker, args=(job_name, trigger),
            name=f"job-{job_name}", daemon=True,
        )
        t.start()
        return True, f"已启动任务 {job_name}"

    def _run_subprocess(self, label: str, rel_script: str, args: list[str] | None = None,
                        timeout: int = 900) -> None:
        if self._running_job:
            self._running_job["step"] = label
            self._emit("job_status", {"running_job": self.running_job})
        cmd = [PY, str(ROOT / rel_script), *(args or [])]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"{rel_script} 返回码 {proc.returncode}: {err}")

    def _run_worker(self, job_name: str, trigger: str) -> None:
        cat = "AUTO" if trigger == "AUTO" else "MANUAL"
        try:
            if job_name in ("rescore_live", "rescore_replay"):
                mode = "live" if job_name == "rescore_live" else "replay"
                label = "09:25 实时竞价选股" if mode == "live" else "最近交易日策略回放"
                self.log("INFO", cat, f"开始执行：{label}", f"触发方式={trigger}")
                if self._running_job:
                    self._running_job["step"] = f"正在拉取盘口并重打分 ({mode})"
                    self._emit("job_status", {"running_job": self.running_job})
                res = run_0925_rescore(mode=mode, save_signal=True)
                health_lvl = res["health"]["level"]
                n_picks = len(res["picks"])
                names = "、".join(f"{p['code']} {p['name']}({p['t1_gap_pct']:+.2f}%)" for p in res["picks"]) or "空仓观望"

                if health_lvl == "停用":
                    self.log("ALERT", "HEALTH", "四层健康熔断触发：禁止下单",
                             "；".join(res["health"]["reasons"]))
                elif health_lvl == "警戒":
                    self.log("WARN", "HEALTH", "模型进入警戒态：仓位已自动减半至 12.5%",
                             "；".join(res["health"]["reasons"]))

                if res["warnings"]:
                    self.log("WARN", cat, f"{label} 提示异常", "；".join(res["warnings"]))

                self.log(
                    "SUCCESS" if not res["warnings"] else "WARN",
                    "SIGNAL",
                    f"{label}完成：命中 {n_picks} 只（耗时 {res['elapsed_sec']}s）",
                    f"目标日 {res['target_day']} | 状态 {health_lvl} | 标的：{names}",
                )

                # 仅在 09:25 实时盘口模式（含 09:25:05 自动触发与手动实时扫描）发送 Apple Bark 手机通知
                if mode == "live":
                    bark_res = notify_signal_via_bark(res, load_config())
                    if bark_res.get("skipped"):
                        self.log("INFO", "NOTIFY", "Bark 推送已跳过", str(bark_res.get("reason", "")))
                    elif bark_res.get("sent", 0) > 0 and bark_res.get("failed", 0) == 0:
                        devs = "、".join(r["name"] for r in bark_res.get("results", []) if r["ok"])
                        self.log("SUCCESS", "NOTIFY", f"Bark 已推送至 {bark_res['sent']} 台设备",
                                 f"{bark_res.get('title', '')} | 设备：{devs}")
                    else:
                        errs = "；".join(
                            f"{r['name']}({r['url_masked']}): {r['message']}"
                            for r in bark_res.get("results", []) if not r["ok"]
                        )
                        self.log("WARN", "NOTIFY",
                                 f"Bark 推送部分/全部失败（成功 {bark_res.get('sent', 0)} / 失败 {bark_res.get('failed', 0)}）",
                                 errs)

                self._emit("signal_alert", {
                    "mode": mode,
                    "n_picks": n_picks,
                    "health_level": health_lvl,
                    "picks": res["picks"],
                    "generated_at": res["generated_at"],
                })

            elif job_name == "post_close_update":
                self.log("INFO", cat, "开始执行：18:30 盘后全链路增量更新与对账", f"触发方式={trigger}")
                steps = [
                    ("1/10 增量拉取龙虎榜/日线/分钟线", "scripts/21_update_latest.py", []),
                    ("2/10 增量拉取龙虎榜席位明细", "scripts/01b_fetch_lhb_seats.py", ["--incremental"]),
                    ("3/10 重建龙虎榜基础特征", "scripts/03_build_features.py", []),
                    ("4/10 更新 24 维席位衰减特征", "scripts/03b_build_seat_features.py", []),
                    ("5/10 更新 5m 微观与 20 维情绪趋势", "scripts/10b_build_intraday_and_regime.py", []),
                    ("6/10 更新 15 维板块共振与竞价表", "scripts/10c_build_sector_features.py", []),
                    ("7/10 重建训练数据集与待预测池", "scripts/05_build_dataset.py", []),
                    ("8/10 V1 每日预测与缺口补跑", "scripts/16_daily_forecast.py", ["--backfill"]),
                    ("9/10 V1 实盘对账与报告刷新", "scripts/23_track_live.py", []),
                ]
                for step_lbl, script_rel, s_args in steps:
                    self._run_subprocess(step_lbl, script_rel, s_args)
                    self.log("INFO", cat, f"盘后阶段完成：{step_lbl}")

                if self._running_job:
                    self._running_job["step"] = "10/10 V2 增量滚动打分与因果结算"
                    self._emit("job_status", {"running_job": self.running_job})
                trk = update_v2_live_tracking()
                self.log(
                    "INFO",
                    cat,
                    "盘后阶段完成：10/10 V2 增量滚动打分与因果结算",
                    f"新增打分 {trk.get('n_new_days', 0)} 日({trk.get('n_new_rows', 0)} 条) | "
                    f"新结算 {trk.get('n_newly_settled', 0)} 条 | 最新打分日 {trk.get('max_scored_date') or '--'}",
                )
                run_0925_rescore(mode="replay", save_signal=True, auto_update_tracking=False)
                self.log("SUCCESS", cat, "盘后全链路更新与对账完成", "席位明细、V1 观察榜、V2 增量追踪与健康看板已全部刷新")

            elif job_name == "retrain_v2":
                self.log("INFO", cat, "开始执行：V2 季度冻结模型重训", "使用最新纯净主板池重训双轨异质集成模型")
                if self._running_job:
                    self._running_job["step"] = "训练双轨异质集成模型中..."
                    self._emit("job_status", {"running_job": self.running_job})
                bundle = train_and_freeze_v2_bundle()
                run_0925_rescore(mode="replay", save_signal=True)
                self.log("SUCCESS", cat, "V2 冻结模型重训完成",
                         f"训练截止 {bundle['cutoff_date']} | 样本 {bundle['n_train']:,} | 耗时 {bundle['elapsed_sec']}s")

        except Exception as e:
            self.log("ERROR", cat, f"任务 [{job_name}] 执行失败", str(e))
        finally:
            self._running_job = None
            self._job_lock.release()
            self._emit("state_update", {"reason": f"job_finished:{job_name}"})
