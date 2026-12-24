"""新版策略四层模型失效检测与实盘硬熔断引擎（health.py）。

为什么旧版 23_track_live.py 的退出规则不能直接沿用
    1. 旧版阈值（滚动 20 笔胜率 <55% 或均值 <+1.5% 即停用）是按早年带未来泄漏的
       「90% 胜率 / +9.5% 均收益」标定的，套在真实无泄漏策略（正常胜率 ~54.6%、均收益 ~+1.55%）
       上会超过 60% 的时间都在误报停用。
    2. 旧版只看 20 笔实盘盈亏，统计检出太慢，且缺少模型排序力（AUC/IC）、模型季度过期锁、
       组合回撤底线以及特征漂移/数据断流拦截。

四道防线（全部基于 2023–2026 四年健康 OOS 实测分布标定，任一防线触发「停用」即硬锁 can_trade=False）
    Layer 1 模型排序力衰减（近 60 交易日全候选池 ~1,500 样本，最早预警，健康期误报率 1.0%）
        - 警戒（减半仓）：60日 AUC < 0.520 或 日内选股 RankIC < +0.020
        - 停用（空仓熔断）：60日 AUC < 0.500（退化至随机以下）或 (AUC < 0.515 且 日内 RankIC <= 0)
    Layer 2 策略实盘盈亏与连亏（滚动 30 笔已结算成交，min_n=20，健康期误报率 3.5%）
        - 警戒（减半仓）：连亏 >= 6 笔，或 30 笔胜率 < 43%，或 30 笔均收益 < 0.0%
        - 停用（空仓熔断）：连亏 >= 8 笔，或 30 笔胜率 < 37%，或 30 笔均收益 < -1.2%
    Layer 3 账户组合净值回撤硬底线（基于 4槽×25% 历史最大回撤 -19.9% 标定）
        - 警戒（减半仓）：当前较历史最高净值回撤 <= -15.0%
        - 停用（空仓熔断）：当前较历史最高净值回撤 <= -22.0%
    Layer 4 模型季度过期锁 & 特征漂移 / 数据断流拦截
        - 警戒：模型距训练截止超过 95 自然日，或近 20 日 q95 触发率 > 40%
        - 停用：模型距训练截止超过 125 自然日（强制重训前禁跑），或近 20 日触发率 > 65%，
                或当日核心特征缺失率 > 30%（数据更新异常）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LEVEL_OK = "正常"
LEVEL_WARN = "警戒"
LEVEL_HALT = "停用"
_ORDER = {LEVEL_OK: 0, LEVEL_WARN: 1, LEVEL_HALT: 2}
_SIZE_MULT = {LEVEL_OK: 1.0, LEVEL_WARN: 0.5, LEVEL_HALT: 0.0}


@dataclass(frozen=True)
class HealthConfig:
    # Layer 1: 模型全池 60 交易日排序力
    model_window_days: int = 60
    model_min_days: int = 30
    model_min_rows: int = 400
    auc_warn: float = 0.520
    auc_halt: float = 0.500
    auc_combo_halt: float = 0.515
    stock_ic_warn: float = 0.020
    stock_ic_halt: float = 0.000

    # Layer 2: 实盘成交滚动 30 笔盈亏与连亏
    trade_window: int = 30
    trade_min_n: int = 20
    streak_warn: int = 6
    streak_halt: int = 8
    win_warn: float = 0.43
    win_halt: float = 0.37
    mean_warn: float = 0.0
    mean_halt: float = -1.2

    # Layer 3: 组合净值回撤（%）
    dd_warn: float = -15.0
    dd_halt: float = -22.0

    # Layer 4: 季度过期锁（自然日）与分布漂移 / 数据断流
    model_age_warn_days: int = 95
    model_age_halt_days: int = 125
    trigger_rate_warn: float = 0.40
    trigger_rate_halt: float = 0.65
    missing_feat_halt: float = 0.30


DEFAULT_CONFIG = HealthConfig()


def _max_level(levels: list[str]) -> str:
    return max(levels, key=lambda x: _ORDER.get(x, 0)) if levels else LEVEL_OK


def check_model_quality(
    recent_candidates: pd.DataFrame | None,
    score_col: str = "s_master",
    rank_col: str = "rank_score",
    ret_col: str = "net_p30_trail",
    date_col: str = "上榜日",
    cfg: HealthConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Layer 1：检验最近 60 个交易日全候选池上的模型排序力（AUC 与日内选股 RankIC）。"""
    out: dict[str, Any] = {
        "level": LEVEL_OK, "reasons": [], "n_days": 0, "n_rows": 0,
        "auc": np.nan, "stock_ic": np.nan, "timing_ic": np.nan,
    }
    if recent_candidates is None or recent_candidates.empty:
        return out
    need = {date_col, score_col, ret_col}
    if not need.issubset(recent_candidates.columns):
        return out

    d = recent_candidates.dropna(subset=[score_col, ret_col]).copy()
    if d.empty:
        return out
    d[date_col] = pd.to_datetime(d[date_col])
    days = np.sort(d[date_col].unique())[-cfg.model_window_days:]
    d = d[d[date_col].isin(days)]
    out["n_days"] = int(len(days))
    out["n_rows"] = int(len(d))
    if out["n_days"] < cfg.model_min_days or out["n_rows"] < cfg.model_min_rows:
        return out

    y1 = (d[ret_col].to_numpy(float) > 1.0).astype(int)
    if len(np.unique(y1)) == 2:
        out["auc"] = float(roc_auc_score(y1, d[score_col].to_numpy(float)))

    rcol = rank_col if rank_col in d.columns else score_col
    wics = [
        g[rcol].corr(g[ret_col], method="spearman")
        for _, g in d.groupby(date_col)
        if len(g) >= 5 and g[rcol].nunique() > 1 and g[ret_col].nunique() > 1
    ]
    if wics:
        out["stock_ic"] = float(np.nanmean(wics))

    da = d.groupby(date_col).agg(sm=(score_col, "mean"), rm=(ret_col, "mean"))
    if len(da) >= 10 and da["sm"].nunique() > 1 and da["rm"].nunique() > 1:
        out["timing_ic"] = float(da["sm"].corr(da["rm"], method="spearman"))

    halt, warn = [], []
    auc_v, ic_v = out["auc"], out["stock_ic"]
    if np.isfinite(auc_v):
        if auc_v < cfg.auc_halt:
            halt.append(f"近 {out['n_days']} 日全池 AUC={auc_v:.4f} (<{cfg.auc_halt:.3f}，已退化至随机以下)")
        elif np.isfinite(ic_v) and auc_v < cfg.auc_combo_halt and ic_v <= cfg.stock_ic_halt:
            halt.append(f"近 {out['n_days']} 日全池 AUC={auc_v:.4f} 且日内选股 RankIC={ic_v:+.4f}<=0（双重失效）")
        elif auc_v < cfg.auc_warn:
            warn.append(f"近 {out['n_days']} 日全池 AUC={auc_v:.4f} (<{cfg.auc_warn:.3f} 警戒线)")

    if np.isfinite(ic_v) and not halt and ic_v < cfg.stock_ic_warn:
        warn.append(f"近 {out['n_days']} 日日内选股 RankIC={ic_v:+.4f} (<{cfg.stock_ic_warn:+.3f} 警戒线)")

    out["level"] = LEVEL_HALT if halt else (LEVEL_WARN if warn else LEVEL_OK)
    out["reasons"] = halt or warn
    return out


def check_trade_pnl(
    settled_returns_pct: pd.Series | np.ndarray | list[float] | None,
    cfg: HealthConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Layer 2：检验按时间排序的已结算实盘净收益序列（单位：%）。"""
    out: dict[str, Any] = {
        "level": LEVEL_OK, "reasons": [], "n_all": 0, "n_win": 0,
        "streak": 0, "win_rate": np.nan, "mean_ret": np.nan,
    }
    if settled_returns_pct is None:
        return out
    arr = np.asarray(settled_returns_pct, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return out

    out["n_all"] = int(len(arr))
    streak = 0
    for v in arr[::-1]:
        if v <= 0.0:
            streak += 1
        else:
            break
    out["streak"] = streak

    win = arr[-cfg.trade_window:]
    out["n_win"] = int(len(win))
    if len(win) >= cfg.trade_min_n:
        out["win_rate"] = float((win > 0.0).mean())
        out["mean_ret"] = float(win.mean())

    halt, warn = [], []
    if streak >= cfg.streak_halt:
        halt.append(f"连续亏损 {streak} 笔（熔断线 {cfg.streak_halt} 笔）")
    elif streak >= cfg.streak_warn:
        warn.append(f"连续亏损 {streak} 笔（警戒线 {cfg.streak_warn} 笔）")

    if np.isfinite(out["win_rate"]):
        wr, mr = out["win_rate"], out["mean_ret"]
        if wr < cfg.win_halt:
            halt.append(f"滚动 {out['n_win']} 笔胜率 {wr*100:.1f}%（<{cfg.win_halt*100:.0f}% 熔断线）")
        elif wr < cfg.win_warn:
            warn.append(f"滚动 {out['n_win']} 笔胜率 {wr*100:.1f}%（<{cfg.win_warn*100:.0f}% 警戒线）")
        if mr < cfg.mean_halt:
            halt.append(f"滚动 {out['n_win']} 笔均值 {mr:+.2f}%（<{cfg.mean_halt:+.1f}% 熔断线）")
        elif mr < cfg.mean_warn:
            warn.append(f"滚动 {out['n_win']} 笔均值 {mr:+.2f}%（<{cfg.mean_warn:+.1f}% 警戒线）")

    out["level"] = LEVEL_HALT if halt else (LEVEL_WARN if warn else LEVEL_OK)
    out["reasons"] = halt or warn
    return out


def check_drawdown(
    equity_curve: pd.Series | np.ndarray | list[float] | None,
    cfg: HealthConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Layer 3：组合净值当前回撤监控（相对历史最高净值）。"""
    out: dict[str, Any] = {"level": LEVEL_OK, "reasons": [], "current_dd_pct": 0.0, "max_dd_pct": 0.0}
    if equity_curve is None:
        return out
    eq = np.asarray(equity_curve, dtype=float)
    eq = eq[np.isfinite(eq) & (eq > 0)]
    if len(eq) < 2:
        return out
    peaks = np.maximum.accumulate(eq)
    dds = (eq / peaks - 1.0) * 100.0
    cur_dd = float(dds[-1])
    max_dd = float(dds.min())
    out["current_dd_pct"] = round(cur_dd, 2)
    out["max_dd_pct"] = round(max_dd, 2)

    halt, warn = [], []
    if cur_dd <= cfg.dd_halt:
        halt.append(f"组合当前回撤 {cur_dd:.1f}%（触及 {cfg.dd_halt:.0f}% 硬熔断底线）")
    elif cur_dd <= cfg.dd_warn:
        warn.append(f"组合当前回撤 {cur_dd:.1f}%（触及 {cfg.dd_warn:.0f}% 减仓警戒线）")

    out["level"] = LEVEL_HALT if halt else (LEVEL_WARN if warn else LEVEL_OK)
    out["reasons"] = halt or warn
    return out


def check_freshness_and_drift(
    as_of_date: str | pd.Timestamp | None = None,
    model_cutoff_date: str | pd.Timestamp | None = None,
    recent_trigger_rate: float | None = None,
    missing_feat_rate: float | None = None,
    cfg: HealthConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Layer 4：季度重训过期锁、信号触发频率漂移与当日数据完整性拦截。"""
    out: dict[str, Any] = {
        "level": LEVEL_OK, "reasons": [], "model_age_days": None,
        "recent_trigger_rate": recent_trigger_rate, "missing_feat_rate": missing_feat_rate,
    }
    halt, warn = [], []

    if as_of_date is not None and model_cutoff_date is not None:
        age = int((pd.Timestamp(as_of_date).normalize() - pd.Timestamp(model_cutoff_date).normalize()).days)
        out["model_age_days"] = age
        if age > cfg.model_age_halt_days:
            halt.append(f"冻结模型已超期 {age} 天（>{cfg.model_age_halt_days} 天熔断线，必须完成季度重训）")
        elif age > cfg.model_age_warn_days:
            warn.append(f"冻结模型距训练截止已 {age} 天（>{cfg.model_age_warn_days} 天，请安排季度重训）")

    if recent_trigger_rate is not None and np.isfinite(recent_trigger_rate):
        if recent_trigger_rate > cfg.trigger_rate_halt:
            halt.append(f"近 20 日高分触发占比 {recent_trigger_rate*100:.1f}%（>{cfg.trigger_rate_halt*100:.0f}% 分布严重漂移）")
        elif recent_trigger_rate > cfg.trigger_rate_warn:
            warn.append(f"近 20 日高分触发占比 {recent_trigger_rate*100:.1f}%（>{cfg.trigger_rate_warn*100:.0f}% 偏高，核查特征尺度）")

    if missing_feat_rate is not None and np.isfinite(missing_feat_rate):
        if missing_feat_rate > cfg.missing_feat_halt:
            halt.append(f"当日关键特征缺失率 {missing_feat_rate*100:.1f}%（>{cfg.missing_feat_halt*100:.0f}% 数据更新异常，禁止下单）")

    out["level"] = LEVEL_HALT if halt else (LEVEL_WARN if warn else LEVEL_OK)
    out["reasons"] = halt or warn
    return out


def evaluate_model_health(
    recent_candidates: pd.DataFrame | None = None,
    settled_returns_pct: pd.Series | np.ndarray | list[float] | None = None,
    equity_curve: pd.Series | np.ndarray | list[float] | None = None,
    as_of_date: str | pd.Timestamp | None = None,
    model_cutoff_date: str | pd.Timestamp | None = None,
    recent_trigger_rate: float | None = None,
    missing_feat_rate: float | None = None,
    cfg: HealthConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """汇总四层风控，按最严原则输出最终实盘准入状态与仓位乘数。"""
    layers = {
        "model_quality": check_model_quality(recent_candidates, cfg=cfg),
        "trade_pnl": check_trade_pnl(settled_returns_pct, cfg=cfg),
        "drawdown": check_drawdown(equity_curve, cfg=cfg),
        "freshness_drift": check_freshness_and_drift(
            as_of_date=as_of_date,
            model_cutoff_date=model_cutoff_date,
            recent_trigger_rate=recent_trigger_rate,
            missing_feat_rate=missing_feat_rate,
            cfg=cfg,
        ),
    }
    level = _max_level([v["level"] for v in layers.values()])
    reasons: list[str] = []
    for k, v in layers.items():
        if v["level"] == LEVEL_HALT:
            reasons.extend(f"[{k}/停用] {r}" for r in v["reasons"])
    for k, v in layers.items():
        if v["level"] == LEVEL_WARN:
            reasons.extend(f"[{k}/警戒] {r}" for r in v["reasons"])

    return {
        "level": level,
        "can_trade": level != LEVEL_HALT,
        "size_mult": _SIZE_MULT[level],
        "reasons": reasons,
        "layers": layers,
    }


def render_health_report(report: dict[str, Any]) -> str:
    """渲染人读状态摘要，直接嵌入每日报告与 09:25 下单前自检。"""
    lvl = report["level"]
    mult = report["size_mult"]
    if lvl == LEVEL_HALT:
        head = "【停用熔断】禁止按策略下单（size_mult = 0.0），请先人工复核并重训/修数"
    elif lvl == LEVEL_WARN:
        head = "【警戒减仓】允许谨慎执行但自动减半仓位（size_mult = 0.5），请核查异常项"
    else:
        head = "【正常】四层防失效检查全部通过（size_mult = 1.0）"

    lines = [head]
    mq = report["layers"]["model_quality"]
    tp = report["layers"]["trade_pnl"]
    dd = report["layers"]["drawdown"]
    fd = report["layers"]["freshness_drift"]

    auc_s = f"{mq['auc']:.4f}" if np.isfinite(mq["auc"]) else "样本不足"
    ic_s = f"{mq['stock_ic']:+.4f}" if np.isfinite(mq["stock_ic"]) else "样本不足"
    lines.append(f"  1. 模型排序力({mq['level']}): 近{mq['n_days']}日/{mq['n_rows']}样本 AUC={auc_s}, 日内选股IC={ic_s}")

    wr_s = f"{tp['win_rate']*100:.1f}%" if np.isfinite(tp["win_rate"]) else "样本不足"
    mr_s = f"{tp['mean_ret']:+.2f}%" if np.isfinite(tp["mean_ret"]) else "样本不足"
    lines.append(f"  2. 实盘盈亏({tp['level']}): 累计{tp['n_all']}笔, 连亏{tp['streak']}笔, 滚动{tp['n_win']}笔胜率={wr_s}, 均值={mr_s}")
    lines.append(f"  3. 组合回撤({dd['level']}): 当前回撤={dd['current_dd_pct']:.1f}%, 历史最大回撤={dd['max_dd_pct']:.1f}%")
    age_s = f"{fd['model_age_days']}天" if fd["model_age_days"] is not None else "未提供"
    lines.append(f"  4. 过期与漂移({fd['level']}): 模型已运行{age_s}")

    if report["reasons"]:
        lines.append("  触发项:")
        for r in report["reasons"]:
            lines.append(f"    - {r}")
    return "\n".join(lines)
