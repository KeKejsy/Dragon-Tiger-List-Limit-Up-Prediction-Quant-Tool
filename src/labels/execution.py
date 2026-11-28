"""可执行收益标签：把「预测涨停」换成「预测开盘买入到收盘卖出能赚多少」。

为什么要有这一层
  龙虎榜 T 日收盘后才公布，最早买入时点是 T+1 开盘，
  所以 T 收盘 → T+1 开盘 这段隔夜跳空（实测 +1.90%）**拿不到**。
  能拿到手的只有 T+1 开盘 → 收盘 这一段，实测均值 -0.34%。
  标签必须定义在这一段上，否则训出来的模型再准也换不成钱。

三条定义
  y_exec_ret   开盘买 → 收盘卖 的毛收益（%），回归目标
  y_exec_win   扣完成本后是否为正，分类目标
  can_buy      能不能买：一字涨停开盘买不到，停牌/无行情不能买

成本口径（单次完整买卖）
  买入：佣金万 2.5 + 过户费万 0.1 + 滑点 0.15%（开盘价成交，主板龙虎榜股开盘瞬间冲击大）
  卖出：佣金万 2.5 + 过户费万 0.1 + 印花税千 1 + 滑点 0.05%
  合计 0.35%
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.labels.limit_price import TOL


@dataclass
class ExecConfig:
    """执行成本与阈值配置。"""
    commission: float = 0.00025      # 佣金，单边
    transfer: float = 0.00001        # 过户费，单边
    stamp: float = 0.001             # 印花税，仅卖出
    slip_buy: float = 0.0015         # 开盘价买入滑点
    slip_sell: float = 0.0005        # 收盘价卖出滑点

    @property
    def round_trip_pct(self) -> float:
        """一次完整买卖的成本（百分点）。"""
        buy = (self.commission + self.transfer + self.slip_buy) * 100
        sell = (self.commission + self.transfer + self.stamp + self.slip_sell) * 100
        return round(buy + sell, 4)


def build_exec_target(
    df: pd.DataFrame,
    cfg: ExecConfig | None = None,
    gap_threshold: float | None = None,
) -> pd.DataFrame:
    """在数据集上生成可执行收益标签。

    参数
        df:  需含 intraday（开盘→收盘 %）、gap（隔夜跳空 %）、p_board_type、y_limit
             p_board_type 里 3 = 一字板
        cfg: 成本配置
        gap_threshold: 只要跳空 <= 该值的样本（百分点），None 表示不筛
    返回
        原表 + can_buy / y_exec_ret / y_exec_win / y_exec_ret_net
    """
    cfg = cfg or ExecConfig()
    out = df.copy()

    intraday = pd.to_numeric(out.get("intraday"), errors="coerce") if "intraday" in out else None
    gap = pd.to_numeric(out.get("gap"), errors="coerce") if "gap" in out else None
    if intraday is None or gap is None:
        raise ValueError("缺少 intraday / gap 列，请先用 src/labels/builder.py 生成标签")

    # 能不能在开盘价买进：`y_limit_tradable` 为 NaN 就代表「开盘即涨停」
    # （builder.py 里 tradable = open < 涨停价，一字板和 T 字板都会被打掉）
    tradable = out.get("y_limit_tradable")
    if tradable is None:
        # 没有该列时退化为「板型不是一字」，精度略差
        board = pd.to_numeric(out.get("p_board_type"), errors="coerce")
        buyable = board.notna() & board.ne(3)
        out["_buyable_note"] = "fallback_board_type"
    else:
        buyable = tradable.notna()

    out["can_buy"] = (buyable & intraday.notna() & gap.notna()).astype(int)

    if gap_threshold is not None:
        out["can_buy"] = (out["can_buy"].eq(1) & (gap <= gap_threshold)).astype(int)

    out["y_exec_ret"] = np.where(out["can_buy"].eq(1), intraday, np.nan)
    out["y_exec_ret_net"] = out["y_exec_ret"] - cfg.round_trip_pct
    out["y_exec_win"] = np.where(
        out["can_buy"].eq(1),
        (out["y_exec_ret_net"] > 0).astype(float),
        np.nan,
    )
    return out


def apply_limit_down_rule(
    df: pd.DataFrame,
    cfg: ExecConfig | None = None,
    tol_pct: float = 0.15,
) -> pd.DataFrame:
    """收盘跌停的样本卖不掉，必须顺延到 T+2 收盘。

    为什么必须处理
      实测低开 ≤ -2% 的样本里 20.2% 收盘跌停。跌停板上没有买盘，
      「收盘价卖出」这个假设不成立。若不修正，回测会系统性高估收益：
      单笔均值 +0.97% → 修正后 +0.34%，最大回撤 -41% → -74%。

    判定：收盘价触及跌停 = intraday <= (0.9 / (1+gap) - 1) + tol
          （主板涨跌停 10%，开盘价相对前收的比例是 1+gap）
    顺延：return = 上榜后2日 - gap，即 T+1 开盘买 → T+2 收盘卖

    需要列：intraday / gap / 上榜后2日
    """
    cfg = cfg or ExecConfig()
    out = df.copy()
    need = {"intraday", "gap", "上榜后2日"}
    missing = need - set(out.columns)
    if missing:
        raise ValueError(f"缺少字段: {missing}")

    intraday = pd.to_numeric(out["intraday"], errors="coerce")
    gap = pd.to_numeric(out["gap"], errors="coerce")
    after2 = pd.to_numeric(out["上榜后2日"], errors="coerce")

    floor = (0.9 / (1 + gap / 100).clip(lower=1e-6) - 1) * 100
    out["sold_at_limit_down"] = (intraday <= floor + tol_pct).astype(int)

    hold = after2 - gap                             # T+1 开盘买 → T+2 收盘卖
    exec_ret = np.where(out["sold_at_limit_down"].eq(1), hold, intraday)
    out["y_exec_ret_cons"] = np.where(out["can_buy"].eq(1), exec_ret, np.nan)
    out["y_exec_ret_cons_net"] = out["y_exec_ret_cons"] - cfg.round_trip_pct
    return out


def exec_summary(df: pd.DataFrame, cfg: ExecConfig | None = None) -> dict:
    """标签分布摘要，用来验收标签口径。"""
    cfg = cfg or ExecConfig()
    d = df[df["can_buy"] == 1]
    r = d["y_exec_ret"].dropna()
    out = {
        "可买样本": len(d),
        "占比": f"{len(d)/len(df)*100:.1f}%",
        "成本": f"{cfg.round_trip_pct:.2f}%",
        "毛收益均值": f"{r.mean():+.2f}%",
        "毛收益中位": f"{r.median():+.2f}%",
        "净收益均值": f"{r.mean()-cfg.round_trip_pct:+.2f}%",
        "净收益胜率": f"{(r > cfg.round_trip_pct).mean()*100:.1f}%",
    }
    return out
