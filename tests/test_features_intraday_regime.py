"""日内微观特征（m_*）与全主板真实情绪特征（r_*）单元测试及防未来函数校验。"""
import unittest

import numpy as np
import pandas as pd

from src.features.intraday import INTRADAY_FEATURES, build_intraday_features, extract_exec_prices
from src.features.regime_mkt import (
    MARKET_REGIME_COLS, aggregate_market_regime, extract_stock_daily_flags,
)


def _make_day_bars(date_str: str, opens, highs, lows, closes, vols=None, amts=None) -> pd.DataFrame:
    n = len(closes)
    vols = vols if vols is not None else [10000] * n
    amts = amts if amts is not None else [float(c) * v for c, v in zip(closes, vols)]
    return pd.DataFrame({
        "date": [date_str] * n,
        "time": [f"{date_str.replace('-', '')}{9 + (i * 5 + 35) // 60:02d}{(i * 5 + 35) % 60:02d}00000"
                 for i in range(n)],
        "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": vols, "amount": amts,
    })


class TestIntradayFeatures(unittest.TestCase):
    def test_steady_uptrend_and_no_cross_day_leakage(self):
        c1 = np.linspace(10.0, 10.8, 48)
        o1 = c1 - 0.02
        h1 = c1 + 0.02
        l1 = o1 - 0.01
        d1 = _make_day_bars("2025-05-06", o1, h1, l1, c1)

        # 第二天暴跌，截断前后第一天特征必须逐位相等
        c2 = np.linspace(10.5, 9.5, 48)
        d2 = _make_day_bars("2025-05-07", c2 + 0.02, c2 + 0.03, c2 - 0.02, c2)

        f_single = build_intraday_features(d1, "600001")
        f_both = build_intraday_features(pd.concat([d1, d2], ignore_index=True), "600001")

        pd.testing.assert_series_equal(
            f_single.iloc[0][INTRADAY_FEATURES],
            f_both.iloc[0][INTRADAY_FEATURES],
            check_names=False,
        )
        r = f_single.iloc[0]
        self.assertGreater(r["m_close_vwap_dev"], 0.02)
        self.assertGreater(r["m_tail30_ret"], 0.0)
        self.assertAlmostEqual(r["m_high_time_pct"], 1.0, places=6)
        self.assertAlmostEqual(r["m_up_amt_share"], 1.0, places=6)

    def test_exec_prices_exact_bars(self):
        c = np.linspace(10.0, 10.47, 48)
        o = c.copy()
        o[0] = 9.95
        d = _make_day_bars("2025-05-06", o, c + 0.05, o - 0.05, c)
        ex = extract_exec_prices(d, "600001")
        self.assertAlmostEqual(ex.iloc[0]["px_0930_open"], 9.95, places=6)
        self.assertAlmostEqual(ex.iloc[0]["px_1450_close"], c[-3], places=6)


class TestMarketRegimeNoLookahead(unittest.TestCase):
    def test_truncation_keeps_historical_regime_identical(self):
        dates = pd.bdate_range("2025-03-03", periods=8)
        parts = []
        for idx, code in enumerate(("600001", "600002", "000001")):
            prices = [10.0, 11.0, 12.1, 11.8, 12.0, 13.2, 12.5, 11.25] if idx == 0 else [10.0] * 8
            pres = [10.0] + prices[:-1]
            highs = [p * (1.08 if idx == 1 and k == 2 else 1.0) for k, p in enumerate(prices)]
            if idx == 1:
                highs[2] = 11.0  # 触板未封（炸板）
            df = pd.DataFrame({
                "date": dates, "open": prices, "high": highs,
                "low": [p * 0.99 for p in prices], "close": prices,
                "preclose": pres, "amount": [1e8] * 8,
            })
            parts.append((code, df))

        full_flags = pd.concat([extract_stock_daily_flags(d, c) for c, d in parts], ignore_index=True)
        trunc_flags = pd.concat([extract_stock_daily_flags(d.iloc[:-2], c) for c, d in parts], ignore_index=True)

        m_full = aggregate_market_regime(full_flags)
        m_trunc = aggregate_market_regime(trunc_flags)

        # 截掉最后两天后，前 6 天的全部 13 个市场情绪指标必须逐位一致
        pd.testing.assert_frame_equal(
            m_full.iloc[:-2][MARKET_REGIME_COLS].reset_index(drop=True),
            m_trunc[MARKET_REGIME_COLS].reset_index(drop=True),
        )
        # Day 1 600001 涨停，Day 2 继续涨停（+10%），所以 Day 2 的 r_prev_zt_ret 应约为 +10%
        self.assertAlmostEqual(m_full.iloc[2]["r_prev_zt_ret"], 0.10, places=4)


if __name__ == "__main__":
    unittest.main()
