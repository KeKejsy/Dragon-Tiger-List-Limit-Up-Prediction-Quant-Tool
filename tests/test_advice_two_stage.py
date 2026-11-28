"""双时点建议的单元测试。"""
import unittest

import pandas as pd

from src.advice.two_stage import (
    DEFAULT_TRIGGER_PCT,
    ROUND_TRIP_COST,
    expected_edge,
    post_lhb_plan,
    tail_scan,
)


def mk_minute(code: str, closes: list[float], amounts: list[float] | None = None) -> pd.DataFrame:
    """造一天的 48 根 bar，closes 不足 48 根时用最后一个值补齐。"""
    closes = list(closes) + [closes[-1]] * (48 - len(closes))
    amounts = amounts or [0.1] * 48
    amounts = list(amounts) + [0.1] * (48 - len(amounts))
    return pd.DataFrame({
        "code": [code] * 48,
        "time": [f"20261126{i:014d}" for i in range(48)],
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": [100] * 48, "amount": amounts,
    })


class TestTailScan(unittest.TestCase):
    def test_sealed_at_1440_is_level_a(self):
        # 前收 10.00，14:40 已 11.00 = 涨停
        df = tail_scan(mk_minute("600001", [11.0]), {"600001": 10.0}, "2026-11-26")
        self.assertEqual(df.iloc[0]["watch_level"], "A")
        self.assertEqual(df.iloc[0]["seal_1440"], 1)

    def test_5_to_7_pct_is_level_b(self):
        df = tail_scan(mk_minute("600002", [10.6]), {"600002": 10.0}, "2026-11-26")
        self.assertEqual(df.iloc[0]["watch_level"], "B")
        self.assertEqual(df.iloc[0]["seal_1440"], 0)

    def test_low_gain_is_level_c(self):
        df = tail_scan(mk_minute("600003", [10.2]), {"600003": 10.0}, "2026-11-26")
        self.assertEqual(df.iloc[0]["watch_level"], "C")

    def test_uses_only_pre_1440_amount(self):
        """成交额只能累计到 14:40，不能含尾盘——否则就是未来函数。"""
        one_yi = 1e8
        amts = [one_yi] * 44 + [100 * one_yi] * 4       # 尾盘 100 倍巨量
        df = tail_scan(mk_minute("600004", [11.0], amts), {"600004": 10.0}, "2026-11-26")
        # 44 根 x 1 亿 = 44 亿；若误含尾盘会变成 444 亿
        self.assertAlmostEqual(df.iloc[0]["amt_1440_yi"], 44.0, places=2)

    def test_skips_short_day(self):
        """停牌或半天数据不足 44 根要跳过，不能硬算。"""
        m = mk_minute("600005", [10.0]).iloc[:30]
        self.assertTrue(tail_scan(m, {"600005": 10.0}, "2026-11-26").empty)

    def test_skips_missing_preclose(self):
        self.assertTrue(tail_scan(mk_minute("600006", [10.0]), {}, "2026-11-26").empty)

    def test_level_a_sorted_first(self):
        m = pd.concat([
            mk_minute("600007", [10.2]),
            mk_minute("600008", [11.0]),
            mk_minute("600009", [10.6]),
        ])
        df = tail_scan(m, {"600007": 10.0, "600008": 10.0, "600009": 10.0}, "2026-11-26")
        self.assertEqual(df.iloc[0]["watch_level"], "A")


class TestPostLhbPlan(unittest.TestCase):
    def test_trigger_price(self):
        p = post_lhb_plan(20.00, "600001")
        self.assertAlmostEqual(p["触发价"], 19.40, places=2)   # 20 * 0.97

    def test_limit_down_price(self):
        p = post_lhb_plan(20.00, "600001")
        self.assertAlmostEqual(p["跌停价"], 18.00, places=2)

    def test_shares_are_board_lot(self):
        p = post_lhb_plan(20.00, "600001", budget=10000)
        self.assertEqual(p["可买股数"] % 100, 0)
        self.assertLessEqual(p["可买股数"] * p["触发价"], 10000)

    def test_custom_trigger(self):
        p = post_lhb_plan(10.00, "600001", trigger_pct=-4.0)
        self.assertAlmostEqual(p["触发价"], 9.60, places=2)

    def test_rejects_bad_close(self):
        with self.assertRaises(ValueError):
            post_lhb_plan(0, "600001")

    def test_note_mentions_limit_down_risk(self):
        """必须提醒一字跌停买不到，这是前面踩过的坑。"""
        p = post_lhb_plan(10.00, "600001")
        self.assertIn("跌停", p["说明"])


class TestExpectedEdge(unittest.TestCase):
    def test_net_subtracts_cost(self):
        e = expected_edge(2)
        self.assertAlmostEqual(e["单笔净收益%"], 0.53 - ROUND_TRIP_COST, places=2)

    def test_daily_scales_with_picks(self):
        # 单笔净收益先四舍五入再乘笔数，允许 1 分钱的累计舍入误差
        self.assertAlmostEqual(expected_edge(3)["单日期望净收益%"],
                               expected_edge(1)["单日期望净收益%"] * 3, places=1)

    def test_default_trigger_is_minus_3(self):
        self.assertAlmostEqual(DEFAULT_TRIGGER_PCT, -3.0)


if __name__ == "__main__":
    unittest.main()
