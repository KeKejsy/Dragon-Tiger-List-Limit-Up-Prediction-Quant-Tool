"""可执行收益标签测试。"""
import unittest

import numpy as np
import pandas as pd

from src.labels.execution import (ExecConfig, apply_limit_down_rule,
                                   build_exec_target, exec_summary)


def frame(rows):
    """rows: (intraday, gap, y_limit_tradable, board_type)"""
    return pd.DataFrame([{
        "intraday": r[0], "gap": r[1],
        "y_limit_tradable": r[2], "p_board_type": r[3],
    } for r in rows])


class TestExecConfig(unittest.TestCase):
    def test_round_trip_cost(self):
        # 买入 0.176% + 卖出 0.176% = 0.352% → 四舍五入 0.352
        self.assertAlmostEqual(ExecConfig().round_trip_pct, 0.352, places=3)


class TestBuildExecTarget(unittest.TestCase):
    def test_can_buy_filters_yizi(self):
        df = frame([
            (1.5, 2.0, 1.0, 1),      # 可买
            (0.5, 9.9, np.nan, 3),   # 一字开盘，买不到
            (-2.0, -3.0, 0.0, 2),    # T 字板：y_limit_tradable 为 0 也算可买？
        ])
        out = build_exec_target(df)
        self.assertEqual(out["can_buy"].tolist(), [1, 0, 1])

    def test_y_exec_ret_only_on_buyable(self):
        df = frame([(1.5, 2.0, 1.0, 1), (0.5, 9.9, np.nan, 3)])
        out = build_exec_target(df)
        self.assertAlmostEqual(out.iloc[0]["y_exec_ret"], 1.5)
        self.assertTrue(np.isnan(out.iloc[1]["y_exec_ret"]))

    def test_net_subtracts_cost(self):
        df = frame([(1.0, 0.0, 1.0, 1)])
        out = build_exec_target(df)
        self.assertAlmostEqual(out.iloc[0]["y_exec_ret_net"], 1.0 - 0.352, places=3)

    def test_win_flag_uses_net(self):
        df = frame([(0.2, 0.0, 1.0, 1), (0.5, 0.0, 1.0, 1)])
        out = build_exec_target(df)
        # 毛 0.2% 扣 0.352% 后为负 → 不算赢；0.5% 扣完 0.148% 为正
        self.assertEqual(out["y_exec_win"].tolist(), [0.0, 1.0])

    def test_gap_threshold(self):
        df = frame([(-1.0, -3.0, 1.0, 1), (2.0, 1.0, 1.0, 1)])
        out = build_exec_target(df, gap_threshold=-2.0)
        self.assertEqual(out["can_buy"].tolist(), [1, 0])

    def test_missing_columns_raise(self):
        with self.assertRaises(ValueError):
            build_exec_target(pd.DataFrame({"intraday": [1.0]}))

    def test_fallback_when_no_tradable_column(self):
        df = pd.DataFrame({"intraday": [1.0], "gap": [0.0], "p_board_type": [3]})
        out = build_exec_target(df)
        self.assertEqual(out.iloc[0]["can_buy"], 0)   # 一字板按不可买处理


class TestExecSummary(unittest.TestCase):
    def test_summary_runs(self):
        df = build_exec_target(frame([(1.0, 0.0, 1.0, 1), (2.0, -1.0, 1.0, 1)]))
        s = exec_summary(df)
        self.assertEqual(s["可买样本"], 2)


if __name__ == "__main__":
    unittest.main()


class TestLimitDownRule(unittest.TestCase):
    """收盘跌停卖不掉，必须顺延到 T+2。"""

    def _frame(self, rows):
        return pd.DataFrame([{
            "intraday": r[0], "gap": r[1], "上榜后2日": r[2], "can_buy": 1
        } for r in rows])

    def test_detects_limit_down_close(self):
        # gap=-2% 时跌停收盘约 -8.16%，这里给 -8.2% 应判为跌停
        df = self._frame([(-8.2, -2.0, 5.0)])
        out = apply_limit_down_rule(df)
        self.assertEqual(out.iloc[0]["sold_at_limit_down"], 1)
        # 顺延后收益 = 上榜后2日 - gap = 5 - (-2) = 7
        self.assertAlmostEqual(out.iloc[0]["y_exec_ret_cons"], 7.0, places=4)

    def test_normal_close_keeps_intraday(self):
        df = self._frame([(3.0, -3.0, -1.0)])
        out = apply_limit_down_rule(df)
        self.assertEqual(out.iloc[0]["sold_at_limit_down"], 0)
        self.assertAlmostEqual(out.iloc[0]["y_exec_ret_cons"], 3.0, places=4)

    def test_net_subtracts_cost(self):
        df = self._frame([(3.0, -3.0, -1.0)])
        out = apply_limit_down_rule(df)
        self.assertAlmostEqual(out.iloc[0]["y_exec_ret_cons_net"], 3.0 - 0.352, places=3)

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            apply_limit_down_rule(pd.DataFrame({"intraday": [1.0], "gap": [0.0]}))
