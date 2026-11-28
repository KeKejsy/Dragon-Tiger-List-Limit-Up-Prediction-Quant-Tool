"""龙虎榜特征测试。重点是防未来函数——这一项挂掉，整个模型就不用做了。"""
import unittest

import numpy as np
import pandas as pd

from src.features.build import build_feature_table, feature_report, lookahead_audit
from src.features.lhb import (
    LHB_FEATURES, POOL_OTHER, POOL_SINGLE, POOL_THREE_DAY,
    LhbFeatureConfig, build_lhb_features, classify_pool,
)

R7 = "日涨幅偏离值达到7%的前5只证券"
R20_3D = "非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计达到20%的证券"
R12_3D = "ST、*ST证券连续三个交易日内收盘价格涨幅偏离值累计达到12%的证券"
R_TURN = "日换手率达到20%的前5只证券"
R_100 = "有价格涨跌幅限制的连续10个交易日内收盘价格涨幅偏离值累计达到100%的证券"


def mk(code, date, net=1e7, amt=3e7, cap=1e9, turn=8.0, close=10.0,
       pct=9.9, reason=R7, is_st=0, after1=np.nan):
    """造一条龙虎榜记录。市场总成交额固定取席位成交额的 5 倍。"""
    return dict(
        代码=code, 名称="测试", 上榜日=date,
        龙虎榜净买额=net, 龙虎榜买入额=amt * 0.6, 龙虎榜卖出额=amt * 0.4,
        龙虎榜成交额=amt, 市场总成交额=amt * 5,
        净买额占总成交比=net / (amt * 5) * 100,
        成交额占总成交比=amt / (amt * 5) * 100,
        换手率=turn, 流通市值=cap, 收盘价=close, 涨跌幅=pct,
        上榜原因=reason, is_st=is_st, 上榜后1日=after1,
    )


class TestClassifyPool(unittest.TestCase):
    def test_single(self):
        self.assertEqual(classify_pool(R7), POOL_SINGLE)

    def test_single_with_price_limit_prefix(self):
        # 「有价格涨跌幅限制的...」含「跌幅」二字，曾被误判成下跌榜
        self.assertEqual(
            classify_pool("有价格涨跌幅限制的日收盘价格涨幅偏离值达到7%的前五只证券"),
            POOL_SINGLE,
        )

    def test_decline_board_is_other(self):
        self.assertEqual(classify_pool("日跌幅偏离值达到7%的前5只证券"), POOL_OTHER)
        self.assertEqual(
            classify_pool("有价格涨跌幅限制的日收盘价格跌幅偏离值达到7%的前五只证券"),
            POOL_OTHER,
        )

    def test_three_day_cumulative(self):
        self.assertEqual(classify_pool(R20_3D), POOL_THREE_DAY)

    def test_three_day_st(self):
        # 带 12% 的 ST 三日榜，旧版按 reason_type 会被错分到「其他」
        self.assertEqual(classify_pool(R12_3D), POOL_THREE_DAY)

    def test_turnover_is_other(self):
        self.assertEqual(classify_pool(R_TURN), POOL_OTHER)

    def test_ten_day_100pct_is_other(self):
        self.assertEqual(classify_pool(R_100), POOL_OTHER)


class TestRowFeatures(unittest.TestCase):
    def setUp(self):
        df = pd.DataFrame([mk("600001", "2024-01-02", net=2e7, amt=4e7, cap=1e9, turn=12.0, close=10.0)])
        self.row = build_lhb_features(df).iloc[0]

    def test_net_buy_yi(self):
        self.assertAlmostEqual(self.row["f_net_buy_yi"], 0.2, places=6)

    def test_net_buy_to_cap(self):
        # 2e7 / 1e9 = 2%
        self.assertAlmostEqual(self.row["f_net_buy_to_cap"], 2.0, places=6)

    def test_ratio_fields(self):
        # 市场总成交额 = 2e8，净买额占比 10%
        self.assertAlmostEqual(self.row["f_net_buy_ratio"], 0.10, places=6)
        # 席位成交 4e7 / 2e8 = 20%
        self.assertAlmostEqual(self.row["f_lhb_share"], 0.20, places=6)

    def test_buy_sell_ratio(self):
        self.assertAlmostEqual(self.row["f_buy_sell_ratio"], 1.5, places=6)

    def test_turnover_and_logs(self):
        self.assertAlmostEqual(self.row["f_turnover"], 0.12, places=6)
        self.assertAlmostEqual(self.row["f_log_price"], np.log(10.0), places=6)

    def test_flags(self):
        self.assertEqual(self.row["f_is_single"], 1)
        self.assertEqual(self.row["f_is_3day"], 0)
        self.assertEqual(self.row["f_is_sh"], 1)


class TestSectionFeatures(unittest.TestCase):
    def test_rank_within_day(self):
        df = pd.DataFrame([
            mk("600001", "2024-01-02", net=3e7),
            mk("600002", "2024-01-02", net=1e7),
            mk("600003", "2024-01-02", net=2e7),
        ])
        f = build_lhb_features(df).set_index("代码")
        self.assertEqual(f.loc["600001", "f_rank_net_buy"], 1.0)
        self.assertEqual(f.loc["600003", "f_rank_net_buy"], 2.0)
        self.assertEqual(f.loc["600002", "f_rank_net_buy"], 3.0)
        self.assertTrue((f["f_core_n"] == 3).all())
        self.assertAlmostEqual(f.loc["600001", "f_rank_net_buy_pct"], 1 / 3, places=6)

    def test_rank_ignores_falling_boards(self):
        """跌幅榜的负净买额不能把涨幅榜的排名挤下去。"""
        df = pd.DataFrame([
            mk("600001", "2024-01-02", net=1e7),
            mk("600002", "2024-01-02", net=5e7, reason="日跌幅偏离值达到7%的前5只证券"),
        ])
        f = build_lhb_features(df).set_index("代码")
        self.assertEqual(f.loc["600001", "f_rank_net_buy"], 1.0)


class TestHistoryFeatures(unittest.TestCase):
    def _frame(self, after1_list):
        rows = [mk("600001", f"2024-01-{i+2:02d}", after1=a) for i, a in enumerate(after1_list)]
        return build_lhb_features(pd.DataFrame(rows), LhbFeatureConfig(min_hist_samples=1))

    def test_first_row_has_no_history(self):
        f = self._frame([5.0])
        self.assertEqual(f.iloc[0]["f_hist_n_total"], 0)
        self.assertTrue(pd.isna(f.iloc[0]["f_hist_after1_mean"]))
        self.assertTrue(pd.isna(f.iloc[0]["f_days_since_last"]))

    def test_history_uses_only_past(self):
        f = self._frame([4.0, -2.0, 10.0])
        # 第二行只能看到第一行的 4.0
        self.assertAlmostEqual(f.iloc[1]["f_hist_after1_mean"], 4.0, places=6)
        # 第三行看到 [4.0, -2.0]
        self.assertAlmostEqual(f.iloc[2]["f_hist_after1_mean"], 1.0, places=6)
        self.assertAlmostEqual(f.iloc[2]["f_hist_win_rate"], 0.5, places=6)
        self.assertEqual(f.iloc[2]["f_hist_n_total"], 2)

    def test_limit_rate_threshold(self):
        f = self._frame([10.0, 3.0])
        self.assertAlmostEqual(f.iloc[1]["f_hist_limit_rate"], 1.0, places=6)

    def test_days_since_last(self):
        f = self._frame([1.0, 1.0])
        self.assertAlmostEqual(f.iloc[1]["f_days_since_last"], 1.0, places=6)

    def test_hist_window_count(self):
        f = self._frame([1.0, 1.0])
        self.assertEqual(f.iloc[1]["f_hist_n_60"], 1)
        self.assertEqual(f.iloc[1]["f_hist_n_250"], 1)


class TestNoLookahead(unittest.TestCase):
    """把「未来」追加进来，过去任何一行的特征都不许变。"""

    def _build(self, extra_future: int):
        rows = []
        for i in range(6):
            rows.append(mk("600001", f"2024-01-{i+2:02d}", net=(i + 1) * 1e7, after1=i * 1.0))
        # 同一天还有一只票，用来压截面特征
        rows.append(mk("600002", "2024-01-04", net=9e7, after1=8.0))
        for j in range(extra_future):
            rows.append(mk("600001", f"2024-02-{j+1:02d}", net=1e11, after1=99.0, close=99.0))
        return build_lhb_features(pd.DataFrame(rows))

    def test_append_future_does_not_change_past(self):
        base = self._build(0)
        more = self._build(4)
        cols = [c for c in LHB_FEATURES]
        a = base[cols].reset_index(drop=True)
        b = more.iloc[: len(base)][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)

    def test_lookahead_audit_passes(self):
        df = pd.DataFrame([
            mk("600001", "2024-01-02", net=1e7, after1=2.0),
            mk("600001", "2024-01-03", net=2e7, after1=-1.0),
            mk("600002", "2024-01-03", net=3e7, after1=5.0),
            mk("600001", "2024-01-04", net=4e7, after1=1.0),
        ])
        bad = lookahead_audit(df, "2024-01-03")
        self.assertTrue(bad.empty, f"疑似未来函数: {bad.to_dict('records')}")


class TestBuildFeatureTable(unittest.TestCase):
    def test_without_daily_has_no_price_cols(self):
        df = pd.DataFrame([mk("600001", "2024-01-02")])
        feat = build_feature_table(df)
        self.assertIn("f_net_buy_yi", feat.columns)
        self.assertNotIn("p_board_type", feat.columns)
        self.assertEqual(feat.iloc[0]["in_core_pool"], 1)

    def test_other_pool_excluded_from_core(self):
        df = pd.DataFrame([mk("600001", "2024-01-02", reason=R_TURN)])
        feat = build_feature_table(df)
        self.assertEqual(feat.iloc[0]["in_core_pool"], 0)

    def test_deduplicate(self):
        df = pd.DataFrame([mk("600001", "2024-01-02"), mk("600001", "2024-01-02")])
        self.assertEqual(len(build_feature_table(df)), 1)

    def test_multi_reason_merged_not_dropped(self):
        """同一天同时触发涨幅偏离和换手率，应合并成一行并保留两个标记。"""
        df = pd.DataFrame([
            mk("600001", "2024-01-02", net=2e7),
            mk("600001", "2024-01-02", net=2e7, reason=R_TURN),
        ])
        f = build_lhb_features(df)
        self.assertEqual(len(f), 1)
        self.assertEqual(f.iloc[0]["f_n_reason"], 2)
        self.assertEqual(f.iloc[0]["f_is_single"], 1)
        self.assertEqual(f.iloc[0]["pool"], POOL_SINGLE)
        self.assertAlmostEqual(f.iloc[0]["f_net_buy_yi"], 0.2, places=6)

    def test_single_and_three_day_both_flagged(self):
        df = pd.DataFrame([
            mk("600001", "2024-01-02"),
            mk("600001", "2024-01-02", reason=R20_3D),
        ])
        f = build_lhb_features(df)
        self.assertEqual(len(f), 1)
        self.assertEqual(int(f.iloc[0]["f_is_single"]), 1)
        self.assertEqual(int(f.iloc[0]["f_is_3day"]), 1)
        self.assertEqual(f.iloc[0]["pool"], POOL_SINGLE)

    def test_feature_report(self):
        df = pd.DataFrame([mk("600001", f"2024-01-{i+2:02d}") for i in range(3)])
        rep = feature_report(build_feature_table(df))
        self.assertIn("缺失率", rep.columns)
        self.assertGreater(len(rep), 20)


if __name__ == "__main__":
    unittest.main()
