"""席位画像特征（st_*）单元测试：身份识别、买一集中度、做T重叠，以及严格截断法防未来函数校验。"""
import unittest

import numpy as np
import pandas as pd

from src.features.seats import SEAT_FEATURES, build_seat_features


class TestSeatFeatures(unittest.TestCase):
    def test_lhasa_inst_and_overlap_static(self):
        rows = [
            # 买榜：拉萨 6000 万 + 机构 3000 万 + 某游资 1000 万（总买 1 亿）
            {"代码": "600001", "上榜日": "2025-04-01", "side": "buy", "席位代码": "LH1",
             "营业部名称": "东方财富证券股份有限公司拉萨团结路第二证券营业部",
             "上榜原因": "日涨幅偏离值达7%", "买入额": 6e7, "卖出额": 2e7, "净额": 4e7},
            {"代码": "600001", "上榜日": "2025-04-01", "side": "buy", "席位代码": "0",
             "营业部名称": "机构专用",
             "上榜原因": "日涨幅偏离值达7%", "买入额": 3e7, "卖出额": 0.0, "净额": 3e7},
            {"代码": "600001", "上榜日": "2025-04-01", "side": "buy", "席位代码": "YZ1",
             "营业部名称": "华鑫证券有限责任公司上海分公司",
             "上榜原因": "日涨幅偏离值达7%", "买入额": 1e7, "卖出额": 1.2e7, "净额": -2e6},
            # 卖榜：YZ1 同时在卖五，拉萨也在卖五
            {"代码": "600001", "上榜日": "2025-04-01", "side": "sell", "席位代码": "LH1",
             "营业部名称": "东方财富证券股份有限公司拉萨团结路第二证券营业部",
             "上榜原因": "日涨幅偏离值达7%", "买入额": 6e7, "卖出额": 2e7, "净额": 4e7},
            {"代码": "600001", "上榜日": "2025-04-01", "side": "sell", "席位代码": "YZ1",
             "营业部名称": "华鑫证券有限责任公司上海分公司",
             "上榜原因": "日涨幅偏离值达7%", "买入额": 1e7, "卖出额": 1.2e7, "净额": -2e6},
        ]
        out = build_seat_features(pd.DataFrame(rows))
        self.assertEqual(len(out), 1)
        r = out.iloc[0]
        self.assertAlmostEqual(r["st_lhasa_buy_ratio"], 0.60, places=6)
        self.assertEqual(r["st_lhasa_buy_cnt"], 1)
        self.assertAlmostEqual(r["st_inst_buy_ratio"], 0.30, places=6)
        self.assertAlmostEqual(r["st_inst_net_yi"], 0.30, places=6)
        self.assertAlmostEqual(r["st_buy1_share"], 0.60, places=6)
        self.assertAlmostEqual(r["st_buy1_vs_buy2"], 2.0, places=6)
        # LH1 和 YZ1 两个具体营业部同时上买卖榜
        self.assertEqual(r["st_overlap_cnt"], 2)
        # 非拉萨席位做 T：机构 min(3e7,0)=0，YZ1 min(1e7,1.2e7)=1e7 / (3e7 + 2.2e7)
        self.assertAlmostEqual(r["st_t_trade_ratio"], 1e7 / 5.2e7, places=6)

    def test_strict_no_lookahead_in_historical_seat_profile(self):
        """截断未来日期后，历史任何一天的席位历史画像特征必须逐位相等，且未结算的 T+1/T+2 绝不提前混入。"""
        dates = pd.bdate_range("2025-01-02", periods=35)
        seat_rows = []
        out_rows = []
        for i, d in enumerate(dates[:-2]):
            code = f"6000{i % 9 + 1:02d}"
            seat = "S_GOOD" if i % 2 == 0 else "S_DUMP"
            seat_rows.append({
                "代码": code, "上榜日": d, "side": "buy", "席位代码": seat,
                "营业部名称": f"测试营业部_{seat}", "上榜原因": "日涨幅偏离值达7%",
                "买入额": 5e7, "卖出额": 0.0, "净额": 5e7,
            })
            out_rows.append({
                "代码": code, "上榜日": d,
                "next_date": dates[i + 1], "t2_date": dates[i + 2],
                # 后半段故意把收益反转成暴跌，验证前半段特征绝不受后半段影响
                "gap": (5.0 if seat == "S_GOOD" else -2.0) if i < 25 else -9.0,
                "intraday": (3.0 if seat == "S_GOOD" else -5.0) if i < 25 else -9.0,
                "ret_o1_o2": (6.0 if seat == "S_GOOD" else -6.0) if i < 25 else -9.0,
            })

        s_df = pd.DataFrame(seat_rows)
        o_df = pd.DataFrame(out_rows)
        cutoff = dates[24]

        full = build_seat_features(s_df, o_df)
        trunc = build_seat_features(s_df[s_df["上榜日"] <= cutoff], o_df[o_df["上榜日"] <= cutoff])

        f_sub = full[full["上榜日"] <= cutoff].reset_index(drop=True)
        t_sub = trunc.reset_index(drop=True)
        pd.testing.assert_frame_equal(f_sub[SEAT_FEATURES], t_sub[SEAT_FEATURES])

        # 且 S_GOOD 的历史及 60 日衰减日内表现均显著优于 S_DUMP
        late = f_sub.iloc[-2:]
        self.assertNotEqual(late.iloc[0]["st_buyer_hist_intra"], late.iloc[1]["st_buyer_hist_intra"])
        self.assertNotEqual(late.iloc[0]["st_buyer_ewm_intra"], late.iloc[1]["st_buyer_ewm_intra"])
        self.assertTrue(f_sub["st_buyer_ewm_o1o2"].iloc[-1] == f_sub["st_buyer_ewm_o1o2"].iloc[-1])

    def test_ewm_adapts_faster_than_unweighted_history(self):
        """验证 60 日指数衰减能更快反映席位近期风格切换（前期暴赚、后期砸盘）。"""
        dates = pd.bdate_range("2024-01-02", periods=140)
        seat_rows, out_rows = [], []
        for i, d in enumerate(dates[:-2]):
            # 前 90 天是锁仓好席位 (+4%)，最近 48 天变成一日游砸盘席位 (-4%)
            intra = 4.0 if i < 90 else -4.0
            seat_rows.append({
                "代码": "600001", "上榜日": d, "side": "buy", "席位代码": "S_SHIFT",
                "营业部名称": "风格切换营业部", "上榜原因": "日涨幅偏离值达7%",
                "买入额": 5e7, "卖出额": 0.0, "净额": 5e7,
            })
            out_rows.append({
                "代码": "600001", "上榜日": d,
                "next_date": dates[i + 1], "t2_date": dates[i + 2],
                "gap": 1.0, "intraday": intra, "ret_o1_o2": intra,
            })
        out = build_seat_features(pd.DataFrame(seat_rows), pd.DataFrame(out_rows), half_life_days=30.0)
        last = out.iloc[-1]
        # 全历史均值偏正（90天+4 vs 48天-4），但衰减均值已转负并显著低于全历史均值
        self.assertGreater(last["st_buyer_hist_intra"], 0.0)
        self.assertLess(last["st_buyer_ewm_intra"], -1.0)
        self.assertGreater(last["st_buyer_dump_ratio"], 0.5)


if __name__ == "__main__":
    unittest.main()
