"""板块共振（sec_*）、60日相关性动态题材同行（peer_*）与 09:25 竞价快照单元测试及防未来函数校验。"""
import unittest

import numpy as np
import pandas as pd

from src.features.sector import (
    PEER_CORR_FEATURES,
    SECTOR_STATIC_FEATURES,
    T1_SECTOR_AUCTION_FEATURES,
    build_industry_features,
    build_peer_corr_and_t1_auction,
)


class TestSectorFeatures(unittest.TestCase):
    def test_leave_one_out_and_leader_logic(self):
        dates = pd.bdate_range("2025-02-03", periods=8)
        rows = []
        for i, d in enumerate(dates):
            # 同行业两只股：600001 连板 2 天（龙头），600002 今天未涨停（+2%），600003 异行业
            rows.append({"code": "600001", "date": d, "ret": 0.10 if i >= 6 else 0.01,
                         "is_zt": int(i >= 6), "is_dt": 0, "is_broke": 0,
                         "streak": (i - 5) if i >= 6 else 0, "prev_zt": int(i == 7)})
            rows.append({"code": "600002", "date": d, "ret": 0.02,
                         "is_zt": 0, "is_dt": 0, "is_broke": 0, "streak": 0, "prev_zt": 0})
            rows.append({"code": "600003", "date": d, "ret": -0.05,
                         "is_zt": 0, "is_dt": 0, "is_broke": 0, "streak": 0, "prev_zt": 0})
        panel = pd.DataFrame(rows)
        smap = pd.DataFrame([
            {"代码": "600001", "行业": "半导体"},
            {"代码": "600002", "行业": "半导体"},
            {"代码": "600003", "行业": "银行"},
        ])
        out = build_industry_features(panel, smap)
        last = out[out["上榜日"] == dates[-1]].set_index("代码")

        # 留一法：600001 看到的同行业均涨应等于 600002 的 +2%，而非含自身的 +6%
        self.assertAlmostEqual(last.loc["600001", "sec_ret_mean"], 0.02, places=6)
        self.assertAlmostEqual(last.loc["600001", "sec_excess_ret"], 0.08, places=6)
        self.assertEqual(last.loc["600001", "sec_zt_cnt"], 0.0)
        self.assertEqual(last.loc["600001", "sec_is_leader"], 1.0)
        self.assertEqual(last.loc["600001", "sec_streak_gap"], 0.0)

        # 600002 看到同行业有 1 只涨停（600001），自身非龙头且落后 2 板
        self.assertEqual(last.loc["600002", "sec_zt_cnt"], 1.0)
        self.assertEqual(last.loc["600002", "sec_is_leader"], 0.0)
        self.assertEqual(last.loc["600002", "sec_streak_gap"], -2.0)

        # 截断防未来函数校验
        cutoff = dates[5]
        trunc = build_industry_features(panel[panel["date"] <= cutoff], smap)
        pd.testing.assert_frame_equal(
            out[out["上榜日"] <= cutoff][SECTOR_STATIC_FEATURES].reset_index(drop=True),
            trunc[SECTOR_STATIC_FEATURES].reset_index(drop=True),
        )

    def test_peer_corr_strict_no_lookahead(self):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2025-01-02", periods=45)
        f_theme = rng.normal(0.0, 0.03, size=45)
        f_other = rng.normal(0.0, 0.03, size=45)

        rows = []
        for i, d in enumerate(dates):
            # 600001 和 600002 前 40 天同属一个隐性题材（高度相关），600003 独立
            r1 = float(f_theme[i] + rng.normal(0, 0.005))
            r2 = float(f_theme[i] + rng.normal(0, 0.005))
            r3 = float(f_other[i] + rng.normal(0, 0.005))
            # 故意在最后 5 天把相关性彻底破坏，检验截断前完全不受影响
            if i >= 40:
                r2 = -r1
            for c, r in (("600001", r1), ("600002", r2), ("600003", r3)):
                rows.append({
                    "code": c, "date": d, "ret": r, "is_zt": int(r > 0.05), "is_dt": 0,
                    "next_gap": r * 50.0, "next_open_zt": 0, "next_open_dt": 0,
                })
        panel = pd.DataFrame(rows)
        smap = pd.DataFrame([
            {"代码": "600001", "行业": "机械"},
            {"代码": "600002", "行业": "电子"},
            {"代码": "600003", "行业": "机械"},
        ])
        cutoff = dates[38]
        tk_all = pd.DataFrame([{"代码": "600001", "上榜日": d} for d in dates[30:]])
        tk_cut = tk_all[tk_all["上榜日"] <= cutoff].copy()

        p_full, t1_full = build_peer_corr_and_t1_auction(panel, smap, tk_all, window=30, min_obs=20, top_k=5, min_corr=0.3)
        p_cut, t1_cut = build_peer_corr_and_t1_auction(
            panel[panel["date"] <= cutoff], smap, tk_cut, window=30, min_obs=20, top_k=5, min_corr=0.3
        )

        pd.testing.assert_frame_equal(
            p_full[p_full["上榜日"] <= cutoff][PEER_CORR_FEATURES].reset_index(drop=True),
            p_cut[PEER_CORR_FEATURES].reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            t1_full[t1_full["上榜日"] <= cutoff][T1_SECTOR_AUCTION_FEATURES].reset_index(drop=True),
            t1_cut[T1_SECTOR_AUCTION_FEATURES].reset_index(drop=True),
        )
        # 600001 在第 35 天应自动匹配到异行业但强相关的 600002
        self.assertTrue(p_cut["peer_corr_ret"].notna().all())


if __name__ == "__main__":
    unittest.main()
