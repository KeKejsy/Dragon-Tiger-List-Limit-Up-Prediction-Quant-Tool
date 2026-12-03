"""极端日：识别规则 + 复核口径必须把它剔掉。

2026-12-02 的「停用」是一次假警报。复核口径（读 forecast_oos）只按
P≥60% 且 pred_gap≤0 选票，完全不知道哪些天是极端日，于是把 11-27 / 11-30
的全池票当正常样本买了 —— 那 6 笔把滚动 20 笔从 +3.2% / 70% 打到
−0.2% / 50%，触发「停用」。而实盘根本不会买：极端日 16 只输出核心池，
23 的 find_trades 又把 extreme==1 的行标成「极端日」跳过。

这些用例盯两件事：
1. 识别规则本身（与 16 的 _finish_forecast 同一条）；
2. 23 的复核口径确实把 extreme==1 的行排除在成交之外。
"""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

fc = importlib.import_module("16_daily_forecast")   # 文件名以数字开头
track = importlib.import_module("23_track_live")


def frame(rows):
    d = pd.DataFrame(rows)
    d["上榜日"] = pd.to_datetime(d["上榜日"])
    # 判据只看非核心池，没显式给就默认全部算非核心池（等价于旧的全池口径）
    if "in_core_pool" not in d.columns:
        d["in_core_pool"] = 0
    return d


class TestMarkExtremeDays(unittest.TestCase):
    def test_few_candidates_is_extreme(self):
        # 一天只有 4 只候选（平时日均 30+）→ 极端日
        rows = [{"上榜日": "2026-11-27", "代码": f"00000{i}", "p_limit": 0.1}
                for i in range(4)]
        rows += [{"上榜日": "2026-11-26", "代码": f"0001{i:02d}", "p_limit": 0.1}
                 for i in range(39)]
        out = fc.mark_extreme_days(frame(rows))
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-11-27", "extreme"].max()), 1)
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-11-26", "extreme"].max()), 0)

    def test_median_three_times_base_is_extreme(self):
        # 基准年中位 0.05，某天中位 0.60（6 倍）→ 极端日
        rows = [{"上榜日": d, "代码": f"00000{i}", "p_limit": 0.05}
                for d in ("2026-11-24", "2026-11-25") for i in range(30)]
        rows += [{"上榜日": "2026-11-30", "代码": f"00001{i}", "p_limit": 0.60}
                 for i in range(30)]
        out = fc.mark_extreme_days(frame(rows))
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-11-30", "extreme"].max()), 1)
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-11-24", "extreme"].max()), 0)

    def test_normal_day_not_flagged(self):
        rows = [{"上榜日": d, "代码": f"0000{i:02d}", "p_limit": 0.08}
                for d in ("2026-11-24", "2026-11-25", "2026-11-26") for i in range(30)]
        out = fc.mark_extreme_days(frame(rows))
        self.assertEqual(int(out["extreme"].sum()), 0)

    def test_column_always_present(self):
        out = fc.mark_extreme_days(frame([{"上榜日": "2026-11-24", "代码": "000001",
                                           "p_limit": 0.1}]))
        self.assertIn("extreme", out.columns)

    def test_does_not_mutate_input(self):
        d = frame([{"上榜日": "2026-11-24", "代码": "000001", "p_limit": 0.1}])
        fc.mark_extreme_days(d)
        self.assertNotIn("extreme", d.columns)


class TestNonCoreIsTheReference(unittest.TestCase):
    """判据的分母/分子都只看非核心池。

    核心池（涨幅偏离榜）次日涨停率 24%，非核心池 8.7%，两批票的分数天然不在
    一个量级。2026-12-02 就是拿全池中位比才擦线误判的：核心池 27/47 把全池
    中位拉到 35.3%，可回退后核心池 23 只的中位只有 26.4%（正常水平）。
    """

    def _baseline(self):
        return [{"上榜日": d, "代码": f"0002{i:02d}", "p_limit": 0.05,
                 "in_core_pool": 0} for d in ("2026-11-30", "2026-12-01") for i in range(20)]

    def test_strong_core_pool_alone_does_not_trigger(self):
        # 核心池 30 只 0.65、非核心 10 只 0.05 → 全池中位很高，但不是外推
        rows = [{"上榜日": "2026-12-02", "代码": f"0000{i:02d}", "p_limit": 0.65,
                 "in_core_pool": 1} for i in range(30)]
        rows += [{"上榜日": "2026-12-02", "代码": f"0001{i:02d}", "p_limit": 0.05,
                  "in_core_pool": 0} for i in range(10)]
        out = fc.mark_extreme_days(frame(rows + self._baseline()))
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-12-02", "extreme"].max()), 0)

    def test_hot_noncore_triggers_with_normal_core(self):
        # 核心池 20 只 0.10（正常）、非核心 12 只 0.50（10 倍）→ 极端日
        rows = [{"上榜日": "2026-12-02", "代码": f"0000{i:02d}", "p_limit": 0.10,
                 "in_core_pool": 1} for i in range(20)]
        rows += [{"上榜日": "2026-12-02", "代码": f"0001{i:02d}", "p_limit": 0.50,
                  "in_core_pool": 0} for i in range(12)]
        out = fc.mark_extreme_days(frame(rows + self._baseline()))
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-12-02", "extreme"].max()), 1)

    def test_thin_noncore_is_not_enough(self):
        # 非核心池只有 6 只，中位再高也不判 —— 样本太少，中位不稳
        rows = [{"上榜日": "2026-12-02", "代码": f"0000{i:02d}", "p_limit": 0.10,
                 "in_core_pool": 1} for i in range(20)]
        rows += [{"上榜日": "2026-12-02", "代码": f"0001{i:02d}", "p_limit": 0.70,
                  "in_core_pool": 0} for i in range(6)]
        out = fc.mark_extreme_days(frame(rows + self._baseline()))
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-12-02", "extreme"].max()), 0)

    def test_base_ignores_core_pool_scores(self):
        # 核心池那批 0.80 不该抬高分母
        rows = [{"上榜日": d, "代码": f"0000{i:02d}", "p_limit": 0.80,
                 "in_core_pool": 1} for d in ("2026-11-30", "2026-12-01") for i in range(30)]
        rows += [{"上榜日": d, "代码": f"0001{i:02d}", "p_limit": 0.05,
                  "in_core_pool": 0} for d in ("2026-11-30", "2026-12-01") for i in range(30)]
        base = fc.noncore_base_median(frame(rows))
        self.assertAlmostEqual(float(base.loc[2026]), 0.05, places=6)

    def test_limit_up_in_other_pool_not_mistaken_for_extrapolation(self):
        # 大盘暴涨日：15 只真涨停股（p_is_zt=1）因偏离不足 7% 掉进 in_core_pool=0，
        # 模型合理打高分 0.55，另 12 只未涨停非核心票仅 0.06 → 不应误判为外推极端日
        rows = [{"上榜日": "2026-12-02", "代码": f"0000{i:02d}", "p_limit": 0.55,
                 "in_core_pool": 0, "p_is_zt": 1} for i in range(15)]
        rows += [{"上榜日": "2026-12-02", "代码": f"0001{i:02d}", "p_limit": 0.06,
                  "in_core_pool": 0, "p_is_zt": 0} for i in range(12)]
        base = [{"上榜日": d, "代码": f"0002{i:02d}", "p_limit": 0.05,
                 "in_core_pool": 0, "p_is_zt": 0}
                for d in ("2026-11-30", "2026-12-01") for i in range(20)]
        out = fc.mark_extreme_days(frame(rows + base))
        self.assertEqual(int(out.loc[out["上榜日"] == "2026-12-02", "extreme"].max()), 0)

    def test_no_intra_year_future_lookahead(self):
        # 年初某天中位 0.14（前两日基准 0.06，未过 3 倍线），下半年大量 0.03 不得倒推把年初改判成极端日
        early = [{"上榜日": d, "代码": f"0000{i:02d}", "p_limit": 0.06, "in_core_pool": 0}
                 for d in ("2026-01-05", "2026-01-06") for i in range(15)]
        target = [{"上榜日": "2026-01-07", "代码": f"0001{i:02d}", "p_limit": 0.14, "in_core_pool": 0}
                  for i in range(15)]
        future = [{"上榜日": f"2026-06-{k:02d}", "代码": f"0002{i:02d}", "p_limit": 0.03, "in_core_pool": 0}
                  for k in range(1, 15) for i in range(15)]
        out_trunc = fc.mark_extreme_days(frame(early + target))
        out_full = fc.mark_extreme_days(frame(early + target + future))
        self.assertEqual(int(out_trunc.loc[out_trunc["上榜日"] == "2026-01-07", "extreme"].max()), 0)
        self.assertEqual(int(out_full.loc[out_full["上榜日"] == "2026-01-07", "extreme"].max()), 0)


class TestOosExcludesExtreme(unittest.TestCase):
    """复核口径必须跳过极端日的行，否则会交易实盘不会买的票。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        daily = root / "daily"
        daily.mkdir()
        k = pd.DataFrame({
            "date": [pd.Timestamp(x) for x in
                     ("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26",
                      "2026-11-27", "2026-11-30", "2026-12-01")],
            "open": [10.0] * 7, "close": [10.0] * 7, "preclose": [10.0] * 7,
        })
        k.to_parquet(daily / "000001.parquet", index=False)

        rows = []
        for day, ext in (("2026-11-24", 0), ("2026-11-26", 1), ("2026-11-27", 0)):
            rows.append({"上榜日": pd.Timestamp(day), "代码": "000001",
                         "p_limit_cal": 0.80, "pred_gap": -1.0, "gap": -1.0,
                         "extreme": ext, "in_core_pool": 0})
        self.oos = root / "oos.parquet"
        pd.DataFrame(rows).to_parquet(self.oos, index=False)

        self._oos, self._daily, self._cache = track.OOS, track.DAILY, track._OOS_CACHE
        track.OOS, track.DAILY = self.oos, daily
        track._OOS_CACHE = None

    def tearDown(self):
        track.OOS, track.DAILY = self._oos, self._daily
        track._OOS_CACHE = self._cache
        self.tmp.cleanup()

    def test_extreme_row_is_dropped(self):
        st = track.oos_stop_state()
        self.assertIsNotNone(st)
        # 3 行里 11-26 是极端日 → 只剩 2 笔
        self.assertEqual(st["n_all"], 2)
        self.assertEqual(st["n_extreme_days"], 1)

    def test_no_extreme_column_still_works(self):
        # 老版本的 oos 没有 extreme 列：不能炸，退回不剔除
        d = pd.read_parquet(self.oos).drop(columns=["extreme"])
        d.to_parquet(self.oos, index=False)
        track._OOS_CACHE = None
        st = track.oos_stop_state()
        self.assertIsNotNone(st)
        self.assertEqual(st["n_all"], 3)


if __name__ == "__main__":
    unittest.main()
