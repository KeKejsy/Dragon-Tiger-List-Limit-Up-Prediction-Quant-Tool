"""买点状态机：停牌 / 缺数据 / 待回填 / 不买 / 已买。

「停牌」和「缺数据」必须分开。raw/daily 是按需更新的（只更新上榜股），
网络超时漏补也会让 T+1 那天没有 K 线。把它们都写成「停牌，买不到」，
人会以为自己错过了一笔交易，实际只是数据没拉到 —— 这两种情况该做的
事情完全不同：一个是认了，一个是重跑补数。

判定依据是日线的覆盖范围，不是猜：
    日线已经跨过 T+1 却没有这天 → 当天真没交易（停牌）
    日线还没到 T+1             → 数据问题（到期了叫缺数据，没到期叫待回填）
"""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

track = importlib.import_module("23_track_live")   # 文件名以数字开头

DAY = pd.Timestamp("2026-11-25")     # 上榜日
T1 = pd.Timestamp("2026-11-26")
T2 = pd.Timestamp("2026-11-27")


def write_daily(root: Path, code: str, dates, open_=10.0, close=None, preclose=None):
    """造一只票的日线。dates 里没有的交易日 = 那天没数据。"""
    n = len(dates)
    df = pd.DataFrame({
        "date": [pd.Timestamp(d) for d in dates],
        "open": [open_] * n,
        "close": close if close is not None else [open_] * n,
        "preclose": preclose if preclose is not None else [open_] * n,
    })
    df.to_parquet(root / f"{code}.parquet", index=False)


def hist_row(code="000001", p=0.80, gap=-1.0, core=0):
    # core 默认 0（非核心池）：极端日要在非核心池上才拦
    return {"上榜日": DAY, "代码": code, "名称": "测试股", "收盘价": 10.0,
            "p_limit_cal": p, "pred_gap": gap, "in_core_pool": core}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self._daily, self._days = track.DAILY, track.trading_days
        track.DAILY = self.dir
        track.trading_days = lambda: ({DAY: T1}, {DAY: T2})

    def tearDown(self):
        track.DAILY, track.trading_days = self._daily, self._days
        self.tmp.cleanup()

    def run_one(self, dates, **kw):
        write_daily(self.dir, "000001", dates, **kw)
        out = track.find_trades(pd.DataFrame([hist_row()]))
        self.assertEqual(len(out), 1)
        return out.iloc[0]


class TestT1Missing(Base):
    def test_t1_before_file_end_but_absent_is_suspension(self):
        # 日线有 11-27、11-28，偏偏没有 11-26 → 那天真没交易
        r = self.run_one(["2026-11-24", "2026-11-27", "2026-11-28"])
        self.assertEqual(r["状态"], "停牌")

    def test_t1_after_file_end_and_past_is_missing_data(self):
        # 日线只到 11-25，T+1 早就过去了 → 数据没更新，不是停牌
        r = self.run_one(["2026-11-24", "2026-11-25"])
        self.assertEqual(r["状态"], "缺数据")

    def test_t1_after_file_end_and_future_is_pending(self):
        # T+1 还没到（现在比它早），拉不到也正常
        track.trading_days = lambda: ({DAY: DAY + pd.Timedelta(days=400)},
                                      {DAY: DAY + pd.Timedelta(days=401)})
        r = self.run_one(["2026-11-24", "2026-11-25"])
        self.assertEqual(r["状态"], "待回填")


class TestNormalPath(Base):
    def test_bought_and_settled(self):
        # 开盘 10.0 → 11.0，涨 10%
        df = pd.DataFrame({
            "date": [pd.Timestamp(d) for d in ("2026-11-25", "2026-11-26", "2026-11-27")],
            "open": [10.0, 10.0, 11.0],
            "close": [10.0, 10.5, 11.0],
            "preclose": [10.0, 10.0, 10.5],
        })
        df.to_parquet(self.dir / "000001.parquet", index=False)
        out = track.find_trades(pd.DataFrame([hist_row()]))
        r = out.iloc[0]
        self.assertEqual(r["状态"], "已买")
        # 毛 10%，净 = (1.10 × 0.997 - 1) = 9.67%（不是简单减 0.3）
        self.assertAlmostEqual(r["毛收益"], 10.0, places=6)
        self.assertAlmostEqual(r["收益"], (1.10 * 0.997 - 1) * 100, places=6)

    def test_open_too_high_is_skipped(self):
        # 开盘 +5%（>3%），按规则放弃
        df = pd.DataFrame({
            "date": [pd.Timestamp(d) for d in ("2026-11-25", "2026-11-26", "2026-11-27")],
            "open": [10.0, 10.5, 11.0],
            "close": [10.0, 10.5, 11.0],
            "preclose": [10.0, 10.0, 10.5],
        })
        df.to_parquet(self.dir / "000001.parquet", index=False)
        r = track.find_trades(pd.DataFrame([hist_row()])).iloc[0]
        self.assertEqual(r["状态"], "不买")
        self.assertGreater(r["gap"], 3.0)

    def test_gap_column_is_t1_open_vs_preclose(self):
        df = pd.DataFrame({
            "date": [pd.Timestamp(d) for d in ("2026-11-25", "2026-11-26", "2026-11-27")],
            "open": [10.0, 10.2, 10.3],
            "close": [10.0, 10.2, 10.3],
            "preclose": [10.0, 10.1, 10.2],
        })
        df.to_parquet(self.dir / "000001.parquet", index=False)
        r = track.find_trades(pd.DataFrame([hist_row()])).iloc[0]
        self.assertAlmostEqual(r["gap"], (10.2 / 10.1 - 1) * 100, places=6)

    def test_ex_right_day_is_not_a_crash(self):
        # T1 开盘 10.0、收盘 10.5；10 送 10 → T+2 前收 5.25、开盘 5.5
        # 实际是 +10%，直接 5.5/10.0 会记成 -45%
        df = pd.DataFrame({
            "date": [pd.Timestamp(d) for d in ("2026-11-25", "2026-11-26", "2026-11-27")],
            "open": [10.0, 10.0, 5.5],
            "close": [10.0, 10.5, 5.5],
            "preclose": [10.0, 10.0, 5.25],
        })
        df.to_parquet(self.dir / "000001.parquet", index=False)
        r = track.find_trades(pd.DataFrame([hist_row()])).iloc[0]
        self.assertEqual(r["状态"], "已买")
        self.assertAlmostEqual(r["毛收益"], 10.0, places=4)

    def test_unadjusted_ex_right_day_not_counted_as_crash(self):
        # 真实日线 preclose 未除权（仍为 10.5），T+2 开盘 5.5（-47.6%），不能记成已买暴亏触发停用
        df = pd.DataFrame({
            "date": [pd.Timestamp(d) for d in ("2026-11-25", "2026-11-26", "2026-11-27")],
            "open": [10.0, 10.0, 5.5],
            "close": [10.0, 10.5, 5.5],
            "preclose": [10.0, 10.0, 10.5],
        })
        df.to_parquet(self.dir / "000001.parquet", index=False)
        r = track.find_trades(pd.DataFrame([hist_row()])).iloc[0]
        self.assertEqual(r["状态"], "除权缺因子")
        self.assertTrue(pd.isna(r.get("收益")))


class TestExtremeDay(Base):
    """极端日的非核心池票概率是全池外推出来的，系统性偏高，不能当买点。

    但核心池的票照常买：16 那天判外推后会回退到核心池，实盘拿到的就是那批。
    """

    def test_extreme_day_core_pool_is_still_bought(self):
        write_daily(self.dir, "000001", ["2026-11-25", "2026-11-26", "2026-11-27"])
        row = dict(hist_row(core=1), extreme=1)
        out = track.find_trades(pd.DataFrame([row]))
        self.assertEqual(out.iloc[0]["状态"], "已买")

    def test_extreme_row_is_marked_not_bought(self):
        write_daily(self.dir, "000001", ["2026-11-25", "2026-11-26", "2026-11-27"])
        row = dict(hist_row(), extreme=1)
        out = track.find_trades(pd.DataFrame([row]))
        self.assertEqual(out.iloc[0]["状态"], "极端日")
        self.assertTrue(pd.isna(out.iloc[0].get("收益")))

    def test_normal_day_still_bought(self):
        write_daily(self.dir, "000001", ["2026-11-25", "2026-11-26", "2026-11-27"])
        row = dict(hist_row(), extreme=0)
        out = track.find_trades(pd.DataFrame([row]))
        self.assertEqual(out.iloc[0]["状态"], "已买")

    def test_extreme_excluded_from_f_section_and_warned(self):
        write_daily(self.dir, "000001", ["2026-11-25", "2026-11-26", "2026-11-27"])
        trades = track.find_trades(pd.DataFrame([dict(hist_row(), extreme=1)]))
        self._oos, track.oos_stop_state = track.oos_stop_state, lambda: None
        try:
            allm = pd.DataFrame({"上榜日": [DAY]})
            text = "\n".join(track.tomorrow_hint(trades, allm, None))
        finally:
            track.oos_stop_state = self._oos
        self.assertIn("没有买点", text)
        self.assertIn("极端日规则拦下", text)
        self.assertIn("不能当买点", text)
        # 不能把它列成「触发 N 只」
        self.assertNotIn("触发 1 只", text)


class TestNotTriggered(Base):
    def test_low_gap_requires_high_probability(self):
        # P<60% 不进买点，哪怕预期开得很低
        write_daily(self.dir, "000001", ["2026-11-25", "2026-11-26", "2026-11-27"])
        out = track.find_trades(pd.DataFrame([hist_row(p=0.50)]))
        self.assertEqual(len(out), 0)

    def test_positive_pred_gap_excluded(self):
        write_daily(self.dir, "000001", ["2026-11-25", "2026-11-26", "2026-11-27"])
        out = track.find_trades(pd.DataFrame([hist_row(gap=1.0)]))
        self.assertEqual(len(out), 0)


if __name__ == "__main__":
    unittest.main()
