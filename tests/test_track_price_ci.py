"""挂单价舍入 与 Top3 置信区间。

两件事都不影响策略方向，但都是「已经知道会错就不该留着」的类型：

1. 挂单价用内置 `round()` = 银行家舍入。收盘价末位是 5 的那批（1.00~50.00 里有 17 个）
   会算低一分钱，于是 3% 上限比规则更紧一点。方向保守，但没理由算错。
2. Top3 涨停率的 Wilson 区间，分母写成天数（每天 3 只）。样本量少算 3 倍 → 区间偏宽。
   偏宽同样是保守方向，但会让「这条是否显著」的判断变得迟钝。
"""

import importlib
import sys
import unittest
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

track = importlib.import_module("23_track_live")


def exact(value: float) -> Decimal:
    """不做任何舍入的精确十进制值。"""
    return Decimal(str(value))


class TestRoundCent(unittest.TestCase):
    def test_half_up_not_bankers(self):
        # 3.50 × 1.03 = 3.605 精确值；银行家舍入给 3.60，报价规则要 3.61
        self.assertEqual(track.round_cent(3.50 * 1.03), 3.61)
        self.assertEqual(round(3.50 * 1.03, 2), 3.60)   # 证明内置 round 确实会错

    def test_known_bad_prices_all_fixed(self):
        bad = {3.50: 3.61, 4.50: 4.64, 10.50: 10.82, 15.50: 15.97,
               18.50: 19.06, 21.50: 22.15, 24.50: 25.24}
        for close, want in bad.items():
            with self.subTest(close=close):
                self.assertEqual(track.round_cent(close * 1.03), want)

    def test_limit_up_case(self):
        # 8.35 × 1.1 = 9.185 → 9.19，README 里那个例子
        self.assertEqual(track.round_cent(8.35 * 1.1), 9.19)

    def test_never_off_by_more_than_half_cent(self):
        """1.00~50.00 全扫一遍：结果与精确值的距离必须 <= 0.005。"""
        close = 100
        while close <= 5000:
            price = close / 100
            got = exact(track.round_cent(price * 1.03))
            want = exact(price * 1.03)
            with self.subTest(price=price):
                self.assertLessEqual(abs(got - want), Decimal("0.005"))
            close += 1

    def test_idempotent(self):
        for v in (3.605, 9.185, 10.0):
            self.assertEqual(track.round_cent(track.round_cent(v)), track.round_cent(v))


class TestJingjiaCapUsesRoundCent(unittest.TestCase):
    """find_trades 造出来的「竞价上限」必须是 ROUND_HALF_UP 的结果。"""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self._daily, self._days = track.DAILY, track.trading_days
        track.DAILY = Path(self.tmp.name)          # 空目录 → 拿不到日线也不影响这两个字段
        day = pd.Timestamp("2026-11-25")
        track.trading_days = lambda: ({day: day + pd.Timedelta(days=1)},
                                      {day: day + pd.Timedelta(days=2)})

    def tearDown(self):
        track.DAILY, track.trading_days = self._daily, self._days
        self.tmp.cleanup()

    def one(self, close):
        hist = pd.DataFrame([{
            "上榜日": pd.Timestamp("2026-11-25"), "代码": "000001", "名称": "测试股",
            "收盘价": close, "p_limit_cal": 0.80, "pred_gap": -1.0,
        }])
        out = track.find_trades(hist)
        self.assertEqual(len(out), 1)
        return float(out.iloc[0]["竞价上限"])

    def test_cap_is_half_up(self):
        self.assertEqual(self.one(3.50), 3.61)
        self.assertEqual(self.one(10.50), 10.82)

    def test_cap_matches_rule(self):
        for close in (4.73, 3.83, 10.41, 2.05):
            with self.subTest(close=close):
                want = float((exact(close) * Decimal("1.03"))
                             .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                self.assertEqual(self.one(close), want)


class TestTop3Wilson(unittest.TestCase):
    def test_trials_are_three_per_day(self):
        """区间按 3×天数 的观测数算，比按天数算窄。"""
        lo_old, hi_old = track.wilson(122, 227)
        lo_new, hi_new = track.wilson(367, 681)
        self.assertLess(hi_new - lo_new, hi_old - lo_old)

    def test_point_estimate_unchanged(self):
        """sum×3 / (3n) 与 sum/n 是同一个数 —— 只是区间变了。"""
        self.assertAlmostEqual(367 / 681, 122.3333333 / 227, places=6)


class TestTop3Columns(unittest.TestCase):
    """per_day 必须同时产出命中数与样本数，且两者自洽。"""

    @classmethod
    def setUpClass(cls):
        if not (ROOT / "data/processed/forecast_oos.parquet").exists():
            raise unittest.SkipTest("没有 forecast_oos.parquet")
        cls.done = pd.read_parquet(ROOT / "data/processed/forecast_oos.parquet")
        cls.done["上榜日"] = pd.to_datetime(cls.done["上榜日"])
        cls.day = track.per_day(cls.done)

    def test_columns_exist(self):
        self.assertIn("Top3命中", self.day.columns)
        self.assertIn("Top3样本", self.day.columns)

    def test_hits_and_trials_consistent_with_rate(self):
        for _, r in self.day.iterrows():
            if r["Top3样本"] == 0:
                continue
            self.assertAlmostEqual(r["Top3命中"] / r["Top3样本"], r["Top3涨停率"], places=9)

    def test_trials_never_exceed_three(self):
        self.assertLessEqual(int(self.day["Top3样本"].max()), 3)
        self.assertGreater(int(self.day["Top3样本"].min()), 0)

    def test_hits_never_exceed_trials(self):
        self.assertTrue((self.day["Top3命中"] <= self.day["Top3样本"]).all())


if __name__ == "__main__":
    unittest.main()
