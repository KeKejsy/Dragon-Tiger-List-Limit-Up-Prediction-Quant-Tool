"""预期开盘准度统计（23_track_live.gap_quality）的边界与口径。

这个统计是买点规则第一道门槛的唯一体检手段，容易被改出静默错误：
样本太少时不该硬算、分档要覆盖全部样本、偏差方向不能写反。
"""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

track = importlib.import_module("23_track_live")   # 文件名以数字开头


def frame(pred, actual) -> pd.DataFrame:
    return pd.DataFrame({"pred_gap": pred, "gap": actual})


class TestGapQuality(unittest.TestCase):
    def test_missing_column_returns_none(self):
        self.assertIsNone(track.gap_quality(pd.DataFrame({"pred_gap": range(60)})))

    def test_too_few_rows_returns_none(self):
        # 不到 50 个样本，相关系数没有意义，宁可不算
        self.assertIsNone(track.gap_quality(frame([1.0] * 49, [1.0] * 49)))

    def test_perfect_prediction(self):
        v = np.linspace(-5, 5, 80)
        gq = track.gap_quality(frame(v, v))
        self.assertEqual(gq["n"], 80)
        self.assertAlmostEqual(gq["corr"], 1.0, places=6)
        self.assertAlmostEqual(gq["mae"], 0.0, places=6)
        self.assertAlmostEqual(gq["bias"], 0.0, places=6)
        self.assertAlmostEqual(gq["dir"], 1.0, places=6)

    def test_bias_sign_is_pred_minus_actual(self):
        # 预测恒比实际高 2 个百分点 → bias = +2
        gq = track.gap_quality(frame([3.0] * 60, [1.0] * 60))
        self.assertAlmostEqual(gq["bias"], 2.0, places=6)
        self.assertAlmostEqual(gq["mae"], 2.0, places=6)

    def test_buckets_cover_every_row(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 4, 200)
        gq = track.gap_quality(frame(a + rng.normal(0, 1, 200), a))
        self.assertEqual(sum(b[1] for b in gq["buckets"]), gq["n"])

    def test_negative_hit_rate_and_baseline(self):
        # 实际值一半为正一半为负；预测 ≤0 时全部落在负的一半
        actual = np.array([-1.0] * 50 + [1.0] * 50)
        pred = np.array([-1.0] * 50 + [1.0] * 50)
        gq = track.gap_quality(frame(pred, actual))
        self.assertEqual(gq["n_pred_neg"], 50)
        self.assertAlmostEqual(gq["hit_neg"], 1.0, places=6)
        self.assertAlmostEqual(gq["base_neg"], 0.5, places=6)

    def test_all_null_rows_are_dropped(self):
        pred = [1.0] * 40 + [np.nan] * 40
        actual = [1.0] * 40 + [1.0] * 40
        self.assertIsNone(track.gap_quality(frame(pred, actual)))


if __name__ == "__main__":
    unittest.main()
