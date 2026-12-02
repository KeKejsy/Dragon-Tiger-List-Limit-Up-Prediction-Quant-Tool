"""防回归 P0-4：年份不能写死。

2027 年到来的第一秒，三处硬编码会同时静默失效：
  1. `FOLDS` 末折停在 2026-12-31 → 2027 年的样本进不了 oos，回测曲线不动了
  2. 校准窗口写死 `< 2026-01-01` / `== 2025` → 2027 年还在用很旧的样本
  3. `21` 写死 `lhb_2026.parquet` → 年度文件不再同步

第 1 条只能告警、不能自动加折（自动加折 = deploy 静默重训）。
第 2 条可以安全动态化，2026 年的输出必须逐位不变。
"""

import importlib
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

fc = importlib.import_module("16_daily_forecast")   # 文件名以数字开头


class TestCalibWindows(unittest.TestCase):
    def test_2026_matches_the_old_hardcode(self):
        # 原来是写死 < 2026-01-01 和 == 2025，改完必须完全等价
        start, prev = fc.calib_windows(pd.Timestamp("2026-12-01"))
        self.assertEqual(start, pd.Timestamp("2026-01-01"))
        self.assertEqual(prev, 2025)

    def test_2027_rolls_forward(self):
        for day in ("2027-01-04", "2027-12-31"):
            start, prev = fc.calib_windows(pd.Timestamp(day))
            self.assertEqual(start, pd.Timestamp("2027-01-01"))
            self.assertEqual(prev, 2026)

    def test_accepts_date_and_string(self):
        # 调用方传进来的是 Timestamp，但补跑路径可能给 date / str
        self.assertEqual(fc.calib_windows("2026-11-25")[0], pd.Timestamp("2026-01-01"))
        self.assertEqual(fc.calib_windows(pd.Timestamp("2026-11-25").date())[0],
                         pd.Timestamp("2026-01-01"))


class TestFoldCoverageWarning(unittest.TestCase):
    def frame(self, days):
        return pd.DataFrame({"上榜日": pd.to_datetime(days)})

    def test_no_warning_inside_coverage(self):
        log: list[str] = []
        fc.check_fold_coverage(self.frame(["2026-11-30", "2026-12-01"]), log)
        self.assertEqual(log, [])

    def test_warns_past_last_fold(self):
        log: list[str] = []
        fc.check_fold_coverage(self.frame(["2026-12-31", "2027-01-04"]), log)
        text = "\n".join(log)
        self.assertIn("超出验证折覆盖", text)
        self.assertIn("2027", text)
        # 必须说清「不能自动加折」和「那等于重训」，否则下一个人会顺手改成动态
        self.assertIn("人工", text)
        self.assertIn("重训", text)

    def test_empty_frame_is_silent(self):
        log: list[str] = []
        fc.check_fold_coverage(pd.DataFrame({"上榜日": []}), log)
        self.assertEqual(log, [])

    def test_last_fold_end_is_2026(self):
        # FOLDS 末折的测试期末尾。改了它就必须同步改告警文案和上面的用例。
        self.assertEqual(fc.FOLDS[-1][2], "2026-12-31")

    def test_folds_are_contiguous_years(self):
        # 自动加折最容易踩的坑：折之间留空隙或重叠，样本被算两遍/漏掉
        for (tr_end, te_s, te_e) in fc.FOLDS:
            self.assertEqual(pd.Timestamp(te_s).year, pd.Timestamp(te_e).year)
            self.assertEqual(te_s[5:], "01-01")
            self.assertEqual(te_e[5:], "12-31")
        for a, b in zip(fc.FOLDS, fc.FOLDS[1:]):
            self.assertLess(pd.Timestamp(a[2]), pd.Timestamp(b[1]))


if __name__ == "__main__":
    unittest.main()
