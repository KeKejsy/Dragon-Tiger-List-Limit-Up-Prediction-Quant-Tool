"""分钟线补数的窗口切分。

2026-12-02 晚上 daily.bat 连挂三次，根因就在这个函数的前身：它写的是
「从文件最后一天一直拉到今天」。000544 的分钟线停在 2022-07-15，2026-12-02
又上榜一次 —— 那个区间是 4 年半、5 万多根 5 分钟线，baostock 直接回
"Error -5 ... incomplete or truncated stream"，25 秒超时后重试，重试里的
bs.logout() 又卡在坏连接上不返回，整晚不动、连报告都打不出来。

正确的做法是只补「上榜日里文件还没有的那几天」，各 ±PAD_DAYS。
这些用例盯的就是这件事：**任何一只票都不能因为文件太旧而拉出跨年大区间。**
"""

import importlib
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

upd = importlib.import_module("21_update_latest")   # 文件名以数字开头

TODAY = "2026-12-02"


def span(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


class TestNoGiantWindow(unittest.TestCase):
    def test_stale_file_does_not_pull_years(self):
        # 000544 那个真实案例：文件停在 2022-07-15，今天上榜
        wins, dropped = upd.minute_windows(
            ["2022-07-15", "2026-12-02"], have={"2022-07-15"}, today=TODAY, exists=True)
        self.assertEqual(len(wins), 1)
        self.assertEqual(dropped, 0)
        s, e = wins[0]
        self.assertLessEqual(span(s, e), 2 * upd.PAD_DAYS + 1)
        self.assertLessEqual(e, TODAY)

    def test_every_window_is_bounded(self):
        """不管上榜日跨度多大，每一段都得是「几个月内」的量级，不能是几年。

        两个 ±7 天的窗口重叠时会合成一段，最长约 4×PAD_DAYS ≈ 28 天 —— 这是
        合理的；要拦住的是「串成一整年」那种链式合并（见下面的 Cap 用例）。
        """
        dates = ["2020-01-03", "2021-06-15", "2024-03-01", "2026-11-20", "2026-12-02"]
        wins, _ = upd.minute_windows(dates, have=set(), today=TODAY, exists=False)
        for s, e in wins:
            self.assertLessEqual(span(s, e), 4 * upd.PAD_DAYS, msg=f"{s}~{e}")

    def test_window_never_exceeds_today(self):
        wins, _ = upd.minute_windows(["2026-12-02"], have=set(), today=TODAY, exists=False)
        self.assertEqual(wins, [("2026-11-25", "2026-12-02")])


class TestMissingDates(unittest.TestCase):
    def test_only_missing_dates_are_fetched(self):
        have = {"2026-11-25", "2026-11-26", "2026-12-01"}
        wins, _ = upd.minute_windows(
            ["2026-11-25", "2026-12-02"], have=have, today=TODAY, exists=True)
        self.assertEqual(wins, [("2026-11-25", "2026-12-02")])

    def test_nothing_missing_returns_empty(self):
        wins, dropped = upd.minute_windows(
            ["2026-12-01"], have={"2026-12-01"}, today=TODAY, exists=True)
        self.assertEqual(wins, [])
        self.assertEqual(dropped, 0)

    def test_old_gaps_ignored_when_file_exists(self):
        """已有文件时，90 天以外的缺口不回头补。"""
        old = (date.fromisoformat(TODAY)
               - timedelta(days=upd.MINUTE_LOOKBACK_DAYS + 30)).isoformat()
        wins, _ = upd.minute_windows([old], have=set(), today=TODAY, exists=True)
        self.assertEqual(wins, [])

    def test_old_gaps_kept_when_building_from_scratch(self):
        """没有文件（从零重建）时，老日期也要补，否则库不完整。"""
        old = "2020-05-08"
        wins, _ = upd.minute_windows([old], have=set(), today=TODAY, exists=False)
        self.assertEqual(len(wins), 1)
        self.assertTrue(wins[0][0] <= old <= wins[0][1])


class TestMerging(unittest.TestCase):
    def test_adjacent_windows_merge(self):
        # 12-01 和 12-02 都是上榜日，±7 天后完全重叠 → 合并成一段
        wins, _ = upd.minute_windows(["2026-12-01", "2026-12-02"], have=set(),
                                     today=TODAY, exists=False)
        self.assertEqual(len(wins), 1)

    def test_far_apart_stay_separate(self):
        wins, _ = upd.minute_windows(["2026-06-03", "2026-12-02"], have=set(),
                                     today=TODAY, exists=False)
        self.assertEqual(len(wins), 2)

    def test_merged_window_is_still_bounded(self):
        wins, _ = upd.minute_windows(
            ["2026-11-20", "2026-11-23", "2026-11-25", "2026-11-30", "2026-12-02"],
            have=set(), today=TODAY, exists=False)
        self.assertEqual(len(wins), 1)
        self.assertLessEqual(span(*wins[0]), 30)

    def test_future_dates_skipped(self):
        wins, _ = upd.minute_windows(["2027-01-05"], have=set(), today=TODAY, exists=False)
        self.assertEqual(wins, [])


class TestCap(unittest.TestCase):
    def test_too_many_windows_keep_most_recent(self):
        # 24 个间隔很远的日期 → 24 段，只保留最近 MAX_MINUTE_WINDOWS 段
        dates = [(date(2026, 1, 1) + timedelta(days=14 * i)).isoformat() for i in range(24)]
        wins, dropped = upd.minute_windows(dates, have=set(), today=TODAY, exists=False)
        self.assertEqual(len(wins), upd.MAX_MINUTE_WINDOWS)
        self.assertEqual(dropped, 24 - upd.MAX_MINUTE_WINDOWS)
        # 保留的必须是最近的：最后一段应以最大那个上榜日为中心
        last = date.fromisoformat(dates[-1])
        self.assertEqual(wins[-1][0],
                         (last - timedelta(days=upd.PAD_DAYS)).isoformat())
        # 而且必须是一段一段的，不能被链式合并成一整年
        self.assertLessEqual(span(*wins[-1]), 4 * upd.PAD_DAYS)

    def test_cap_not_triggered_below_limit(self):
        _, dropped = upd.minute_windows(["2026-12-02"], have=set(), today=TODAY, exists=False)
        self.assertEqual(dropped, 0)


if __name__ == "__main__":
    unittest.main()
