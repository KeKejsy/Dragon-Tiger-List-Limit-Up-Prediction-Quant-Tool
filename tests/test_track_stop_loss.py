"""退出规则（23_track_live.stop_loss_state）的触发边界。

这是唯一会在真金白银上喊「停」的逻辑，阈值写错或方向写反不会报错，
只会静默失效 —— 所以每条线都要单独钉住。
"""

import importlib
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

track = importlib.import_module("23_track_live")   # 文件名以数字开头


def trades(rets: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "上榜日": pd.date_range("2026-01-01", periods=len(rets)),
        "状态": "已买",
        "收益": rets,
    })


class TestStopLossState(unittest.TestCase):
    def test_empty_is_normal(self):
        self.assertEqual(track.stop_loss_state(pd.DataFrame())["level"], "正常")

    def test_only_bought_rows_count(self):
        d = trades([7.0] * 20)
        d.loc[0, "状态"] = "不买"
        st = track.stop_loss_state(d)
        self.assertEqual(st["n_all"], 19)

    def test_small_sample_no_window_stats(self):
        # 5 笔、只有末尾 1 笔亏：滚动窗口不足 15 笔，胜率/均值不给结论
        st = track.stop_loss_state(trades([7.0] * 4 + [-3.0]))
        self.assertEqual(st["level"], "正常")
        self.assertEqual(st["streak"], 1)
        self.assertTrue(pd.isna(st["win"]))
        self.assertTrue(pd.isna(st["mean"]))

    def test_small_sample_streak_still_halts(self):
        # 连亏是顺序信号，不看样本量：刚上线就 5 连亏，比"样本不足继续跑"危险
        st = track.stop_loss_state(trades([-3.0] * 5))
        self.assertEqual(st["level"], "停用")
        self.assertEqual(st["streak"], 5)
        self.assertTrue(pd.isna(st["win"]))

    def test_streak_3_warns(self):
        st = track.stop_loss_state(trades([7.0] * 17 + [-3.0] * 3))
        self.assertEqual(st["level"], "警戒")

    def test_streak_5_halts(self):
        st = track.stop_loss_state(trades([7.0] * 15 + [-3.0] * 5))
        self.assertEqual(st["level"], "停用")
        self.assertIn("连续亏损", st["reason"][0])

    def test_high_win_rate_but_4_streak_still_warns(self):
        # 16 胜 4 负、胜率 80%、均值 +5%，但末尾 4 连亏 —— 仍应警戒
        st = track.stop_loss_state(trades([7.0] * 16 + [-3.0] * 4))
        self.assertEqual(st["level"], "警戒")

    def test_low_win_rate_halts(self):
        # 8 胜 12 负 = 40%，低于 55%
        st = track.stop_loss_state(trades([7.0] * 8 + [-3.0] * 12))
        self.assertEqual(st["level"], "停用")
        self.assertTrue(any("胜率" in x for x in st["reason"]))

    def test_low_mean_warns_not_halts(self):
        # 全胜但每笔只有 +2%：均值跌破警戒线 3.0%，未到停用线 1.5%
        st = track.stop_loss_state(trades([2.0] * 19 + [0.5]))
        self.assertEqual(st["level"], "警戒")
        self.assertTrue(any("均值" in x for x in st["reason"]))

    def test_mean_below_halt_line(self):
        st = track.stop_loss_state(trades([1.0] * 20))
        self.assertEqual(st["level"], "停用")

    def test_healthy_is_normal(self):
        # 19 胜 1 负，末尾只有 1 连亏
        st = track.stop_loss_state(trades([7.0] * 19 + [-3.0]))
        self.assertEqual(st["level"], "正常")
        self.assertEqual(st["reason"], [])

    def test_window_only_looks_back_20(self):
        # 30 笔里前 10 笔大赚，后 20 笔全亏：滚动窗口只看后 20 笔
        st = track.stop_loss_state(trades([20.0] * 10 + [-2.0] * 20))
        self.assertEqual(st["n"], 20)
        self.assertAlmostEqual(st["win"], 0.0)

    def test_render_mentions_halt(self):
        st = track.stop_loss_state(trades([7.0] * 15 + [-3.0] * 5))
        text = "\n".join(track.render_stop_state(st))
        self.assertIn("停用", text)
        self.assertIn("不要", text)


if __name__ == "__main__":
    unittest.main()
