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


class TestCombineStates(unittest.TestCase):
    """两个口径合并：取保守，且不能把主口径的判定改掉。"""

    @staticmethod
    def st(level, win=0.80, mean=6.0, n=20, n_all=55, reason=None):
        return {"level": level, "reason": reason or [], "streak": 0,
                "win": win, "mean": mean, "n": n, "n_all": n_all}

    def test_peer_worse_wins(self):
        a = self.st("正常")
        b = self.st("警戒", 0.65, 2.6, 20, 179, ["滚动 20 笔均值 +2.6%（警戒 +3.0%）"])
        out = track.combine_states(a, b)
        self.assertEqual(out["level"], "警戒")
        self.assertTrue(out["diverged"])
        self.assertEqual(out["_from"], "复核")
        self.assertIn("均值", out["reason"][0])

    def test_primary_worse_keeps_primary(self):
        a = self.st("停用", reason=["连续亏损 5 笔"])
        b = self.st("正常")
        out = track.combine_states(a, b)
        self.assertEqual(out["level"], "停用")
        self.assertEqual(out["_from"], "存档")

    def test_primary_level_is_preserved(self):
        # 合并后 level 被覆盖，但要能还原出主口径自己的判定
        a = self.st("正常")
        b = self.st("警戒")
        out = track.combine_states(a, b)
        self.assertEqual(out["_primary_level"], "正常")

    def test_same_level_not_diverged(self):
        out = track.combine_states(self.st("警戒"), self.st("警戒"))
        self.assertFalse(out["diverged"])

    def test_no_peer_returns_primary_untouched(self):
        a = self.st("正常")
        self.assertIs(track.combine_states(a, None), a)

    def test_render_lists_both_lines(self):
        a = self.st("正常")
        b = self.st("警戒", 0.65, 2.6, 20, 179, ["滚动 20 笔均值 +2.6%（警戒 +3.0%）"])
        text = "\n".join(track.render_stop_state(track.combine_states(a, b)))
        self.assertIn("存档：正常", text)
        self.assertIn("复核：警戒", text)
        self.assertIn("取更差的一档", text)


class TestTradeReturn(unittest.TestCase):
    """买点收益必须扣成本：止损判定是拿它比阈值的。"""

    def test_zero_cost_equals_gross(self):
        net, gross = track.trade_return(10.0, 11.0, cost=0)
        self.assertAlmostEqual(net, gross)
        self.assertAlmostEqual(gross, 10.0)

    def test_net_is_below_gross_by_about_cost(self):
        # 小额收益时差额≈成本本身（1% 涨幅：0.303pp）
        net, gross = track.trade_return(10.0, 10.1)
        self.assertLess(net, gross)
        self.assertAlmostEqual(gross - net, 0.303, places=2)
        # 大额收益时差额略大于成本（10% 涨幅：0.33pp = 0.3 + 0.3×10%）
        net2, gross2 = track.trade_return(10.0, 11.0)
        self.assertAlmostEqual(gross2 - net2, 0.33, places=2)

    def test_cost_is_multiplicative_not_subtractive(self):
        # (1+r)*(1-c) 而不是 r-c：大涨幅时两者差得出来
        net, gross = track.trade_return(10.0, 13.0, cost=1.0)
        expect = ((13.0 / 10.0) * 0.99 - 1) * 100
        self.assertAlmostEqual(net, expect, places=9)
        self.assertNotAlmostEqual(net, gross - 1.0, places=3)

    def test_loss_gets_slightly_worse(self):
        net, gross = track.trade_return(10.0, 9.0)
        self.assertAlmostEqual(gross, -10.0)
        self.assertLess(net, gross)      # 亏钱时成本再压一层

    def test_default_cost_constant(self):
        self.assertAlmostEqual(track.COST_PCT, 0.3)
        self.assertAlmostEqual(track.trade_return(10.0, 11.0)[0],
                               track.trade_return(10.0, 11.0, cost=track.COST_PCT)[0])


class TestExRightSplicing(unittest.TestCase):
    """除权日不能用 T2开/T1开 直接相除。"""

    def test_no_ex_right_equals_naive(self):
        # 平常日子 pc2 == c1，两段式和直接相除必须一样
        net, gross = track.trade_return(10.0, 11.0, c1=10.5, pc2=10.5)
        self.assertAlmostEqual(gross, (11.0 / 10.0 - 1) * 100, places=9)
        self.assertAlmostEqual(net, track.trade_return(10.0, 11.0)[0], places=9)

    def test_ten_for_ten_is_not_a_crash(self):
        # T1 收盘 10.5，10 送 10 → 次日 preclose 5.25、开盘 5.5，实际涨 10%
        _, gross = track.trade_return(10.0, 5.5, c1=10.5, pc2=5.25)
        self.assertAlmostEqual(gross, 10.0, places=6)
        # 直接相除会记成 -45%，一次就把均值打到停用线以下
        naive = (5.5 / 10.0 - 1) * 100
        self.assertLess(naive, -40)

    def test_split_with_drop(self):
        # T1 买入 10.0、收盘 10.0；10 送 10 → T+2 前收 5.0，开盘 4.75（跌 5%）
        _, gross = track.trade_return(10.0, 4.75, c1=10.0, pc2=5.0)
        self.assertAlmostEqual(gross, -5.0, places=6)

    def test_zero_preclose_falls_back(self):
        # preclose 缺失/为 0 时退回简单比值，不能除零
        net, gross = track.trade_return(10.0, 11.0, c1=10.5, pc2=0.0)
        self.assertAlmostEqual(gross, 10.0, places=9)

    def test_missing_close_falls_back(self):
        net, gross = track.trade_return(10.0, 11.0)
        self.assertAlmostEqual(gross, 10.0, places=9)


if __name__ == "__main__":
    unittest.main()
