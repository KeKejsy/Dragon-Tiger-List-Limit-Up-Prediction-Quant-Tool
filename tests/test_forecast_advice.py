"""防回归：16_daily_forecast 只描述状态，不再给第二套买点。

背景（P0-1）
    16 号脚本曾经自带一张【低开候选】表，触发价算的是 `收盘 × 0.97`（必须低开 3%
    才买）；而 23_track_live 的 F 段用 `收盘 × 1.03`（涨了也能买）。同一晚上两份
    报告方向相反，看哪份都可能下错单。候选表和操作建议已经删掉，买点只留 F 段一处。

    删代码容易，被「顺手补回来」更容易 —— 这几个用例就是拦住那次回退。
"""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

fc = importlib.import_module("16_daily_forecast")   # 文件名以数字开头


def day_frame(n: int = 6) -> pd.DataFrame:
    """够 render_day 用的最小样本：它只读这几列。"""
    return pd.DataFrame({
        "代码": [f"00000{i}" for i in range(n)],
        "名称": ["测试股"] * n,
        "s_5pct": np.linspace(0.90, 0.40, n),
        "p_limit_cal": np.linspace(0.70, 0.20, n),
        "p_5pct_cal": np.linspace(0.80, 0.30, n),
        "pred_gap": np.linspace(6.0, -4.0, n),
        "f_pct_chg": np.linspace(0.10, -0.02, n),
        "p_is_zt": [1, 1, 0, 0, 0, 1],
        "s_is_zt": [1, 1, 1, 0, 0, 0],
    })


class TestAdviceSaysNoTrade(unittest.TestCase):
    # 任何一个出现，就说明有人又把买卖建议写回来了
    FORBIDDEN = ("买", "卖", "观望", "别追", "挂单", "撤单", "仓位", "止损", "建议")

    def rows(self):
        base = dict(代码="000001", 名称="平安银行", p_limit_cal=0.70,
                    p_5pct_cal=0.80, f_pct_chg=0.05, s_5pct=0.90)
        out = []
        for p_zt, s_zt in [(1, 1), (0, 1), (0, 0)]:
            for gap in (8.0, 3.0, 0.0, -3.0, np.nan):
                out.append({**base, "p_is_zt": p_zt, "s_is_zt": s_zt,
                            "pred_gap": gap})
        return out

    def test_no_trade_verb_in_any_state(self):
        for r in self.rows():
            txt = fc.advice(r)
            for w in self.FORBIDDEN:
                self.assertNotIn(w, txt,
                                 msg=f"p_is_zt={r['p_is_zt']} s_is_zt={r['s_is_zt']} "
                                     f"gap={r['pred_gap']} → {txt}")

    def test_sealed_and_broken_are_distinguished(self):
        # 描述本身还得有用：封板 / 炸板 / 未封板 不能糊成一句
        mk = lambda p, s: {"p_is_zt": p, "s_is_zt": s, "pred_gap": 1.0}  # noqa: E731
        self.assertIn("封板", fc.advice(mk(1, 1)))
        self.assertNotIn("未", fc.advice(mk(1, 1)))
        self.assertIn("炸板", fc.advice(mk(0, 1)))
        self.assertIn("未封板", fc.advice(mk(0, 0)))

    def test_gap_buckets_cover_boundaries(self):
        mk = lambda g: {"p_is_zt": 1, "s_is_zt": 1, "pred_gap": g}  # noqa: E731
        self.assertIn("大幅高开", fc.advice(mk(5.0)))
        self.assertIn("高开", fc.advice(mk(2.0)))
        self.assertIn("平开", fc.advice(mk(-1.0)))     # -1 归平开，边界含在内
        self.assertIn("低开", fc.advice(mk(-1.01)))
        self.assertNotIn("预期", fc.advice({"p_is_zt": 1, "pred_gap": np.nan}))


class TestRenderDayHasNoBuyPoint(unittest.TestCase):
    def render(self) -> str:
        log: list[str] = []
        fc.render_day(day_frame(), "测试日 2026-12-03（T+1）", log)
        return "\n".join(log)

    def test_no_low_open_candidate_table(self):
        txt = self.render()
        self.assertNotIn("低开候选", txt)
        self.assertNotIn("触发价", txt)
        self.assertNotIn("股数", txt)      # 一旦出现仓位计算，就是表又回来了

    def test_header_says_status_not_advice(self):
        txt = self.render()
        self.assertIn("状态", txt)
        self.assertNotIn("操作意见", txt)

    def test_still_renders_every_row(self):
        # 删表别把主表一起删了
        txt = self.render()
        for i in range(6):
            self.assertIn(f"00000{i}", txt)
        self.assertIn("按 5% 分数降序", txt)

    def test_points_to_track_live(self):
        # 买点在 F 段，纸上得写清楚去哪儿看，否则用户以为今天没有建议
        txt = self.render()
        self.assertIn("23_track_live", txt)
        self.assertIn("F 明日操作", txt)


if __name__ == "__main__":
    unittest.main()
