"""防回归：下单说明不许再写「不需要盯盘」。

A 股集合竞价规则（P0-2）
    09:15–09:20  可挂可撤
    09:20–09:25  不可撤单，挂进去就锁死
    09:25        撮合，出开盘价
    09:25–09:30  不接受新申报，但可以撤单
    09:30 起      连续竞价，没撤的单继续挂在盘口

所以「开盘价高于挂单价就自动不成交、不需要盯盘」是**错的**：集合竞价不成交的限价单
不会自动撤销，会留在盘口，高开回落时在下跌途中被动成交——而回测的「开盘 > 3% 就放弃」
把这类成交全排除了。一旦留单，实盘就比回测多做一批最差的交易，两边从此不可比。

这个用例只管文档/文案有没有把话说反，不管代码逻辑——P0-2 的本质是一句错话。
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
TRACK = ROOT / "scripts" / "23_track_live.py"

# 这些说法一旦出现，就是又回到「挂完就走」的错误认知
FORBIDDEN = ("不需要盯盘", "自动不成交", "不用盯盘", "自动撤单")


class TestOrderRulesWording(unittest.TestCase):
    def test_readme_has_no_watch_free_claim(self):
        txt = README.read_text(encoding="utf-8")
        for w in FORBIDDEN:
            self.assertNotIn(w, txt, msg=f"README 又出现了「{w}」")

    def test_track_script_has_no_watch_free_claim(self):
        txt = TRACK.read_text(encoding="utf-8")
        for w in FORBIDDEN:
            self.assertNotIn(w, txt, msg=f"23_track_live.py 又出现了「{w}」")

    def test_readme_states_the_cancel_window(self):
        txt = README.read_text(encoding="utf-8")
        # 必须写清三个动作：9:20 前撤、9:20–9:25 不可撤、9:25–9:30 补救撤
        self.assertIn("9:25–9:30", txt)
        self.assertIn("不可撤单", txt)
        self.assertIn("不会自动撤销", txt)

    def test_script_states_the_cancel_window(self):
        txt = TRACK.read_text(encoding="utf-8")
        self.assertIn("9:25–9:30", txt)
        self.assertIn("不可撤单", txt)
        self.assertIn("不会自动撤销", txt)

    def test_f_section_warns_about_passive_fill(self):
        # 光说「要撤单」不够，得说清不撤会怎样，否则还是会被当成可选项
        txt = TRACK.read_text(encoding="utf-8")
        self.assertIn("被动成交", txt)
        self.assertRegex(txt, re.compile(r"开盘\s*>\s*3%|开盘>3%|开盘 > 3%"))


if __name__ == "__main__":
    unittest.main()
