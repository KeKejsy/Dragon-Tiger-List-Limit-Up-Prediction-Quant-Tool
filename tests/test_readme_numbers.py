"""README 里的特征计数必须和注册表对得上。

原来写「75 个（龙虎榜 37 + 量价 26 + 封板 11 + 截面 6）」，加起来 80。
这种错误不会让任何东西崩，但会让读的人以为有 80 个特征、或者怀疑整份文档。
现在 README 把六个分组都列出来了，这个用例负责让它们加起来仍然等于注册表。
"""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.build import (ALL_FEATURES, FEATURE_GROUPS,  # noqa: E402
                                OPTIONAL_PRICE_FEATURES)

README = ROOT / "README.md"
PATTERN = re.compile(
    r"\*\*(\d+) 个\*\*（龙虎榜资金 (\d+) \+ 截面 (\d+) \+ 市场情绪 (\d+) "
    r"\+ 历史股性 (\d+) \+ 量价 (\d+) \+ 封板 (\d+)）")


class TestReadmeFeatureCount(unittest.TestCase):
    def test_registry_total(self):
        # 注册表本身 = 75。这个数变了说明加/删了特征，README 和模型都要跟着动。
        self.assertEqual(len(ALL_FEATURES) + len(OPTIONAL_PRICE_FEATURES), 75)

    def test_groups_add_up_to_registry(self):
        grouped = sum(len(v) for v in FEATURE_GROUPS.values())
        ungrouped = [c for c in list(ALL_FEATURES) + list(OPTIONAL_PRICE_FEATURES)
                     if c not in {x for v in FEATURE_GROUPS.values() for x in v}]
        self.assertEqual(grouped + len(ungrouped), 75)
        self.assertEqual(len(ungrouped), 3)

    def test_readme_line_adds_up(self):
        m = PATTERN.search(README.read_text(encoding="utf-8"))
        self.assertIsNotNone(m, "README 的特征计数行被改坏了，找不到六个分组")
        total, *parts = map(int, m.groups())
        self.assertEqual(sum(parts), total, msg=f"分组合计 {sum(parts)} ≠ {total}")
        self.assertEqual(total, len(ALL_FEATURES) + len(OPTIONAL_PRICE_FEATURES))

    def test_readme_group_numbers_match_registry(self):
        m = PATTERN.search(README.read_text(encoding="utf-8"))
        total, *parts = map(int, m.groups())
        want = [len(FEATURE_GROUPS[k]) for k in
                ("龙虎榜资金", "截面", "市场情绪", "历史股性", "封板")]
        got = [parts[0], parts[1], parts[2], parts[3], parts[5]]
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
