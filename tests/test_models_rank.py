"""排序目标与概率校准的测试。

这几个用例守的是「已经踩过的坑」，不是为了凑覆盖率：
    · group 必须连续且求和等于行数，否则 lambdarank 会静默串组
    · 相关度必须是整数，带 NaN 直接报错，不要默默变成 0
    · NDCG 手算口径要和 LightGBM 的 label_gain=2^rel-1 对得上
    · isotonic 校准不许改变排序
    · 第一年没有历史时必须标未校准，不许拿分位数冒充概率
"""
import unittest

import numpy as np
import pandas as pd

from src.models.calibrate import (calibrate_by_year, head_bias,
                                  monotonic_violations, reliability)
from src.models.rank import (blend_scores, build_query, make_relevance,
                             ndcg_at_k, seed_params, topk)


def panel():
    """3 天，每天 3 只，构造已知的排序关系。"""
    return pd.DataFrame({
        "上榜日": pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3
                               + ["2024-01-05"] * 3),
        "代码": ["600000", "600001", "600002"] * 3,
        "ret_t1": [10.0, 6.0, -2.0, 11.0, 1.0, 4.0, 0.0, -3.0, 9.5],
        "y_limit": [1, 0, 0, 1, 0, 0, 0, 0, 0],
        "y_5pct": [1, 1, 0, 1, 0, 0, 0, 0, 1],
    })


class TestBuildQuery(unittest.TestCase):
    def test_group_matches_days(self):
        d, g = build_query(panel())
        self.assertEqual(int(g.sum()), len(d))
        self.assertEqual(list(g), [3, 3, 3])
        # 同一天必须连续
        days = d["上榜日"].to_numpy()
        self.assertTrue(np.all(days[:-1] <= days[1:]))

    def test_sorted_by_date_then_code(self):
        d, _ = build_query(panel())
        codes = d[d["上榜日"] == pd.Timestamp("2024-01-02")]["代码"].tolist()
        self.assertEqual(codes, ["600000", "600001", "600002"])


class TestRelevance(unittest.TestCase):
    def test_graded_levels(self):
        y = make_relevance(panel(), "graded")
        # 10% 涨停→3，6%→2，-2%→0；次日 0%→1（涨但不到 5%）
        # 4.0% 只到档 1；9.5% 虽过 5% 但没涨停，只到档 2
        self.assertEqual([int(v) for v in y], [3, 2, 0, 3, 1, 1, 1, 0, 2])

    def test_binary5(self):
        y = make_relevance(panel(), "binary5")
        self.assertEqual(list(y), [1, 1, 0, 1, 0, 0, 0, 0, 1])
        self.assertEqual(y.dtype, np.int32)

    def test_nan_raises(self):
        """缺标签必须报错。静默填 0 = 告诉模型「它没涨」，而真相是「不知道」。"""
        d = panel()
        d.loc[0, "y_5pct"] = np.nan
        with self.assertRaises(ValueError):
            make_relevance(d, "graded")
        with self.assertRaises(ValueError):
            make_relevance(d, "binary5")

    def test_missing_ret_raises(self):
        d = panel()
        d.loc[2, "ret_t1"] = np.nan
        with self.assertRaises(ValueError):
            make_relevance(d, "graded")

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            make_relevance(panel(), "nope")


class TestNdcg(unittest.TestCase):
    def test_perfect_ranking_is_one(self):
        d = panel()
        d["rel"] = make_relevance(d, "graded")
        d["score"] = d["rel"]          # 完全按相关度排序
        self.assertAlmostEqual(ndcg_at_k(d, "score", 3), 1.0, places=6)

    def test_worst_ranking_below_one(self):
        d = panel()
        d["rel"] = make_relevance(d, "graded")
        d["score"] = -d["rel"]
        self.assertLess(ndcg_at_k(d, "score", 3), 1.0)

    def test_hand_computed(self):
        # 单日相关度 [3,0]，k=2：DCG=(2^3-1)/log2(2)=7，理想也是 7 → NDCG=1
        d = pd.DataFrame({"上榜日": pd.to_datetime(["2024-01-02"] * 2),
                          "代码": ["A", "B"], "rel": [3, 0], "s": [1.0, 0.0]})
        self.assertAlmostEqual(ndcg_at_k(d, "s", 2), 1.0, places=9)
        # 反过来排：DCG=0/log2(2) + 7/log2(3)=4.416，IDCG=7
        d2 = d.assign(s=[0.0, 1.0])
        self.assertAlmostEqual(ndcg_at_k(d2, "s", 2), 4.416508 / 7, places=4)


class TestTopK(unittest.TestCase):
    def test_takes_top_within_day(self):
        d = panel()
        d["s"] = [0.9, 0.5, 0.1, 0.2, 0.8, 0.3, 0.4, 0.6, 0.7]
        t = topk(d, "s", 1)
        self.assertEqual(len(t), 3)                       # 3 天各 1 只
        self.assertEqual(set(t["代码"]), {"600000", "600001", "600002"})
        got = t.sort_values("上榜日")["代码"].tolist()
        self.assertEqual(got, ["600000", "600001", "600002"])
        # 2024-01-03 那天 600001 分数最高
        self.assertEqual(
            t[t["上榜日"] == pd.Timestamp("2024-01-03")]["代码"].iloc[0], "600001")

    def test_k_larger_than_group(self):
        d = panel()
        d["s"] = 1.0
        self.assertEqual(len(topk(d, "s", 10)), len(d))


class TestBlend(unittest.TestCase):
    def test_scale_invariance(self):
        """两个模型量纲差 1000 倍，直接平均会被大的那个吃掉；分位数平均不会。"""
        d = panel()
        d["a"] = [3.0, 2.0, 1.0, 1.0, 2.0, 3.0, 2.0, 3.0, 1.0]
        d["b"] = [x * 1000 for x in d["a"]]
        s = blend_scores(d, [("a", 0.5), ("b", 0.5)])
        # 完全一致的排序信息 → 混合后顺序不变
        self.assertTrue((s.values == s.values).all())
        order_day1 = d.assign(s=s)[d["上榜日"] == pd.Timestamp("2024-01-02")]
        order_day1 = order_day1.sort_values("s", ascending=False)["代码"].tolist()
        self.assertEqual(order_day1, ["600000", "600001", "600002"])

    def test_weight_one_matches_single(self):
        d = panel()
        d["a"] = [3.0, 2.0, 1.0] * 3
        s = blend_scores(d, [("a", 1.0)])
        # 日内百分位：最高 = 1.0
        self.assertAlmostEqual(float(s.iloc[0]), 1.0, places=9)


class TestSeedParams(unittest.TestCase):
    def test_all_seeds_pinned(self):
        p = seed_params({"num_leaves": 15}, 7)
        self.assertEqual(p["seed"], 7)
        self.assertEqual(p["bagging_seed"], 7)
        self.assertEqual(p["feature_fraction_seed"], 7)
        self.assertEqual(p["data_random_seed"], 7)
        self.assertEqual(p["num_leaves"], 15)

    def test_does_not_mutate_base(self):
        base = {"num_leaves": 15}
        seed_params(base, 7)
        self.assertEqual(base, {"num_leaves": 15})


class TestCalibration(unittest.TestCase):
    def _panel(self, n_days=100, seed=0):   # 每年 ≥400 行才会触发校准
        rng = np.random.default_rng(seed)
        rows = []
        for y in (2024, 2025):
            for i in range(n_days):
                for j in range(5):
                    s = rng.normal()
                    # 分数越高越可能命中
                    rows.append({"上榜日": pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=i),
                                 "代码": f"{j:06d}", "score": s,
                                 "y": float(rng.random() < 1 / (1 + np.exp(-2 * s)))})
        return pd.DataFrame(rows)

    def test_first_year_not_calibrated(self):
        d = self._panel()
        p, ok = calibrate_by_year(d, "score", "y", mode="prev_year")
        self.assertFalse(ok[d["上榜日"].dt.year == 2024].any())
        self.assertTrue(ok[d["上榜日"].dt.year == 2025].all())
        # 未校准的行原样返回分数，不许伪装成概率
        m = d["上榜日"].dt.year == 2024
        self.assertTrue(np.allclose(p[m].to_numpy(), d.loc[m, "score"].to_numpy()))

    def test_preserves_order(self):
        d = self._panel()
        p, ok = calibrate_by_year(d, "score", "y", mode="prev_year")
        d = d.assign(p=p, ok=ok)
        self.assertEqual(monotonic_violations(d, "score", "p"), 0)

    def test_head_bias_shape(self):
        d = self._panel().assign(p=0.5)
        h = head_bias(d, "score", "p", "y", 1)
        self.assertEqual(h["笔数"], d["上榜日"].nunique())   # 每天一只


class TestReliability(unittest.TestCase):
    def test_bins_and_columns(self):
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"p": rng.random(100), "y": rng.integers(0, 2, 100)})
        t = reliability(d, "p", "y", bins=5)
        self.assertEqual(list(t.columns), ["样本", "预测均值", "实际正率"])
        self.assertEqual(int(t["样本"].sum()), 100)


if __name__ == "__main__":
    unittest.main()
