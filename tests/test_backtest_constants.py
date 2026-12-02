"""回测基准（BACKTEST）必须能从 forecast_oos 重算出来。

这些数字是「实盘跑偏了没有」的标尺。写错或写旧了，报告不会报错，只会悄悄
给出一个错结论 —— 上一版就是把核心池的 59.8% 当成全池基准，让 +1pp 的超额
看起来像 +8.5pp。

所以这几个数不允许手工改：改就得从数据重算，这个用例就是那道门。
数据文件不在（比如新克隆的仓库还没跑数据）时自动跳过，不阻塞单测。

容差用 ±0.01 而不是逐位相等：数据每天在长，每多一个交易日样本 +30~50 行，
六个数在小数点后第四位就会动。卡到 3 位的话这个用例会天天报红，等于没有。
0.01 足够拦住「拿错口径」这类真错（核心池口径差 5.9pp、用错分数差 0.7pp），
又不至于被数据增长吵醒。
"""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

track = importlib.import_module("23_track_live")   # 文件名以数字开头

OOS = ROOT / "data/processed/forecast_oos.parquet"
HAS_DATA = OOS.exists()


def top_k(o: pd.DataFrame, k: int) -> pd.DataFrame:
    return (o.sort_values(["上榜日", "s_5pct"], ascending=[True, False])
            .groupby("上榜日").head(k))


@unittest.skipUnless(HAS_DATA, "没有 forecast_oos.parquet，跳过")
class TestBacktestNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = pd.read_parquet(OOS)
        cls.o["上榜日"] = pd.to_datetime(cls.o["上榜日"])

    def test_top1_limit(self):
        self.assertAlmostEqual(top_k(self.o, 1)["y_limit"].mean(),
                               track.BACKTEST["top1_limit"], delta=0.01)

    def test_top3_limit(self):
        self.assertAlmostEqual(top_k(self.o, 3)["y_limit"].mean(),
                               track.BACKTEST["top3_limit"], delta=0.01)

    def test_top1_5pct(self):
        self.assertAlmostEqual(top_k(self.o, 1)["y_5pct"].mean(),
                               track.BACKTEST["top1_5pct"], delta=0.01)

    def test_pool_limit(self):
        self.assertAlmostEqual(self.o["y_limit"].mean(),
                               track.BACKTEST["pool_limit"], delta=0.01)

    def test_auc_limit_uses_probability_not_rank_score(self):
        # 涨停那条必须用 p_limit_cal（绝对概率）算，不能用组内排序分 s_5pct
        want = roc_auc_score(self.o["y_limit"], self.o["p_limit_cal"])
        self.assertAlmostEqual(want, track.BACKTEST["auc_limit"], delta=0.01)
        wrong = roc_auc_score(self.o["y_limit"], self.o["s_5pct"])
        self.assertGreater(abs(wrong - track.BACKTEST["auc_limit"]), 0.005,
                           msg="基准和 s_5pct 口径撞上了，说明又用错分数了")

    def test_auc_5pct_uses_rank_score(self):
        want = roc_auc_score(self.o["y_5pct"], self.o["s_5pct"])
        self.assertAlmostEqual(want, track.BACKTEST["auc_5pct"], delta=0.01)

    def test_all_keys_present(self):
        for k in ("top1_limit", "top3_limit", "top1_5pct", "auc_limit",
                  "auc_5pct", "pool_limit"):
            self.assertIn(k, track.BACKTEST)
            self.assertTrue(np.issubdtype(type(track.BACKTEST[k]), np.floating))


if __name__ == "__main__":
    unittest.main()
