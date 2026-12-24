"""四层模型失效检测与硬熔断引擎（src/models/health.py）单元测试。"""
import unittest

import numpy as np
import pandas as pd

from src.models.health import (
    LEVEL_HALT,
    LEVEL_OK,
    LEVEL_WARN,
    check_drawdown,
    check_freshness_and_drift,
    check_model_quality,
    check_trade_pnl,
    evaluate_model_health,
    render_health_report,
)


def _make_candidates(n_days: int = 60, per_day: int = 12, signal: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    rows = []
    for d in dates:
        s = rng.normal(0.0, 1.0, size=per_day)
        ret = signal * s * 3.0 + rng.normal(0.5, 4.0, size=per_day)
        for sv, rv in zip(s, ret):
            rows.append({"上榜日": d, "s_master": sv, "rank_score": sv, "net_p30_trail": rv})
    return pd.DataFrame(rows)


class TestModelHealth(unittest.TestCase):
    def test_healthy_passes_all_four_layers(self):
        cands = _make_candidates(60, 12, signal=1.0)
        rets = [2.0, -1.0, 3.0, 1.5, -2.0] * 6  # 30 trades, 60% win, +0.7% mean
        eq = np.cumprod(1.0 + np.array(rets) * 0.0025)
        rep = evaluate_model_health(
            recent_candidates=cands,
            settled_returns_pct=rets,
            equity_curve=eq,
            as_of_date="2026-06-15",
            model_cutoff_date="2026-03-31",
            recent_trigger_rate=0.06,
            missing_feat_rate=0.02,
        )
        self.assertEqual(rep["level"], LEVEL_OK)
        self.assertTrue(rep["can_trade"])
        self.assertEqual(rep["size_mult"], 1.0)
        self.assertIn("【正常】", render_health_report(rep))

    def test_layer1_model_decay_halts_on_inverted_signal(self):
        bad = _make_candidates(60, 12, signal=-0.8)
        st = check_model_quality(bad)
        self.assertEqual(st["level"], LEVEL_HALT)
        self.assertLess(st["auc"], 0.50)

    def test_layer2_trade_streak_and_rolling_mean_halt(self):
        # 连续亏损 8 笔直接熔断，即使样本不足 20 笔也立即拦下
        st_streak = check_trade_pnl([3.0] + [-1.5] * 8)
        self.assertEqual(st_streak["level"], LEVEL_HALT)
        self.assertEqual(st_streak["streak"], 8)

        # 连续亏损 6 笔触发警戒（减半仓）
        st_warn = check_trade_pnl([3.0] + [-1.0] * 6)
        self.assertEqual(st_warn["level"], LEVEL_WARN)

        # 滚动 30 笔均值 -1.5% 触发停用
        st_mean = check_trade_pnl([-3.0, -3.0, 1.5] * 10)
        self.assertEqual(st_mean["level"], LEVEL_HALT)

    def test_layer3_drawdown_warn_and_halt(self):
        self.assertEqual(check_drawdown([1.0, 1.2, 1.00])["level"], LEVEL_WARN)   # -16.7%
        self.assertEqual(check_drawdown([1.0, 1.2, 0.90])["level"], LEVEL_HALT)   # -25.0%

    def test_layer4_stale_model_and_missing_data_halt(self):
        # 超 95 天警戒，超 125 天硬熔断
        self.assertEqual(check_freshness_and_drift("2026-07-10", "2026-03-31")["level"], LEVEL_WARN)
        self.assertEqual(check_freshness_and_drift("2026-08-15", "2026-03-31")["level"], LEVEL_HALT)
        # 特征缺失率 > 30% 硬熔断
        self.assertEqual(check_freshness_and_drift(missing_feat_rate=0.45)["level"], LEVEL_HALT)
        # 20 日触发率异常飙升 > 65% 硬熔断
        self.assertEqual(check_freshness_and_drift(recent_trigger_rate=0.72)["level"], LEVEL_HALT)

    def test_worst_layer_overrides_all_and_blocks_trading(self):
        cands = _make_candidates(60, 12, signal=1.0)
        rep = evaluate_model_health(
            recent_candidates=cands,
            settled_returns_pct=[2.0] * 25,
            equity_curve=[1.0, 1.1, 1.2],
            as_of_date="2026-09-01",
            model_cutoff_date="2026-03-31",  # 154 天过期！
        )
        self.assertEqual(rep["level"], LEVEL_HALT)
        self.assertFalse(rep["can_trade"])
        self.assertEqual(rep["size_mult"], 0.0)
        self.assertIn("【停用熔断】", render_health_report(rep))


if __name__ == "__main__":
    unittest.main()
