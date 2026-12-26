"""量化主控后端（交易日历、持久化审计日志、调度配置）、增量席位抓取与 V2 增量因果结算单元测试。"""
from datetime import date, datetime, time as dtime
from pathlib import Path
import importlib
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from src.dashboard.notify import (
    build_signal_bark_message,
    mask_bark_url,
    normalize_bark_url,
    notify_signal_via_bark,
    send_bark_batch,
)
from src.dashboard.store import (
    append_log,
    get_market_phase,
    is_cn_trading_day,
    load_config,
    next_trading_datetime,
    read_logs,
    save_config,
)
from src.models.v2_engine import (
    BASE_SLOT_PCT,
    COST,
    MAX_SLOTS,
    MAX_TOTAL_PCT,
    _causal_q180_and_iso,
    build_t1_and_causal_settlement,
    load_combined_oos_tracking,
    round_cent,
)

seats_script = importlib.import_module("01b_fetch_lhb_seats")


class TestDashboardStore(unittest.TestCase):
    def test_trading_day_and_holidays(self):
        self.assertFalse(is_cn_trading_day(date(2026, 12, 26)))  # Saturday
        self.assertFalse(is_cn_trading_day(date(2026, 12, 27)))  # Sunday
        self.assertFalse(is_cn_trading_day(date(2026, 10, 1)))   # National Day holiday
        self.assertTrue(is_cn_trading_day(date(2026, 12, 24)))   # Thursday trading day

    def test_next_trading_datetime_skips_weekend(self):
        fri_after = datetime(2026, 12, 25, 10, 0, 0)  # Friday after 09:25
        nxt = next_trading_datetime(fri_after, dtime(9, 25, 5))
        self.assertEqual(nxt, datetime(2026, 12, 28, 9, 25, 5))  # Monday

    def test_market_phase_golden_window(self):
        p = get_market_phase(datetime(2026, 12, 24, 9, 26, 0))
        self.assertEqual(p["phase"], "09:25 黄金执行窗")
        self.assertEqual(p["phase_tone"], "alert")

    def test_persistent_logs_and_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "logs.jsonl"
            cfg_p = Path(td) / "cfg.json"

            append_log("INFO", "AUTO", "自动触发", "测试明细1", path=log_p)
            append_log("ALERT", "HEALTH", "熔断触发", "连亏8笔", path=log_p)
            all_logs = read_logs(limit=10, path=log_p)
            self.assertEqual(len(all_logs), 2)
            self.assertEqual(all_logs[0]["level"], "ALERT")  # newest first
            alerts = read_logs(limit=10, level="ALERT", path=log_p)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["category"], "HEALTH")

            cfg = load_config(path=cfg_p)
            self.assertTrue(cfg["auto_0925_enabled"])
            cfg["auto_0925_enabled"] = False
            save_config(cfg, path=cfg_p)
            self.assertFalse(load_config(path=cfg_p)["auto_0925_enabled"])


class TestIncrementalSeatFetch(unittest.TestCase):
    def test_normalize_drops_future_leak_and_non_main_board(self):
        raw_rows = [
            {
                "SECURITY_CODE": "600519",
                "TRADE_DATE": "2026-12-24 00:00:00",
                "OPERATEDEPT_CODE": "1001",
                "OPERATEDEPT_NAME": "机构专用",
                "EXPLANATION": "涨幅偏离7%",
                "BUY": 1000000.0,
                "SELL": 0.0,
                "NET": 1000000.0,
                "TOTAL_BUYRIO": 5.2,
                "TOTAL_SELLRIO": 0.0,
                "RISE_PROBABILITY_3DAY": 88.8,  # 未来静态快照列，必须被丢弃
            },
            {
                "SECURITY_CODE": "300750",  # 创业板，必须剔除
                "TRADE_DATE": "2026-12-24 00:00:00",
                "OPERATEDEPT_CODE": "1002",
                "OPERATEDEPT_NAME": "测试营业部",
                "EXPLANATION": "涨幅偏离",
                "BUY": 500000.0,
                "SELL": 0.0,
                "NET": 500000.0,
                "TOTAL_BUYRIO": 2.0,
                "TOTAL_SELLRIO": 0.0,
            },
        ]
        df = seats_script.normalize_seat_rows(raw_rows, side="buy")
        self.assertEqual(len(df), 1)
        self.assertEqual(df["代码"].iloc[0], "600519")
        self.assertEqual(df["上榜日"].iloc[0], "2026-12-24")
        self.assertNotIn("RISE_PROBABILITY_3DAY", df.columns)

    def test_merge_incremental_replaces_overlap_dates_idempotently(self):
        old = pd.DataFrame([
            {"代码": "600001", "上榜日": "2026-12-22", "side": "buy", "席位代码": "A", "营业部名称": "旧席位",
             "上榜原因": "涨幅", "买入额": 10.0, "卖出额": 0.0, "净额": 10.0, "买入占总成交比": 1.0, "卖出占总成交比": 0.0},
            {"代码": "600002", "上榜日": "2026-12-23", "side": "buy", "席位代码": "B", "营业部名称": "待修订",
             "上榜原因": "涨幅", "买入额": 20.0, "卖出额": 0.0, "净额": 20.0, "买入占总成交比": 2.0, "卖出占总成交比": 0.0},
        ])
        inc = pd.DataFrame([
            {"代码": "600002", "上榜日": "2026-12-23", "side": "buy", "席位代码": "B", "营业部名称": "修订后",
             "上榜原因": "涨幅", "买入额": 25.0, "卖出额": 0.0, "净额": 25.0, "买入占总成交比": 2.5, "卖出占总成交比": 0.0},
            {"代码": "600003", "上榜日": "2026-12-24", "side": "buy", "席位代码": "C", "营业部名称": "新增日",
             "上榜原因": "涨幅", "买入额": 30.0, "卖出额": 0.0, "净额": 30.0, "买入占总成交比": 3.0, "卖出占总成交比": 0.0},
        ])
        merged = seats_script.merge_incremental_seats(old, inc)
        self.assertEqual(len(merged), 3)
        self.assertEqual(list(merged["上榜日"]), ["2026-12-22", "2026-12-23", "2026-12-24"])
        self.assertEqual(merged.loc[merged["上榜日"] == "2026-12-23", "营业部名称"].iloc[0], "修订后")
        # 幂等重跑一次行数不变
        merged2 = seats_script.merge_incremental_seats(merged, inc)
        self.assertEqual(len(merged2), 3)


class TestV2EngineConstantsAndTracking(unittest.TestCase):
    def test_2slot_25pct_sizing_and_decimal_rounding(self):
        self.assertEqual(MAX_SLOTS, 2)
        self.assertEqual(BASE_SLOT_PCT, 25.0)
        self.assertEqual(MAX_TOTAL_PCT, 50.0)
        # 必须使用 ROUND_HALF_UP（8.345 -> 8.35，而非银行家舍入 8.34）
        self.assertEqual(round_cent(8.345), 8.35)

    def test_causal_settlement_normal_zt_carry_and_unsettled_guard(self):
        with tempfile.TemporaryDirectory() as td:
            daily_dir = Path(td)
            # 构造 5 个连续交易日（2026-12-18 ~ 2026-12-24）：
            # 12-18: T日（普通日），T+1(12-21) 低开未涨停，T+2(12-22) 按 vw10_2=10.50 卖出
            # 12-21: T日，T+1(12-22) 涨停收盘(11.00)，T+2(12-23) 涨停收盘(12.10) -> 延至 T+3(12-24) 开盘 12.50 卖出
            # 12-22: T日，T+1(12-23) 涨停收盘(12.10)，T+2(12-24=最新日) 再次涨停(13.31) -> 需等 T+3，必须标为未结算！
            # 12-23: T日，T+1(12-24=最新日) 低开(-3%)，T+2 尚未发生 -> 必须保留用于打分且标为未结算！
            dates = pd.to_datetime(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"])
            daily = pd.DataFrame({
                "date": dates,
                "preclose": [10.00, 10.00, 10.00, 11.00, 12.10],
                "open":     [10.00,  9.70, 10.20, 11.10, 12.50],
                "high":     [10.20, 10.10, 11.00, 12.10, 13.31],
                "low":      [ 9.80,  9.60, 10.10, 11.00, 12.40],
                "close":    [10.00, 10.00, 11.00, 12.10, 13.31],
            })
            daily.to_parquet(daily_dir / "600999.parquet", index=False)

            mexec = pd.DataFrame({
                "date": dates,
                "px_0930_open":  [10.00,  9.70, 10.20, 11.10, 12.50],
                "px_0935_close": [10.00,  9.80, 10.40, 11.30, 12.80],
                "px_1000_vwap":  [10.00,  9.85, 10.50, 11.50, 12.90],
            }).set_index("date")

            st = build_t1_and_causal_settlement(
                ["600999"],
                raw_daily_dir=daily_dir,
                mexec_by_code={"600999": mexec},
                allow_unsettled=True,
                max_mkt_date=pd.Timestamp("2026-12-24"),
            ).set_index("上榜日")

            # 12-18: 普通 T+2 早盘均价卖（vw10_2 = 10.50 / 9.70）
            r18 = st.loc[pd.Timestamp("2026-12-18")]
            self.assertTrue(bool(r18["is_settled"]))
            self.assertEqual(r18["exit_date_trail"], pd.Timestamp("2026-12-22"))
            self.assertAlmostEqual(r18["net_p30_trail"], ((10.50 / 9.70) * (1.0 - COST) - 1.0) * 100.0, places=4)

            # 12-21: T+1(12-22) 封板 + T+2(12-23) 封板 -> T+3(12-24) 开盘 12.50 卖出
            r21 = st.loc[pd.Timestamp("2026-12-21")]
            self.assertTrue(bool(r21["is_settled"]))
            self.assertEqual(r21["exit_date_trail"], pd.Timestamp("2026-12-24"))
            self.assertAlmostEqual(r21["net_p30_trail"], ((12.50 / 10.20) * (1.0 - COST) - 1.0) * 100.0, places=4)

            # 12-22: T+1(12-23) 封板 + T+2(12-24=最新日) 封板，等待 12-25 T+3 开盘 -> 必须未结算
            r22 = st.loc[pd.Timestamp("2026-12-22")]
            self.assertFalse(bool(r22["is_settled"]))
            self.assertTrue(pd.isna(r22["net_p30_trail"]))
            self.assertTrue(pd.isna(r22["exit_date_trail"]))

            # 12-23: T+1(12-24) 已开盘，T+2 未到 -> 保留行与 t1_gap，且未结算
            r23 = st.loc[pd.Timestamp("2026-12-23")]
            self.assertFalse(bool(r23["is_settled"]))
            self.assertTrue(pd.isna(r23["net_p30_trail"]))
            self.assertAlmostEqual(r23["o1"], 12.50, places=4)

    def test_causal_q180_never_leaks_future_or_unsettled_rows(self):
        hist = pd.DataFrame({
            "上榜日": pd.to_datetime(["2026-11-01"] * 220 + ["2026-12-03"] * 50 + ["2026-12-05"] * 50),
            "exit_date_trail": pd.to_datetime(["2026-11-03"] * 220 + ["2026-12-06"] * 50 + ["2026-12-08"] * 50),
            "s_master": list(np.linspace(-1.0, 1.0, 220)) + [99.0] * 50 + [99.0] * 50,
            "net_p30_trail": [1.5] * 320,
        })
        # 评估 2026-12-04 时：12-03 虽然上榜日 < 12-04，但 exit_date_trail=12-06 未结算，12-05 更在未来，
        # 两者极高分 (99.0) 都必须被严格排除！因此 s_master=1.0 的分位必须仍是 1.0（100%）。
        q, _ = _causal_q180_and_iso(hist, pd.Timestamp("2026-12-04"), np.array([1.0]))
        self.assertAlmostEqual(float(q[0]), 1.0, places=4)

    def test_load_combined_preserves_lab29_and_appends_live(self):
        with tempfile.TemporaryDirectory() as td:
            oos_p = Path(td) / "lab29.parquet"
            trk_p = Path(td) / "live.parquet"
            pd.DataFrame({
                "代码": ["600001"], "上榜日": pd.to_datetime(["2026-11-30"]),
                "buy_date": pd.to_datetime(["2026-12-01"]), "exit_date_trail": pd.to_datetime(["2026-12-02"]),
                "quarter": ["2026Q4"], "net_p30_trail": [2.0], "s_master": [0.5],
            }).to_parquet(oos_p, index=False)
            pd.DataFrame({
                "代码": ["600001", "600002"],
                "上榜日": pd.to_datetime(["2026-11-30", "2026-12-01"]),
                "buy_date": pd.to_datetime(["2026-12-01", "2026-12-02"]),
                "exit_date_trail": pd.to_datetime(["2026-12-02", "2026-12-03"]),
                "quarter": ["LIVE", "LIVE"],
                "net_p30_trail": [-99.0, 3.0],
                "s_master": [-99.0, 0.8],
                "is_settled": [True, True],
            }).to_parquet(trk_p, index=False)

            comb = load_combined_oos_tracking(oos_fp=oos_p, track_fp=trk_p)
            self.assertEqual(len(comb), 2)
            # 11-30 必须保留 lab29 基准值（2.0），不被 live 覆盖
            self.assertAlmostEqual(float(comb.loc[comb["上榜日"] == "2026-11-30", "net_p30_trail"].iloc[0]), 2.0)
            # 12-01 顺利拼接
            self.assertAlmostEqual(float(comb.loc[comb["上榜日"] == "2026-12-01", "net_p30_trail"].iloc[0]), 3.0)


class TestBarkNotifications(unittest.TestCase):
    def test_url_normalization_and_masking(self):
        self.assertEqual(
            normalize_bark_url("  HTTPS://api.day.app/FAKE_DEVICE_KEY_987654/  "),
            "https://api.day.app/FAKE_DEVICE_KEY_987654",
        )
        self.assertEqual(
            mask_bark_url("https://api.day.app/FAKE_DEVICE_KEY_987654"),
            "https://api.day.app/FAKE...7654",
        )
        with self.assertRaises(ValueError):
            normalize_bark_url("https://api.day.app/")
        with self.assertRaises(ValueError):
            normalize_bark_url("ftp://api.day.app/abc")

    def test_build_message_respects_only_on_picks_and_halt(self):
        cfg_only = {"bark_enabled": True, "bark_only_on_picks": True, "bark_on_halt": True, "bark_level": "timeSensitive"}
        empty_res = {"target_day": "2026-12-28", "health": {"can_trade": True, "level": "正常"}, "picks": [], "n_candidates_scored": 20}
        self.assertIsNone(build_signal_bark_message(empty_res, cfg_only))

        # 命中下单建议时生成包含限价与仓位的清晰正文
        pick_res = {
            "target_day": "2026-12-28",
            "health": {"can_trade": True, "level": "正常"},
            "picks": [{
                "rank": 1, "code": "600001", "name": "示例股份",
                "limit_buy_price": 12.34, "slot_alloc_pct": 25.0,
                "t1_gap_pct": -3.21, "q180_pct": 97.5,
            }],
        }
        built = build_signal_bark_message(pick_res, cfg_only)
        self.assertIsNotNone(built)
        title, body, level = built
        self.assertIn("命中 1 只", title)
        self.assertIn("600001", body)
        self.assertIn("12.34", body)
        self.assertEqual(level, "timeSensitive")

        # 四层熔断时即使 picks 为空也发送禁买强告警
        halt_res = {"target_day": "2026-12-28", "health": {"can_trade": False, "level": "停用", "reasons": ["L2 连亏 8 笔"]}, "picks": []}
        h_built = build_signal_bark_message(halt_res, cfg_only)
        self.assertIsNotNone(h_built)
        self.assertIn("熔断禁买", h_built[0])

    @patch("src.dashboard.notify.requests.post")
    def test_multi_device_batch_and_config_persistence(self, mock_post):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"code": 200, "message": "success"}
        mock_post.return_value = resp

        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "cfg.json"
            cfg = load_config(path=cfg_p)
            cfg["notifications"]["bark_endpoints"] = [
                {"id": "d1", "name": "iPhone", "url": "https://api.day.app/TESTKEY_ALPHA_1111", "enabled": True},
                {"id": "d2", "name": "iPad", "url": "https://api.day.app/TESTKEY_BETA_2222", "enabled": True},
                {"id": "d3", "name": "OffDev", "url": "https://api.day.app/TESTKEY_OFF_3333", "enabled": False},
            ]
            save_config(cfg, path=cfg_p)
            reloaded = load_config(path=cfg_p)
            self.assertEqual(len(reloaded["notifications"]["bark_endpoints"]), 3)

            pick_res = {
                "target_day": "2026-12-28",
                "health": {"can_trade": True, "level": "正常"},
                "picks": [{"rank": 1, "code": "600001", "name": "示例", "limit_buy_price": 10.0, "slot_alloc_pct": 25.0, "t1_gap_pct": -2.5, "q180_pct": 96.0}],
            }
            out = notify_signal_via_bark(pick_res, reloaded)
            self.assertFalse(out["skipped"])
            self.assertEqual(out["sent"], 2)
            self.assertEqual(out["failed"], 0)
            self.assertEqual(mock_post.call_count, 2)


if __name__ == "__main__":
    unittest.main()
