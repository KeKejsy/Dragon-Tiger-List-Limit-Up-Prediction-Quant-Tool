"""Step 24: 训练并冻结 V2 冠军双轨异质集成模型包（2 槽 × 25% 稳健半仓版）。

输出：
    data/processed/v2_deploy_bundle.joblib   冻结模型 + 180日滚动校准分位分布 + Isotonic 校准器
    data/processed/v2_latest_signal.json     同步刷新最近交易日回放信号与四层健康报告
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.v2_engine import BUNDLE_PATH, run_0925_rescore, train_and_freeze_v2_bundle  # noqa: E402


def main() -> None:
    print("=== Step 24: 训练并冻结 V2 冠军双轨异质集成模型 ===", flush=True)
    bundle = train_and_freeze_v2_bundle(BUNDLE_PATH)
    print(f"冻结完成 -> {BUNDLE_PATH.name} | 版本 {bundle['version']} | "
          f"训练截止 {bundle['cutoff_date']} | 训练样本 {bundle['n_train']:,} | 耗时 {bundle['elapsed_sec']}s", flush=True)

    sig = run_0925_rescore(mode="replay", save_signal=True)
    print("\n--- 四层模型健康体检 ---")
    print(sig["health_text"])
    print(f"\n最近信号回放 ({sig['mode_label']}): 命中 {len(sig['picks'])} 只")
    for p in sig["picks"]:
        print(f"  #{p['rank']} {p['code']} {p['name']} | 09:25跳空 {p['t1_gap_pct']:+.2f}% | "
              f"建议限价 {p['limit_buy_price']} | 仓位 {p['slot_alloc_pct']}% | 分位 {p['q180_pct']}%")


if __name__ == "__main__":
    main()
