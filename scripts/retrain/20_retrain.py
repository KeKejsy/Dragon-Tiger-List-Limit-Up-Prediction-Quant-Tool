"""Step 20（重训入口）: 一条命令跑完 10 -> 03 -> 05 -> 16，并把结果归档。

为什么需要这个脚本
    重训不是「跑一遍 16」：
        raw/minute 变了    -> 重算封板特征（10）
        features 变了      -> 重建特征表（03）
        特征表变了         -> 重建数据集（05）
        数据集变了         -> 重新训练 + 重新校准（16）
    少跑一步，训出来的模型就用的是半新半旧的数据，而且不会报错。

    更要紧的是：16 每次都直接覆盖 data/processed/forecast_oos.parquet。
    跑第二遍，第一遍的结果就没了，没法对比，也没法回滚。
    所以每次重训都在 data/retrain_runs/<时间戳>/ 留一份完整快照。

用法
    ./.venv/Scripts/python.exe scripts/retrain/20_retrain.py --tag 补齐分钟线后
    ./.venv/Scripts/python.exe scripts/retrain/20_retrain.py --skip-build      # 只重训
    ./.venv/Scripts/python.exe scripts/retrain/20_retrain.py --with-pending    # 顺带出最新预测

产物
    data/retrain_runs/<YYYYMMDD_HHMM>_<tag>/
        forecast_oos.parquet     这一次的样本外预测
        forecast_report.txt      16 的完整报告
        metrics.json             关键指标（逐年 AUC / TopK / 校准 / 买点 / 极端日）
        run.json                 参数、git 版本、各表 md5 与行数
        console.log              全过程输出
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
RUNS = ROOT / "data" / "retrain_runs"
DATA = PROC / "dataset_v1.parquet"
OOS = PROC / "forecast_oos.parquet"
REPORT = PROC / "forecast_report.txt"


def md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_step(name: str, cmd: list[str], log_file) -> None:
    line = f"\n{'='*70}\n[{time.strftime('%H:%M:%S')}] {name}\n  " + " ".join(cmd) + "\n"
    print(line, flush=True)
    log_file.write(line)
    log_file.flush()
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
    log_file.write(tail)
    log_file.flush()
    print(tail[-2500:], flush=True)
    print(f"[{name}] 完成，{time.time()-t0:.1f}s，退出码 {p.returncode}", flush=True)
    if p.returncode != 0:
        raise SystemExit(f"{name} 失败，退出码 {p.returncode}，详见 console.log")


def metrics(oos: pd.DataFrame) -> dict:
    """把验收要看的东西一次算全。"""
    out: dict = {}
    o = oos.copy()
    o["上榜日"] = pd.to_datetime(o["上榜日"])
    o = o[o["y_limit"].notna()]

    nc = o[o["in_core_pool"] == 0]
    co = o[o["in_core_pool"] == 1]

    def _cal(d, name):
        return {int(y): {
            "n": int(len(g)),
            "pred": round(float(g["p_limit"].mean()), 4),
            "actual": round(float(g["y_limit"].mean()), 4),
            "ratio": round(float(g["p_limit"].mean() / g["y_limit"].mean()), 3)
            if g["y_limit"].mean() > 0 else None,
        } for y, g in d.groupby(d["上榜日"].dt.year)}

    out["非核心池校准"] = _cal(nc, "nc")
    out["核心池校准"] = _cal(co, "co")

    out["TopK"] = {}
    for k in (1, 3, 5, 10):
        rows = []
        for _, g in o.groupby("上榜日"):
            t = g.nlargest(k, "s_5pct")
            rows.append(t)
        t = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        if len(t):
            out["TopK"][k] = {"n": int(len(t)),
                              "limit": round(float(t["y_limit"].mean()), 4),
                              "p5": round(float(t["y_5pct"].mean()), 4),
                              "ret": round(float(t["ret_t1"].mean()), 3)}

    # 买点候选：P>=60% 且预期开盘<=0，剔除极端日非核心池
    s = o[(o["p_limit_cal"] >= 0.60) & (o["pred_gap"] <= 0)]
    s = s[~((s["extreme"] == 1) & (s["in_core_pool"] == 0))]
    out["买点候选"] = {
        "n": int(len(s)),
        "n_core": int((s["in_core_pool"] == 1).sum()),
        "n_noncore": int((s["in_core_pool"] == 0).sum()),
        "limit": round(float(s["y_limit"].mean()), 4) if len(s) else None,
        "ret": round(float(s["ret_t1"].mean()), 3) if len(s) else None,
        "n_2026": int((s["上榜日"].dt.year == 2026).sum()),
    }

    out["非核心池分位"] = {q: round(float(nc["p_limit"].quantile(q)), 4)
                        for q in (0.5, 0.9, 0.95, 0.99, 0.999)}
    out["非核心池P60以上"] = int((nc["p_limit"] >= 0.60).sum())
    out["极端日天数"] = int(o[o["extreme"] == 1]["上榜日"].nunique())
    out["总行数"] = int(len(o))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="给这次重训起个名字")
    ap.add_argument("--skip-build", action="store_true", help="跳过 10/03/05，只重训")
    ap.add_argument("--with-pending", action="store_true", help="顺带输出最新一天的预测")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M")
    tag = args.tag.strip().replace(" ", "_") or "retrain"
    run_dir = RUNS / f"{stamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "console.log"

    py = sys.executable
    t_all = time.time()

    with log_path.open("w", encoding="utf-8") as lf:
        if not args.skip_build:
            run_step("10 封板特征", [py, "scripts/10_build_seal_features.py"], lf)
            run_step("03 特征表", [py, "scripts/03_build_features.py"], lf)
            run_step("05 数据集", [py, "scripts/05_build_dataset.py"], lf)
        cmd16 = [py, "scripts/16_daily_forecast.py"]
        if not args.with_pending:
            cmd16.append("--no-pending")
        run_step("16 重训 + 回测", cmd16, lf)

        # ---- 归档 ----
        shutil.copy2(OOS, run_dir / "forecast_oos.parquet")
        shutil.copy2(REPORT, run_dir / "forecast_report.txt")
        shutil.copy2(PROC / "seal_features.parquet", run_dir / "seal_features.parquet")

        df = pd.read_parquet(DATA)
        m = metrics(pd.read_parquet(run_dir / "forecast_oos.parquet"))

        try:
            gh = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, timeout=5).stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                   cwd=ROOT, capture_output=True, text=True,
                                   timeout=5).stdout.strip()
        except Exception:
            gh, dirty = "unknown", ""

        run = {
            "tag": tag,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git": gh + ("+dirty" if dirty else ""),
            "args": vars(args),
            "dataset": {"rows": int(len(df)), "cols": int(df.shape[1]),
                        "md5": md5(DATA),
                        "s_n_bars_missing_noncore": int(
                            df[df["in_core_pool"] == 0]["s_n_bars"].isna().sum())},
            "oos": {"rows": int(len(pd.read_parquet(OOS))), "md5": md5(OOS)},
            "elapsed_min": round((time.time() - t_all) / 60, 1),
        }
        (run_dir / "run.json").write_text(
            json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "metrics.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

        summary = [
            "",
            "=" * 70,
            f"重训完成  {run['time']}  [{tag}]",
            f"产物目录  {run_dir}",
            f"数据集    {run['dataset']['rows']:,} 行 x {run['dataset']['cols']} 列 | "
            f"非核心池缺分钟线 {run['dataset']['s_n_bars_missing_noncore']}",
            f"git       {run['git']}",
            "",
            "非核心池校准（预测均值 / 实际 / 倍数）：",
        ]
        for y, v in m["非核心池校准"].items():
            summary.append(f"  {y}: {v['pred']*100:.1f}% / {v['actual']*100:.1f}% / {v['ratio']}")
        summary += [
            f"非核心池 P>=60% 只数: {m['非核心池P60以上']}",
            f"买点候选: {m['买点候选']['n']} 笔（2026 年 {m['买点候选']['n_2026']} 笔）",
            f"极端日: {m['极端日天数']} 天",
            "=" * 70,
        ]
        text = "\n".join(summary)
        lf.write(text + "\n")
        print(text, flush=True)


if __name__ == "__main__":
    main()
