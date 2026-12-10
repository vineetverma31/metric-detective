"""Command line: build a workspace and run the test bench.

  python -m mdetect.cli build --dataset olist --src path/to/olist_csvs
  python -m mdetect.cli build --dataset sample
  python -m mdetect.cli bench --dataset olist --n 200
"""
import argparse
import json
import time
from pathlib import Path

from .datasets import load_olist, make_sample
from .pipeline import Workspace
from .semantic import Semantic

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "bench"])
    ap.add_argument("--dataset", default="olist", choices=["olist", "sample"])
    ap.add_argument("--src", default=str(ROOT / "data_raw" / "olist"))
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    out = ROOT / "data" / a.dataset
    if a.cmd == "build":
        df = load_olist(a.src) if a.dataset == "olist" else make_sample()
        sem = Semantic.load(ROOT / "semantic" / "orders.yml")
        t = time.time()
        ws = Workspace(df, sem).build()
        ws.save(out)
        print(f"built {a.dataset}: {len(df):,} rows, eval {ws.meta['eval_start']}..{ws.meta['eval_end']}, "
              f"models {ws.meta['chosen']} in {time.time() - t:.0f}s")
    else:
        from .bench import run_bench
        ws = Workspace.load(out)
        t = time.time()
        r = run_bench(ws, n=a.n, progress=lambda i, n: print(f"\r{i}/{n}", end="", flush=True))
        print()
        (out / "bench.json").write_text(json.dumps(r, indent=1, default=str))
        print(json.dumps({k: v for k, v in r["summary"].items() if k != "by_type"}, indent=1))
        for k, v in r["summary"]["by_type"].items():
            print(f"  {k:15s} {v}")
        print("alerts on untouched data:", r["false_alarms"], f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
