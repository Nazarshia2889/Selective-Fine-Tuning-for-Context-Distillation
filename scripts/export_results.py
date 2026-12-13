"""Download the saved results from the Modal volume and write the CSV tables behind every paper figure.

    python scripts/export_results.py            # download + write results/paper/*.csv
    python scripts/export_results.py --no-fetch # rebuild the CSVs from an existing download
    SFCD_VOLUME=my-vol python scripts/export_results.py   # a volume other than sfcd-vol
    SFCD_VOLUME=my-vol python scripts/export_results.py --lora-only   # only lora_runs.csv, from a volume
                                                                      # that holds just the LoRA stage

Kept contexts come from data/kept.json on the volume. Tables whose inputs don't exist yet (MATH,
cost benchmark, random, LoRA) are skipped, so this also works part-way through the experiment: after
phase 1 it writes phase1_runs.csv, which the random and cost_bench stages read.

Tables (one row per run unless noted):
  phase1_runs.csv   phase 1: individual weights at each share of weights and learning rate
  gran_runs.csv     phase 2: weights, rows and blocks at 4.2%, plus full fine-tuning
  math_general.csv  MATH accuracy of every math student (and the untrained model)
  cost_runs.csv     training time, peak memory and storage of every run
  loss_curves.csv   training loss per step (run_id, step, loss)
  cost_bench.csv    controlled timing/memory benchmark (one container per task, 3 repeats per setting)
  random_runs.csv   random selection of individual weights at top-gradient's picked learning rates
  lora_runs.csv     LoRA baseline (rank matched to a share's trainable-parameter count), every learning rate
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = ROOT / "outputs" / "remote"
OUT = ROOT / "results" / "paper"
VOLUME = os.environ.get("SFCD_VOLUME", "sfcd-vol")

TASKS = {"knowledge": "Knowledge", "arbitrary_labels": "Arbitrary labels", "math_methods": "Math (digit sum mod 9)"}
GRAN = {"weight": "Weights", "row": "Rows", "block": "Blocks", "full": "Full fine-tuning", "lora": "LoRA"}
KEPT = {"knowledge": [0, 1, 2], "arbitrary_labels": [0, 2, 3], "math_methods": [2]}  # the paper's; see kept()
MATH_N_VAL = 300  # sfcd/tasks/math_methods.py: n_val


def _read_json(path: Path | str):
    with open(path) as fh:
        return json.load(fh)


def kept() -> dict[str, list[int]]:
    """task -> kept context ids, from the downloaded data/kept.json (the paper's KEPT if not downloaded)."""
    p = REMOTE / "data" / "kept.json"
    if not p.exists():
        return KEPT
    k = _read_json(p)["kept"]
    return {t: k[t] for t in TASKS if t in k}


def _get(item: str, optional: bool) -> None:
    dest = REMOTE / item
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("fetching", item, "(optional)" if optional else "")
    subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", VOLUME, item, str(dest.parent)],
                   check=not optional, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL if optional else None)


def fetch(lora_only: bool = False) -> None:
    """modal volume get for everything the tables need (results JSONs, baselines, diagnostics). Items that
    later stages produce are optional: missing ones are skipped."""
    _get("data/kept.json", optional=False)
    k = kept()
    if lora_only:
        for it in ["results/lora"] + [f"data/{t}/c{c}/baselines.json" for t, cs in k.items() for c in cs]:
            _get(it, optional=False)
        for it in ("diagnostics/delta_norms_lora.json", "diagnostics/math_bench", "diagnostics/math_bench_students.json"):
            _get(it, optional=True)
        for t in k:  # LoRA in the controlled benchmark (stage cost_bench_lora)
            _get(f"diagnostics/cost_bench_{t}_lora.json", optional=True)
        return
    required = ["results/sparsity"]
    required += [f"data/{t}/c{c}/{f}" for t, cs in k.items() for c in cs for f in ("baselines.json", "context.json", "test.jsonl")]
    optional = ["results/granularity", "results/random", "results/lora", "diagnostics/math_bench",
                "diagnostics/math_bench_students.json", "diagnostics/delta_norms_sparsity.json",
                "diagnostics/delta_norms_granularity.json", "diagnostics/delta_norms_lora.json"]
    optional += [f"diagnostics/cost_bench_{t}{x}.json" for t in k for x in ("", "_80gb")]
    for it in required:
        _get(it, optional=False)
    for it in optional:
        _get(it, optional=True)


def _load(pattern: str) -> list[dict]:
    return [_read_json(f) for f in sorted(glob.glob(str(REMOTE / pattern), recursive=True))]


def _write(name: str, rows: list[dict]) -> None:
    if not rows:
        print(f"skipped {name} (no rows yet)")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def build(lora_only: bool = False) -> None:
    """lora_only: write lora_runs.csv and nothing else (the other tables are left untouched)."""
    K = kept()
    base = {(t, c): _read_json(REMOTE / f"data/{t}/c{c}/baselines.json") for t, cs in K.items() for c in cs}
    change = {}
    for f in ("delta_norms_sparsity.json", "delta_norms_granularity.json", "delta_norms_lora.json"):
        p = REMOTE / "diagnostics" / f
        if p.exists():
            change.update({r["run_id"]: r["l2"] for r in _read_json(p)})
    sp = REMOTE / "diagnostics/math_bench_students.json"  # MATH check; includes the untrained model ("base")
    math = {k: v["overall"] for k, v in _read_json(sp).items()} if sp.exists() else {}
    for f in glob.glob(str(REMOTE / "diagnostics/math_bench/**/*.json"), recursive=True):
        math[os.path.basename(f)[:-5]] = _read_json(f)["overall"]

    runs = []
    for stage in ("lora",) if lora_only else ("sparsity", "granularity", "random", "lora"):
        for r in _load(f"results/{stage}/**/*.json"):
            c = r["config"]
            if c["task"] not in K or c["context_id"] not in K[c["task"]]:
                continue  # earlier task versions
            runs.append((stage, r))

    p1, gran, cost, curves, rand, lora = [], [], [], [], [], []
    for stage, r in runs:
        c = r["config"]
        b = base[(c["task"], c["context_id"])]
        n_val = MATH_N_VAL if c["task"] == "math_methods" else c["base"]["data"]["n_val"]
        row = {
            "run_id": r["run_id"], "stage": stage, "task": TASKS[c["task"]], "context": c["context_id"],
            "granularity": GRAN[c["granularity"]], "fkey": round(r["frac_eligible_trained"] * 100, 4), "lr": c["lr"],
            "n_trained": r["n_trainable_params"],
            "student_val": r["student_val"], "student_test": r["student_test"],
            "icl_val": b["icl_val"], "icl_test": b["icl_test"], "zero_shot_test": b["zero_shot_test"],
            "trivial_test": b.get("trivial_test", 0.0), "n_val": n_val, "recovery": r["recovery_test"],
            "mmlu": r["mmlu"], "mmlu_base": r["mmlu_base"], "mmlu_drop": r["mmlu_forgetting"],
            "change_l2": change.get(r["run_id"], ""),
            "math_acc": math[r["run_id"]]["acc"] if r["run_id"] in math else "",
            "math_base": math["base"]["acc"] if c["task"] == "math_methods" and "base" in math else "",
        }
        if stage == "random":
            rand.append(row)
            continue  # kept out of the phase-1, phase-2 and cost tables
        if stage == "lora":  # fkey = share trained (matched to a sparse budget); frac_changed = share changed (100%)
            lora.append(row | {"lora_rank": r["lora_rank"], "target": c["budget_frac"] if c["budget_frac"] is not None
                               else f"{c['budget_blocks']} block", "frac_changed": r["frac_eligible_changed"],
                               "train_time_s": r["train_time_s"], "peak_mem_gb": r["peak_mem_gb"],
                               "storage_mb": r["delta_bytes"] / 1e6})
            continue
        if stage == "sparsity" and c["granularity"] == "weight":
            p1.append(row)
        if stage == "granularity" or (stage == "sparsity" and c.get("budget_blocks") == 1):
            gran.append(row)
        cost.append({k: row[k] for k in ("run_id", "task", "context", "granularity", "fkey", "lr", "n_trained")}
                    | {"train_time_s": r["train_time_s"], "train_steps": r["train_steps"], "peak_mem_gb": r["peak_mem_gb"],
                       "storage_mb": r["delta_bytes"] / 1e6, "answer_tokens": r.get("n_train_answer_tokens")})
        curves += [{"run_id": r["run_id"], "step": i, "loss": l} for i, l in enumerate(r.get("loss_curve") or [])]

    if lora_only:
        _write("lora_runs.csv", lora)
        _write("cost_bench_lora.csv", cost_bench(K, ("_lora",)))
        return
    m = [{"run_id": "", "model": "Untrained model", "granularity": "", "fkey": 0, "lr": "",
          "math_acc": math["base"]["acc"], "hit_limit": math["base"]["hit_limit"]}] if "base" in math else []
    for row in gran + p1 if m else []:
        if row["math_acc"] != "" and not any(x["run_id"] == row["run_id"] for x in m):
            m.append({"run_id": row["run_id"], "model": f"{row['granularity']} {row['fkey']:g}%", "granularity": row["granularity"],
                      "fkey": row["fkey"], "lr": row["lr"], "math_acc": row["math_acc"], "hit_limit": math[row["run_id"]]["hit_limit"]})
    _write("phase1_runs.csv", p1)
    _write("gran_runs.csv", gran)
    if m:
        _write("math_general.csv", m)
    _write("cost_runs.csv", cost)
    if rand:
        _write("random_runs.csv", rand)
    if lora:
        _write("lora_runs.csv", lora)
    _write("loss_curves.csv", curves)
    bench = cost_bench(K)
    if bench:
        _write("cost_bench.csv", bench)
    try:
        _write("inference_tokens.csv", inference_tokens(K))
    except ImportError as e:  # needs torch + transformers locally
        print(f"skipped inference_tokens.csv ({e})")


def cost_bench(k: dict, suffixes=("", "_80gb")) -> list[dict]:
    """Rows of diagnostics/cost_bench_<task><suffix>.json (sfcd/analysis/cost_bench.py); fkey = % of eligible
    weights. Suffixes: "" main benchmark, "_80gb" math re-measured on an 80 GB GPU, "_lora" the LoRA benchmark."""
    rows = []
    for t, suffix in [(t, sfx) for t in k for sfx in suffixes]:
        p = REMOTE / f"diagnostics/cost_bench_{t}{suffix}.json"
        if not p.exists():
            continue
        d = _read_json(p)
        for r in d["rows"]:
            method = (f"Full fine-tuning ({r['full_scope']})" if r["granularity"] == "full"
                      else f"LoRA ({r['label'].split()[-1]})" if r["granularity"] == "lora" else "Weights")
            rows.append({"task": TASKS[t], "method": method, "fkey": round(r["n_trained"] / r["n_eligible"] * 100, 4),
                         "lr": r["lr"], "repeat": r["repeat"], "n_trained": r["n_trained"], "oom": r["oom"],
                         "train_time_s": r.get("train_time_s", ""), "peak_mem_gb": r["peak_mem_gb"],
                         "peak_reserved_gb": r.get("peak_reserved_gb", ""),
                         "gpu": d["env"]["gpu"], "torch": d["env"]["torch"], "transformers": d["env"]["transformers"]})
    return rows


def val_curves(fetch_first: bool = True) -> None:
    """Validation-loss reruns (results/val_curve) -> val_curves.csv, one row per evaluation step, with the
    matching phase-1 run's test accuracy and MMLU next to the rerun's as a reproduction check."""
    if fetch_first:
        _get("results/val_curve", optional=False)
    orig = {r["run_id"]: r for r in _load("results/sparsity/**/*.json")}
    from sfcd.config import RunCfg

    rows = []
    for r in _load("results/val_curve/**/*.json"):
        c = r["config"]
        o = orig.get(RunCfg.model_validate({**c, "stage": "sparsity"}).run_id(), {})
        for step, vl in r["val_curve"]:
            tr = r["loss_curve"][max(0, step - 8):step]  # mean training loss over the 8 steps since the last val eval
            rows.append({"run_id": r["run_id"], "task": TASKS[c["task"]], "context": c["context_id"],
                         "fkey": round(r["frac_eligible_trained"] * 100, 4), "lr": c["lr"], "step": step,
                         "val_loss": vl, "train_loss": sum(tr) / len(tr) if tr else "",
                         "student_test": r["student_test"], "orig_student_test": o.get("student_test", ""),
                         "mmlu": r["mmlu"], "orig_mmlu": o.get("mmlu", ""),
                         "final_loss": r["final_loss"], "orig_final_loss": o.get("final_loss", "")})
    _write("val_curves.csv", rows)


def inference_tokens(k: dict) -> list[dict]:
    """Prompt length (tokens) per test query, with and without the context, using the real chat prompt."""
    from sfcd.config import load_base
    from sfcd.model import build_prompt, load_tokenizer
    from sfcd.tasks import get_task

    base = load_base(ROOT / "configs" / "base.yaml")
    tok = load_tokenizer(base.model.name)
    rows = []
    for t, cs in k.items():
        task = get_task(t)
        for c in cs:
            ctx = _read_json(REMOTE / f"data/{t}/c{c}/context.json")["text"]
            with open(REMOTE / f"data/{t}/c{c}/test.jsonl") as fh:
                for line in fh:
                    q = json.loads(line)["query"]
                    n = lambda text: len(tok(build_prompt(tok, task, text, q), add_special_tokens=False)["input_ids"])
                    rows.append({"task": TASKS[t], "context": c, "with_context": n(ctx), "without_context": n(None)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--lora-only", action="store_true", help="fetch and write only lora_runs.csv")
    ap.add_argument("--val-curves", action="store_true", help="fetch and write only val_curves.csv")
    a = ap.parse_args()
    if a.val_curves:
        val_curves(not a.no_fetch)
        sys.exit()
    if not a.no_fetch:
        fetch(a.lora_only)
    build(a.lora_only)
