"""Publish the paper's picked students (weight changes) to the Hugging Face Hub.

"Picked" = every run at the learning rate chosen by the one-SE rule (sfcd/analysis/select_rule.py):
  - phase 1, individual weights: each task x share (shared grid only), all contexts
  - phase 2: rows, blocks and full fine-tuning at 4.2%, all contexts
  - random selection: every run (each was trained at top-gradient's picked lr)
  - LoRA (1% and 4.2%): on the volume the LoRA runs used (SFCD_VOLUME=sfcd-lora, --stages lora)

    python scripts/upload_checkpoints.py                                  # write results/paper/checkpoints.csv
    modal run scripts/upload_checkpoints.py --repo <user>/<name>          # upload from the Modal volume
    SFCD_VOLUME=sfcd-lora modal run scripts/upload_checkpoints.py --repo <user>/<name> --stages lora

The upload runs on Modal next to the volume, so nothing large is downloaded locally. It needs a Modal
secret named "huggingface" with HF_TOKEN (a write token). Each file is deltas/<stage>/<run_id>.safetensors;
load one with sfcd.pipeline.apply_saved_delta (see the README).
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "paper"
MANIFEST = DATA / "checkpoints.csv"
COLS = ["run_id", "stage", "task", "context", "granularity", "share_pct", "lr", "student_test", "mmlu", "file"]


def _load(name: str) -> list[dict]:
    with open(DATA / name) as fh:
        return list(csv.DictReader(fh))


def picked_runs() -> list[dict]:
    sys.path.insert(0, str(ROOT))
    from sfcd.analysis.select_rule import grid_runs, picks

    out = []
    for _, s in picks(grid_runs(_load("phase1_runs.csv")), ("task", "fkey")).items():
        out += s["runs"]
    gran = [r for r in _load("gran_runs.csv") if r["stage"] == "granularity"]
    for _, s in picks(gran, ("task", "granularity")).items():
        out += s["runs"]
    out += _load("random_runs.csv")
    if (DATA / "lora_runs.csv").exists():
        for _, s in picks(_load("lora_runs.csv"), ("task", "target")).items():
            out += s["runs"]
    rows, seen = [], set()
    for r in out:
        if r["run_id"] in seen:
            continue
        seen.add(r["run_id"])
        rows.append({"run_id": r["run_id"], "stage": r["stage"], "task": r["task"], "context": r["context"],
                     "granularity": r["granularity"], "share_pct": r["fkey"], "lr": r["lr"],
                     "student_test": r["student_test"], "mmlu": r["mmlu"],
                     "file": f"deltas/{r['stage']}/{r['run_id']}.safetensors"})
    return sorted(rows, key=lambda r: (r["stage"], r["task"], r["granularity"], float(r["share_pct"]), r["context"]))


def write_manifest() -> list[dict]:
    rows = picked_runs()
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {MANIFEST} ({len(rows)} checkpoints)")
    return rows


if __name__ == "__main__":
    write_manifest()
else:
    import modal

    vol = modal.Volume.from_name(os.environ.get("SFCD_VOLUME", "sfcd-vol"))
    app = modal.App("sfcd-checkpoints",
                    image=modal.Image.debian_slim(python_version="3.11").uv_pip_install("huggingface_hub>=0.25"))

    @app.function(volumes={"/vol": vol}, timeout=6 * 3600, cpu=4, memory=8192,
                  secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])])
    def upload(repo: str, files: list[str], extra: dict[str, str]) -> str:
        from huggingface_hub import CommitOperationAdd, HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo, repo_type="model", exist_ok=True)
        missing = [f for f in files if not Path("/vol", f).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} checkpoints not on the volume, e.g. {missing[:3]}")
        done = set(api.list_repo_files(repo, repo_type="model"))  # resume: skip files already uploaded
        api.create_commit(repo, repo_type="model", commit_message="Model card and checkpoint list",
                          operations=[CommitOperationAdd(name, text.encode()) for name, text in extra.items()])
        todo = sorted((f for f in files if f not in done), key=lambda f: Path("/vol", f).stat().st_size)  # small first
        for i in range(0, len(todo), 10):  # small commits so files appear as they upload
            batch = todo[i:i + 10]
            api.create_commit(repo, repo_type="model", commit_message=f"Checkpoints {i + 1}-{i + len(batch)}",
                              operations=[CommitOperationAdd(f, str(Path("/vol", f))) for f in batch])
            print(f"uploaded {i + len(batch)}/{len(todo)}", flush=True)
        return f"https://huggingface.co/{repo}"

    @app.local_entrypoint()
    def main(repo: str, stages: str = "sparsity,granularity,random", dry_run: bool = False):
        rows = [r for r in write_manifest() if r["stage"] in stages.split(",")]
        print(f"{len(rows)} checkpoints from stages {stages}")
        if dry_run:
            return
        extra = {"checkpoints.csv": MANIFEST.read_text(), "README.md": MODEL_CARD.format(repo=repo)}
        print("uploaded:", upload.remote(repo, [r["file"] for r in rows], extra))


MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
tags: [context-distillation, sparse-fine-tuning]
---
# Selective fine-tuning for context distillation: picked students

Weight changes of the students in "Selective Fine-Tuning for Context Distillation"
(code: https://github.com/Nazarshia2889/Selective-Fine-Tuning-for-Context-Distillation), each at the
learning rate chosen by the paper's one-standard-error rule, stored as deltas/<stage>/<run_id>.safetensors:
the change to Qwen/Qwen3.5-0.8B for weight, row and LoRA students (indices and values, or the LoRA factors),
and the trained values of the selected tensors for block and full fine-tuning students; `checkpoints.csv` lists the task, context, granularity,
share, learning rate and scores of each run.

Load one with the repository's code:

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sfcd.config import ModelCfg
from sfcd.model import load_model
from sfcd.pipeline import apply_saved_delta

model, tok = load_model(ModelCfg())                     # Qwen/Qwen3.5-0.8B
path = hf_hub_download("{repo}", "deltas/<stage>/<run_id>.safetensors")
apply_saved_delta(model, "<granularity>", load_file(path))  # weight | row | block | full | lora
```
"""
