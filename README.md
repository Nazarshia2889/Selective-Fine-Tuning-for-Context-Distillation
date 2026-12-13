# Selective Fine-Tuning for Context Distillation

Context distillation moves what a model knows *with* a context in its prompt into its weights, so it can
answer *without* the context. The teacher is the model with the context in its prompt. The student is the
same model, without the context, fine-tuned on the teacher's answers.

This repository asks how few weights that needs. We train only a small share of the weights of
**Qwen3.5-0.8B** and measure two things: how much of the teacher's accuracy the student recovers, and how
much general ability it loses ("forgetting", measured on MMLU and MATH).

- **Eligible weights:** the 497.6M weights of the `nn.Linear` layers in the 24 transformer blocks
  (embeddings, norms and `lm_head` are never trained).
- **Selection:** "top-gradient" picks the weights with the largest accumulated gradient on the
  distillation data, as individual weights, whole rows or whole blocks.
- **Tasks** (`sfcd/tasks/`), with the contexts kept by the teacher filter:

  | Task | Context | Kept contexts |
  |---|---|---|
  | `knowledge` | 10 fictional people with 5 facts each | 3 |
  | `arbitrary_labels` | topic classification with classes renamed to unrelated words | 3 |
  | `math_methods` | a method for computing a digit sum mod 9 | 1 |

  `arbitrary_labels` builds its examples from AG News (`fancyzhx/ag_news`, context 0) and DBpedia
  (`fancyzhx/dbpedia_14`, contexts 2 and 3) on Hugging Face. The exact contexts and prompts are listed in
  [`paper/TASKS.md`](paper/TASKS.md).

## The experiment

| Part | What it measures | Runs |
|---|---|---|
| Phase 1: sparsity | individual weights, 0.0001% to 4.2% of eligible weights, 4 learning rates per share | 168 (+10 pilot) |
| Phase 2: granularity | weights vs rows vs blocks at 4.2%, plus full fine-tuning | 77 |
| Random selection | random weights at each share, at top-gradient's picked learning rate | 42 |
| LoRA baseline | LoRA with its rank matched to the trainable-parameter count of 4.2% and 1% | 56 |
| Cost benchmark | training time and peak GPU memory, 3 repeats, one container per task | 3 containers |
| General MATH check | MATH accuracy of every math student and of the untrained model | — |

A learning rate is picked for each task and setting by a one-standard-error rule with a teacher cap,
using validation accuracy only (`sfcd/analysis/select_rule.py`).

## Repository layout

```
configs/base.yaml        model, data, training, eval settings shared by every run
configs/sweep.yaml       which runs each stage launches (shares, learning-rate grids, LoRA budgets)
sfcd/                    the library: tasks, selection, sparse/LoRA training, evaluation, pipeline stages
modal_app.py             launcher: every stage runs on Modal GPUs; artifacts live on a Modal Volume
scripts/export_results.py   downloads results from the volume and writes results/paper/*.csv
scripts/make_figures.py     builds paper/figures/*.pdf and paper/tables/*.tex from those CSVs
results/paper/           the paper's result tables (committed)
tests/                   offline tests on a tiny random model
```

## Setup

You need Python 3.10+, a [Modal](https://modal.com) account (all GPU work runs there) and, optionally,
a [Weights & Biases](https://wandb.ai) account.

```bash
pip install -e ".[modal,dev,paper]"
modal setup                                          # authenticate the Modal CLI
modal secret create wandb WANDB_API_KEY=<your key>   # training logs to W&B
```

If you don't use W&B, still create the secret (any value). Then add `--overrides wandb.mode=disabled`
to every training stage. Note that this changes the run ids; see [Reproducibility](#reproducibility).

Launching stages only needs `modal`, `pydantic` and `pyyaml` locally. The tests and the
inference-token table need `torch` and `transformers` locally as well.

The Modal image pins `torch==2.9.1` and `transformers==5.24.0`, the versions every paper run used.

## Reproduce the figures from the saved results (no GPU)

```bash
PYTHONPATH=. python scripts/make_figures.py   # results/paper/*.csv -> paper/figures/*.pdf, paper/tables/*.tex
```

## Re-run the whole experiment

Every command runs from the repository root. Each stage is `modal run modal_app.py --stage <name>`.

Settings come from environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `SFCD_VOLUME` | `sfcd-vol` | Modal Volume holding data, results and diagnostics (created if missing) |
| `SFCD_GPU` | `A100-40GB` | GPU type |
| `SFCD_MAX_CONTAINERS` | `20` | maximum parallel containers |

Useful flags for training stages:

- `--dry-run` lists the runs a stage would launch, without launching them.
- `--limit N` launches only the first N runs. Do this with `--limit 1` before every large stage.
- `--spawn`, used with `modal run --detach`, submits all runs and returns, so your machine can sleep.
- Some stages always submit their work and return (`delta_norms*`, `cost_bench`, the MATH checks). Run
  these with `modal run --detach`. Without it the app stops as soon as the command returns and the
  submitted work is cancelled.
- `--force` re-runs finished runs. Without it, a stage skips every run that already has a result, so an
  interrupted or partly failed stage can simply be launched again.
- `--tasks a,b` restricts a stage to some tasks.

Check progress at any time:

```bash
modal run modal_app.py --stage progress   # finished runs per stage
```

### 1. Prepare data, teacher answers, baselines and gradient scores

```bash
modal run modal_app.py --stage prep
```

This builds every candidate context (seed 0) and generates the teacher's answers. It then keeps the
contexts where the teacher beats the no-context model by at least 20 points on validation
(`data/kept.json`). Finally it scores the untrained model on MMLU and computes the gradient scores
used for top-gradient selection. The paper kept `knowledge` 0, 1, 2; `arbitrary_labels` 0, 2, 3; and
`math_methods` 2.

`prep` runs while your terminal stays connected. Every later stage reads `data/kept.json`.

`prep` runs the five steps in order; each can also be run on its own (`--stage data`, `teacher`, `filter`,
`mmlu`, `score`). `--stage rebaseline` recomputes the no-context and teacher baselines of the kept contexts,
needed only if you change the Python environment after `prep`.

### 2. Phase 1: sparsity

```bash
modal run modal_app.py --stage pilot --tasks knowledge                # 12 runs
modal run --detach modal_app.py --stage sparsity --spawn              # 168 runs
```

The pilot (knowledge, context 0, a wide learning-rate grid at 0.01% and 2%) chose the phase-1 learning-rate
grids. Its two runs that fall inside the phase-1 grid are reused, not repeated; its 10 other runs are kept in
`phase1_runs.csv` and count toward the all-runs analyses (Fig. 2), but the per-share figures and tables use
only the grid every context ran (`grid_runs` in `make_figures.py`).

### 3. Phase 2: granularity and full fine-tuning

```bash
modal run --detach modal_app.py --stage granularity --spawn                 # 77 runs
SFCD_GPU=A100-80GB modal run modal_app.py --stage full_grid --tasks math_methods
```

Full fine-tuning on the math task runs out of memory on a 40 GB GPU (long answers). Those 3 runs fail
in the `granularity` stage. Run them again on an 80 GB GPU with the second command.

This is the only training setting that needs the 80 GB GPU.

### 4. Change sizes and the first export

```bash
modal run --detach modal_app.py --stage delta_norms               # size of each phase-1 weight change
modal run --detach modal_app.py --stage delta_norms_granularity
python scripts/export_results.py                         # -> results/paper/*.csv
```

The export skips tables whose inputs don't exist yet. At this point it writes `phase1_runs.csv`,
`gran_runs.csv`, `cost_runs.csv` and `loss_curves.csv`. The next step needs `phase1_runs.csv`.

### 5. Random selection, LoRA and the cost benchmark

`random` and `cost_bench` read the picked learning rates from your `results/paper/phase1_runs.csv`.
`lora` only needs `configs/sweep.yaml`.

Run them only after phase 1 has finished and been exported, as in the paper.

```bash
modal run --detach modal_app.py --stage random --spawn   # 42 runs
modal run --detach modal_app.py --stage lora --spawn     # 56 runs
modal run --detach modal_app.py --stage cost_bench       # 3 containers, one per task
modal run --detach modal_app.py --stage cost_bench_lora  # LoRA 1% and 4.2%, after the LoRA runs (picked lrs)
modal run --detach modal_app.py --stage delta_norms_lora # after the LoRA runs finish
```

For LoRA, the rank is computed from the layer shapes so that the trainable-parameter count matches the
budget. Each layer's rank is capped at min(r, d_in, d_out), with alpha = 2r. For Qwen3.5-0.8B that gives
r = 32 (4.23%) and r = 7 (0.95%). Each budget uses the learning-rate grid phase 1 used at that share.

### 6. General MATH check of the math students

Run this after step 4 (it needs the exported run ids). The first command checks the untrained model
and every phase-1 math student, in one container. The second checks the phase-2 math students, one
container each.

```bash
P1=$(python -c "import csv; print(','.join(r['run_id'] for r in csv.DictReader(open('results/paper/phase1_runs.csv')) if r['task'].startswith('Math')))")
G=$(python -c "import csv; print(','.join(r['run_id'] for r in csv.DictReader(open('results/paper/gran_runs.csv')) if r['task'].startswith('Math') and r['stage'] == 'granularity'))")
modal run --detach modal_app.py --stage math_bench_students --run-ids "$P1"
modal run --detach modal_app.py --stage math_bench_each_granularity --run-ids "$G"
```

After the LoRA runs (step 5), check the LoRA math students the same way, on the volume they ran on:

```bash
L=$(python -c "import csv; print(','.join(r['run_id'] for r in csv.DictReader(open('results/paper/lora_runs.csv')) if r['task'].startswith('Math')))")
modal run --detach modal_app.py --stage math_bench_each_lora --run-ids "$L"
```

Full fine-tuning on math was MATH-checked only at its picked learning rate (1e-6), so its other two runs
have no MATH score in `gran_runs.csv`; every other math student has one.

### 7. Final export and figures

```bash
python scripts/export_results.py
PYTHONPATH=. python scripts/make_figures.py
```

LoRA results go to `results/paper/lora_runs.csv` (plotted in `f2`, `f3`, `f4` and `f6`). If the LoRA stage ran on a separate volume, export it on its own:
`SFCD_VOLUME=<volume> python scripts/export_results.py --lora-only` writes only `lora_runs.csv`.

### 8. Analyses in the appendix

```bash
# Validation-loss curves (Fig. 9): reruns the 1% and 4.2% phase-1 runs at their picked lr, logging the val loss
modal run --detach modal_app.py --stage val_curve --spawn          # 14 runs; teacher val answers first
PYTHONPATH=. python scripts/export_results.py --val-curves         # -> results/paper/val_curves.csv

# Math memory on an 80 GB GPU (starred rows of Table 5, Appendix F)
SFCD_GPU=A100-80GB modal run --detach modal_app.py --stage cost_bench_math80

# MMLU letter vs option-text scoring (Appendix D)
modal run --detach modal_app.py --stage mmlu_check --spawn

# MATH: untrained model, and greedy vs sampled decoding (supports greedy decoding, §3.6 and Table 2)
modal run --detach modal_app.py --stage math_bench
modal run --detach modal_app.py --stage decoding_check

# How the math task was chosen: teacher with vs without context for each candidate problem type
modal run --detach modal_app.py --stage probe_math_methods
```

By default `mmlu_check` scores six students from an early version of the protocol (`MMLU_CHECK_RUNS` in
`modal_app.py`), which only exist on the paper's volume. On your own volume, pass `--run-ids` with any of
your students; each run is found in whichever stage produced it.

## Where each figure and table comes from

`scripts/make_figures.py` builds all of them from the committed CSVs in `results/paper/`.

| Paper | File | Function | CSVs | Stages behind the CSVs |
|---|---|---|---|---|
| Fig. 1 (accuracy vs share) | `f3_accuracy_by_share.pdf` | `fig_recovery` | phase1, gran, lora | sparsity, pilot, granularity, lora |
| Fig. 2 (lr, change size, forgetting) | `f2_lr_change_forgetting.pdf` | `fig_lr_change_forgetting` | phase1, lora | + delta_norms, delta_norms_lora |
| Fig. 3 (MMLU and MATH) | `f4_forgetting_by_share.pdf` | `fig_forgetting` | phase1, math_general, gran, lora | + math_bench* |
| Fig. 4, Table 5 (efficiency, Appendix F) | `f5_efficiency.pdf`, `t3_efficiency.tex` | `fig_efficiency`, `table_efficiency` | cost_bench, cost_bench_lora, inference_tokens | cost_bench, cost_bench_lora, cost_bench_math80 |
| Fig. 5 (granularity) | `f6_granularity.pdf` | `fig_granularity` | gran, lora | granularity, lora, math_bench_each_* |
| Fig. 6 (random vs top-gradient) | `f9_random_vs_topgradient.pdf` | `fig_random` | phase1, random | random |
| Figs. 7–8 (every lr, Appendix B) | `f7_every_lr_*.pdf` | `fig_boxplots` | phase1 | sparsity |
| Fig. 9 (training and val loss, Appendix C) | `f8_training_loss.pdf` | `fig_loss` | loss_curves, val_curves | sparsity, val_curve |
| Table 1 (tasks) | `t1_tasks.tex` | `table_tasks` | phase1 | prep |
| Table 4 (picked runs, Appendix B) | `t_picked_runs.tex` | `table_picked` | phase1 | sparsity |

`inference_tokens.csv` is computed locally from the contexts (needs `torch` and `transformers`).
`cost_runs.csv` (time, memory and storage of
every run) is not plotted but is the source of the per-run storage sizes quoted in the text.

## Reproducibility

- **Run ids:** a run id is a hash of the run's full configuration. With the default configs your run
  ids match the paper's (the `run_id` column in `results/paper/*.csv`). Any `--overrides` changes them.
- **Determinism:** data generation is seeded. Teacher generation and GPU training are not guaranteed to
  be bit-for-bit deterministic, so expect small differences (an occasional changed answer), not
  identical numbers.
- **Kept contexts:** if your teacher filter keeps different contexts than the paper's, every stage and
  the export follow your `data/kept.json`.
- **Compute:** a training run takes about a minute on an A100-40GB. The paper trained 367 models.
- **Trained students (checkpoints):** the picked students of every other method (individual weights, rows,
  blocks, full fine-tuning and random selection, each at its chosen learning rate; listed in
  `results/paper/checkpoints.csv`) are on Hugging Face at https://huggingface.co/arshian/sfcd-checkpoints,
  uploaded with `scripts/upload_checkpoints.py`. All 56 LoRA students are in
  [`lora_checkpoints/`](lora_checkpoints/README.md) (with each run's result file and an index). Each file is
  a run's saved change; apply it to Qwen3.5-0.8B with `sfcd.pipeline.apply_saved_delta` (the model card
  shows how). The figures need only the committed CSVs.
- **LoRA results volume:** the paper's LoRA runs were made on a separate volume (`sfcd-lora`, a copy of the
  kept contexts and baselines). Its results, deltas and MATH checks live there, so export it with
  `SFCD_VOLUME=sfcd-lora python scripts/export_results.py --lora-only`.

## Tests

```bash
pytest                          # offline tests on a tiny random-init model
python scripts/run_local.py     # end-to-end smoke run of the pipeline on CPU, no Modal
```
