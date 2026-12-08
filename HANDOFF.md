# Handoff: selective fine-tuning for context distillation

Qwen3.5-0.8B. Distill a context into the weights by training a small share of the 497.6M "eligible" weights
(nn.Linear in the 24 blocks). Runs on Modal (`modal_app.py`, volume `sfcd-vol`, A100-40GB).
Paper (NeurIPS style) lives in Overleaf. `paper/main.tex` here is a snapshot and may be behind.

## Done
- **Phase 1, sparsity.** Top-gradient individual weights, 0.0001%–4.2%, 4 lrs per share, 7 contexts.
  The lr is picked by the one-standard-error rule with a teacher cap (`sfcd/analysis/select_rule.py`).
- **Phase 2, granularity at 4.2%.** Weights vs rows vs blocks.
- **Cost benchmark** (`modal_app.py --stage cost_bench`).
  - 4.2% uses about half the memory of full fine-tuning.
  - Training time is not lower: it is about 1 min for every setting.
- **Random selection, cheap version** (`--stage random`, 42 runs; results in `results/paper/random_runs.csv`, figure `f9`).
  - Each share uses top-gradient's picked lr.
  - Random learns almost nothing at ≤0.01% and catches up at about 1%.
  - Random usually keeps MMLU at or above the untrained score.
  - Open caveat: random was not given its own lr grid. The fully tuned version is 168 runs, about $22.
- **Full fine-tuning baseline** (`--stage full_grid`).
  - lr grid {1e-6, 3e-6, 1e-5}, picked by the same rule. Math needs `SFCD_GPU=A100-80GB`.
  - Added to `f3`, `f4` and `f6` (diamond marker / white bar).
  - Full fine-tuning matches 4.2% on accuracy and does not forget at its picked lr. On math, MATH stays at the untrained 0.42, while the selective runs score about 0.35.

## Regenerate
```
python scripts/export_results.py      # pulls from the Modal volume -> results/paper/*.csv
PYTHONPATH=. python scripts/make_figures.py   # -> paper/figures/*.pdf, paper/tables/*.tex
```
The `inference_tokens.csv` step needs torch locally (it is skipped without it). The other CSVs don't.
`export_results.py` reads the volume from `SFCD_VOLUME` and the kept contexts from `data/kept.json`, and skips tables
whose inputs don't exist yet. `README.md` has the full re-run procedure, with `TODO (Arshia)` notes still to fill in.

## Done: LoRA baseline (`--stage lora`, branch `lora-baseline`)
- **Design.** `LoRALinear` in `sfcd/sparse/params.py` on every eligible linear, alpha = 2r (scale 2), no dropout,
  merged into the base weights for eval. No peft.
  - Matched on **trainable-parameter count**: the rank is solved at run time from the layer shapes, so that
    Σ min(r, d_in, d_out)·(d_in + d_out) is closest to the budget. Each layer's rank is capped at min(r, d_in, d_out).
  - 1 block (4.2%) → r = 32 (4.23%; the 36 linear-attention 1024→16 projections get rank 16). 1% → r = 7 (0.95%).
  - Each budget uses its phase-1 lr band (4.2%: 1e-5…3e-4; 1%: 3e-5…1e-3), picked by the same one-SE rule.
    7 contexts × 2 budgets × 4 lrs = 56 runs.
  - Results also record `frac_eligible_changed` (100% for LoRA and full fine-tuning).
- **Results** (`results/paper/lora_runs.csv`, at the picked lr, mean over contexts):

  | Task (teacher) | LoRA 1% | Weights 1% | LoRA 4.2% | Weights 4.2% | Full FT |
  |---|---|---|---|---|---|
  | Knowledge (0.990) | 0.993 | 0.977 | 0.997 | 0.998 | 0.988 |
  | Arbitrary labels (0.482) | 0.487 | 0.485 | 0.507 | 0.493 | 0.512 |
  | Math (0.792) | 0.778 | 0.858 | 0.840 | 0.820 | 0.822 |

  - LoRA matches sparse weights on Knowledge and Arbitrary labels. It is lower on math at 1% (one context).
  - **Forgetting.** MMLU drop ≤ 0.01 at every picked lr, like full fine-tuning (blocks: 0.056–0.081).
    MATH (175 problems, ±3.7 pts): LoRA 4.2% 0.440, LoRA 1% 0.406, untrained 0.417, full FT 0.417, sparse weights 0.354.
  - **Change size.** At the same lr, LoRA's L2 change is about the same as sparse weights', but forgetting differs:
    Knowledge 1% at lr 3e-4 changes by 4.7 (LoRA) vs 4.2 (weights), with MMLU −4.1 vs +4.3 pts.
    This suggests the spread of the change matters more than its size (Biderman et al. 2024). It is one comparison so far.
  - LoRA's MATH drops sharply at higher lrs (0.22–0.29 at the top of each grid). The picked lrs are the lowest in each grid.
- **Where the data is.** The runs were made in Yash's Modal workspace, volume `sfcd-lora` (a copy of the 7 kept
  contexts and baselines from `sfcd-vol`). `results/lora/`, `deltas/lora/`, `diagnostics/delta_norms_lora.json` and
  `diagnostics/math_bench/<run_id>.json` are only there, not on `sfcd-vol`.
  Re-export with `SFCD_VOLUME=sfcd-lora python scripts/export_results.py --lora-only`.
- **In the paper figures.** LoRA is in `f2` (panel c), `f3`, `f4` (triangles) and `f6` (hatched bar). `f10`/`f11` are
  standalone versions, not used in the paper. r = 1 (0.14%) was skipped.

## Environment
- The Modal image now pins `transformers==5.24.0`, the version of every paper run. A fresh build without the pin
  resolved a newer release that calls the HF kernels hub on every `model.train()`/`eval()` switch and crashed
  generation with 429 rate limits. Other packages are still unpinned and update on a rebuild (numerically harmless).
- Stages that spawn and return (`delta_norms*`, `cost_bench`, the MATH checks) need `modal run --detach`.
  Without it the app stops and the spawned work is cancelled.

## Other open ideas
- **Harder generalisation test for Knowledge Retrieval.** Add reverse lookups and two-fact questions to the test split only. The current test reuses the trained facts with new wording.
- **Real speedups.** The sparse weight-gradient ceiling is about 1.5×, because activation gradients still flow through every layer. `WeightDeltaLinear` builds a dense weight gradient, so it gives no compute saving today.
  - Options: restrict selection to the top layers so backprop stops early, or use a side network.

## Working style (from the author)
- Discuss designs and give costs before coding or launching.
- Keep answers concise.
- Plain conference-style plots.
- The author writes the paper prose.
- Commit or push only when asked.
