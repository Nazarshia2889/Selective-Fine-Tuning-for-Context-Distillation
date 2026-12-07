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
The `inference_tokens.csv` step needs torch locally. The other CSVs don't.

## Next: LoRA baseline (agreed design, not built)
- Match the **trainable-parameter count**, not the share of weights changed. Put LoRA on all eligible linears (standard placement).
- Rank for a target share: `r ≈ share × 497.6M / Σ_linears(d_in + d_out)`. Compute it exactly from the layer shapes.
  - Rough mapping: r=1 ≈ 0.15%, r≈8 ≈ 1%, r≈30 ≈ 4.2%.
  - LoRA cannot reach 0.0001–0.01%.
- Ranks: about 4.2% (joins the granularity comparison) and about 1%. Optionally r=1.
- Each rank gets its own 4-lr grid (about 1e-4–1e-3), picked by the same rule, on all 7 contexts. 2 ranks = 56 runs, about $8.
- Implementation: a small LoRA wrapper next to `RowDeltaLinear` / `WeightDeltaLinear` in `sfcd/sparse/params.py`. Merge it into the base weights for eval. No peft needed.
- Report "share of weights changed" too. Merged LoRA changes 100% of the weights it touches, which tests whether forgetting depends on how many weights are touched or on the size of the change (ties to Biderman et al. 2024).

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
