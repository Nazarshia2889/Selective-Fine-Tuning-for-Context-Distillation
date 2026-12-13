# LoRA checkpoints

The trained weight changes of all 56 LoRA baseline runs (Qwen3.5-0.8B), with each run's result file.
They come from the `lora` stage on the `sfcd-lora` Modal volume (`deltas/lora/`, `results/lora/`).

| File | What it is |
|---|---|
| `<run_id>.safetensors` | the run's weight change (19 MB at r = 7, 84 MB at r = 32) |
| `<run_id>.json` | the run's config and results (accuracy, MMLU, time, memory, rank) |
| `index.csv` | one row per run: task, context, budget, rank, learning rate, whether it is the picked learning rate, scores |
| `diagnostics/` | MATH checks of the math students (`math_bench/<run_id>.json`), change sizes (`delta_norms_lora.json`), and the LoRA time and memory benchmark (`cost_bench_<task>_lora.json`) |

The 14 runs with `picked_lr = True` in `index.csv` are the ones the paper reports: one learning rate per task
and budget (one-standard-error rule), on every context. The others are the rest of each learning-rate grid.

## Format

For every eligible linear layer (the `nn.Linear` layers in the 24 transformer blocks) there are two fp32
tensors:

- `<module>.lora_A`: shape (r, d_in)
- `<module>.lora_B`: shape (d_out, r), already multiplied by the LoRA scale (alpha / r = 2)

The change to that layer's weight is `lora_B @ lora_A`. The rank is 7 (1% budget) or 32 (4.2% budget), capped
per layer at min(r, d_in, d_out), so the 1024 → 16 linear-attention projections have rank 16 at the 4.2% budget.

## Loading

```python
from safetensors.torch import load_file
from sfcd.config import ModelCfg
from sfcd.model import load_model
from sfcd.pipeline import apply_saved_delta

model, tok = load_model(ModelCfg())           # Qwen/Qwen3.5-0.8B, fp32
apply_saved_delta(model, "lora", load_file("checkpoints/lora/<run_id>.safetensors"))
# model is now the student: W <- W + lora_B @ lora_A in every eligible linear layer
```

The student answers without the context. Use the task's system prompt and query format
(`sfcd/tasks/`, `sfcd.model.build_prompt` with `context_text=None`).
