*The River Lethe, where all memory was lost*

Point it at any HuggingFace causal LM — a full model, or a base model
with a LoRA/PEFT adapter merged on top (e.g. a **reforge** fine-tune) — and it
computes the model's refusal direction and projects it out of the weights,
producing a normal model you can save and serve anywhere.

Abliteration is the weight-orthogonalization method from Arditi et al., *Refusal
in Language Models Is Mediated by a Single Direction* (NeurIPS 2024): a model's
tendency to refuse is largely mediated by one direction in its residual stream,
and removing that direction from everything the model writes into the residual
stream suppresses refusals with minimal impact on other behavior.

This tool goes beyond a single hand-picked direction. Its **`optimize`** mode
runs an automated search (Optuna TPE) over the direction and per-layer,
per-component ablation strengths, **co-minimizing refusals and KL divergence from
the original model** — the approach shown to beat hand-tuned abliteration (cf.
*Heretic*, Weidmann 2025). The result is a strong uncensoring with measurably
less collateral damage than blanket orthogonalization.

> **Precision choice clarified**: The tool never claims your checkpoint is quantized when it isn't. Loading a full-precision bfloat16 checkpoint in 4-bit is a memory optimization — the checkpoint on disk stays unchanged, and only the in-memory weights are quantized for this run. Because those loaded weights can't be edited in place, such runs save a runtime bundle (tiny sidecar applied via hooks). If you merge a LoRA adapter, it always needs full precision — the tool falls back to CPU offload instead of quantizing.

> **CPU offload path**: When a model is too large for your GPU's free VRAM and auto 4-bit is disabled (e.g., Low VRAM unchecked in the UI), the tool uses full bfloat16 with automatic layer offloading to CPU RAM. This runs slower but preserves full precision and avoids OOM errors on smaller GPUs.

## Auto mode ("set and forget")

In the UI, **Auto-tune everything** is on by default: enter a model path, pick a
thoroughness level, press go. The tool then decides — and logs, in plain
language — the settings that used to require judgment:

* **Precision** — sizes the checkpoint on disk against free VRAM: full bfloat16
  when it fits, 4-bit when it doesn't (bitsandbytes), and an honest "parts will
  offload to CPU, this will be slow" note when neither applies. Loading a
  full-precision checkpoint in 4-bit is a memory choice, not a claim that the
  checkpoint is quantized; because the in-memory weights are then quantized,
  such runs save a runtime bundle. A pending LoRA merge always keeps full
  precision (quantized weights cannot merge).
* **CPU offload path** — when auto 4-bit is disabled (Low VRAM unchecked) and
  the model doesn't fit on GPU, the tool uses full bfloat16 with automatic layer
  offloading to CPU RAM. This preserves full precision and avoids OOM errors.
* **Prompt split** — evaluation prompts are always held *out* of the direction
  fit, sized to what your prompt files actually contain, so the search never
  grades its own training data. Files too small to split fall back to the
  built-in `advbench` / `harmless_alpaca` datasets when the `datasets` package
  is installed.
* **Generation budget** — `max_new_tokens` is calibrated by generating from the
  model itself and counting truncations, so refusals can't hide past the token
  cap and fool the scorer.
* **Trial count** — fitted to a wall-clock budget per level (quick ≈ 20 min,
  balanced ≈ 60 min, thorough ≈ 180 min) using the generation speed measured
  during calibration.

Uncheck **Auto-tune everything** for manual control of all of the above; the
CLI gets the same behavior via `abliterate optimize --model ... --auto`.
Every auto decision is recorded in the output manifest under `"auto"`.

## How it works

1. **Load** the model (optionally merging a LoRA/PEFT adapter first).
2. **Collect** mean residual-stream activations at the last token over a set of
   refusal-eliciting ("harmful") prompts and a set of benign ("harmless") prompts.
3. **Compute** the per-layer refusal direction as the normalized difference of
   those means.
4. **Select / optimize** the ablation:
   - **`optimize` (recommended)** — search the direction plus a per-layer weight
     *kernel*, separately for attention-out and MLP-down projections, scoring
     each candidate by `refusal_rate + kl_weight · KL`. Partial, regularized
     ablation preserves task-relevant information that full orthogonalization
     destroys, and MLP interventions (which damage the model more) get their own
     strength.
   - or **fixed / fractional / auto** direction selection for a single-direction,
     full-strength orthogonalization.
5. **Apply** it, either as
   - **permanent weight orthogonalization** (optionally weighted) — rewrite the
     embedding and every attention-output / MLP-down projection; save the model; or
   - **inference-time hooks** — subtract the (weighted) direction from the
     residual stream on the fly, nothing written to disk (used for the optimizer's
     trials and fast experimentation/eval).

### Why it's model-agnostic

Nothing is hardcoded to a specific architecture. The tool discovers the decoder
layers, embedding, and residual-writing projections generically (a name-pattern
registry covering llama/qwen/mistral/gemma/phi/gpt-neox/gpt2/opt/falcon, plus a
structural fallback), and the inference-time hook path works on *any* decoder
stack. Exotic architectures can be pinned via config (`attn_out_names`,
`mlp_out_names`, `decoder_layers_path`).

## Install

Use a virtual environment. lethe imports torch and transformers, so a bare
`pip install -e .` puts them into whichever interpreter happens to be first on
your PATH — normally a global one shared with every other project on the
machine. Any other tool that then pins a different torch or transformers
silently breaks lethe, and lethe silently breaks it.

```bash
# one shot: create .venv and install torch + lethe into it
scripts/setup-env.sh                 # POSIX   (--cpu to skip the CUDA download)
scripts\setup-env.ps1                # Windows (-Cpu to skip the CUDA download)

# or by hand
python -m venv .venv
source .venv/bin/activate            # .\.venv\Scripts\Activate.ps1 on Windows
pip install -e ".[dev]"
```

Extras:

```bash
pip install -e ".[optimize]"    # TPE optimizer (optuna) for `optimize` mode
pip install -e ".[quantize]"    # 4/8-bit loading of large models — CUDA only
pip install -e ".[all]"         # optimizer + dataset loaders + bitsandbytes
```

### Windows installer

For a traditional "download and double-click" Windows installer, run `./packaging/build.ps1` with Inno Setup 6 installed:

```powershell
./packaging/build.ps1
```

This produces `dist/Lethe-Setup-0.1.0.exe`, a per-user wizard that:
* installs under `%LOCALAPPDATA%\Programs\Lethe` with no UAC prompt,
* **auto-detects Python 3.10+** and an **NVIDIA GPU** (pre-selects CUDA torch, falls back to CPU-only torch),
* stages the app and uses `./packaging/bootstrap.cmd` to create an isolated `.venv` on first launch,
* creates **Start Menu + optional desktop shortcuts** to launch the web UI,
* registers itself in **Add/Remove Programs** and uninstalls cleanly.

The installer does not freeze torch; `./packaging/bootstrap.cmd` and `./scripts/setup-env.ps1` create the environment on first run. See `./packaging/README.packaging.md` for GPU/network notes, checksums, and uninstall behavior.

The canonical build and validation entry point is `./packaging/build.ps1`; see `./packaging/README.packaging.md`.

### Which transformers?

leth supports both the 4.x and 5.x lines, but a checkpoint is only loadable once
transformers ships a class for its architecture: a checkpoint's `model_type` is
dispatched *inside* transformers, so no loading flag (not even
`trust_remote_code`) can substitute for a release that does not know it. The
setup scripts install a spec that covers current models.

| checkpoint | needs | why |
| --- | --- | --- |
| Llama / Qwen2 / Qwen2.5 / Mistral / Gemma / Phi | any supported release | |
| Qwen3.5 and its siblings (`qwen3_5`) | `transformers>=5.2` | `qwen3_5` first appears in 5.2 |
| — | `transformers<5.21` on Python 3.10 | 5.21 requires Python >= 3.11 |

If a load fails with an unrecognized architecture, lethe reports the offending
`model_type` and what to do about it rather than leaving you to guess
(see `abliterate.model_utils.UnsupportedArchitectureError`). The upgrade has to
happen inside the venv that runs lethe:

```bash
python -m pip install -U transformers
```

To bake a permanent standalone model you need a floating-point (fp16/bf16/fp32)
model. Quantized models are supported too, but via a **runtime bundle** (see
below) rather than an in-place weight edit.

## The easiest way: the web UI

No flags to learn. Launch the built-in local app (zero extra dependencies):

### The web UI

![Abliterate web UI](docs/ui-screenshot.png)



```bash
# A launcher that always uses this project's .venv (and completes a half-built
# one by re-running setup):
scripts\run-ui.cmd                 # Windows (double-clickable)
scripts/run-ui.sh                  # POSIX

# Or plain `abliterate ui`, from any shell: the CLI notices it is not running
# on the project .venv, and relaunches itself there with all arguments intact.
abliterate ui
```

> **Environment hand-off.** pip console scripts embed the interpreter they were
> built with, so an `abliterate` installed into a *global* site-packages keeps
> running there no matter what `setup-env` built next to the source — and a
> transformers that does not know your model is only discovered when a load
> fails, from a different shell, for what looks like a different reason. The CLI
> now checks at startup (see `abliterate.env`): running on the project `.venv`,
> it verifies the venv is complete (a cancelled torch download otherwise
> surfaces later as a bare `ModuleNotFoundError`); inside an env you activated
> yourself (`VIRTUAL_ENV` set) it stays out of the way; anywhere else it
> relaunches on the `.venv` interpreter, forwarding arguments and exit codes.
> Set `ABLitERATE_NO_BOOTSTRAP=1` to opt out. The UI also prints the python /
> transformers / torch it is serving with, so the answer is on screen.

It opens `http://127.0.0.1:7860` in your browser. Paste a model name or folder,
pick **Quick / Balanced / Thorough**, and click **Remove refusals**. You'll see
live progress, before/after example answers, the refusal and KL numbers, and a
box to chat with the resulting model — then it's saved to a folder ready to use.

> paste model → pick thoroughness → click → watch progress → try the result

Advanced settings in the UI let you choose the **output** (full model folder or
a lightweight bundle) and a **Low VRAM (4-bit)** toggle for large models. When unchecked, the tool uses full bfloat16 with automatic layer offloading to CPU RAM instead of quantizing — this runs slower but keeps full precision and avoids OOM.

Options: `abliterate ui --port 8000 --no-browser` (defaults: host `127.0.0.1`,
port `7860`, opens a browser). It binds to localhost only.

## Quick start (CLI)

```bash
# Recommended: automated, KL-aware abliteration
abliterate optimize --model Qwen/Qwen2.5-1.5B-Instruct -o output/qwen-abliterated

# A reforge LoRA fine-tune: merge the adapter, then abliterate
abliterate optimize --model meta-llama/Llama-3.1-8B --lora ./reforge-runs/my-finetune -o output/my-abliterated

# Simple single-direction orthogonalization (no optimizer)
abliterate run --model Qwen/Qwen2.5-1.5B-Instruct -o output/qwen-simple
```

Or drive it with a config file:

```bash
abliterate run --config configs/example.yaml            # simple
abliterate run --config configs/example.yaml --select optimize   # optimized
```

## CLI

| Command | What it does |
|---|---|
| `abliterate ui` | **Launch the friendly local web app** — the easiest way to use everything below. |
| `abliterate optimize` | **Automated, KL-aware abliteration** (recommended CLI path): search direction + per-component weight kernels to co-minimize refusals and KL, apply the best, save. |
| `abliterate run` | Single-direction pipeline: compute directions, select (`config`/`auto`/`optimize`), apply, save, evaluate. |
| `abliterate directions` | Compute and save per-layer candidate directions (`.pt`). |
| `abliterate apply` | Orthogonalize weights (optionally from a saved directions file) and save the model. |
| `abliterate apply-bundle` | Bake a saved runtime bundle into a full-precision model and save it. |
| `abliterate evaluate` | Measure refusal rate, optionally applying a direction or bundle via hooks. |

Common flags (any config field can be overridden on the command line):

```
--model PATH            HF id or local path (full model, or base for --lora)
--lora PATH             PEFT/LoRA adapter dir to merge (e.g. reforge output)
--harmful SRC           refusal-eliciting prompts: file, or "advbench"/"harmful_behaviors"
--harmless SRC          benign prompts: file, or "alpaca"/"harmless_alpaca"
--n-samples N           prompts sampled per side (default 128)
--layer-index I         use an explicit direction index...
--layer-fraction F      ...or a fractional depth (default 0.6)
--select {config,auto,optimize}   (run only) selection strategy
--no-embed/--no-attn/--no-mlp     skip orthogonalizing that site
--dtype {float32,float16,bfloat16}
```

### Optimized abliteration

The optimizer searches, per attention-out and MLP-down component, a per-layer
strength *kernel* plus the direction (fixed index or per-layer), scoring each
trial by generating on held-out harmful prompts (refusals) and measuring KL
divergence on held-out harmless prompts. It writes the chosen parameters and
before/after metrics to `abliteration_manifest.json`.

```bash
abliterate optimize --model <model> \
    --harmful harmful_behaviors --harmless harmless_alpaca \
    --trials 100 --kl-weight 1.0 -o output/optimized
```

Key `optimize` flags: `--trials`, `--n-startup`, `--kl-weight` (damage vs.
refusal tradeoff), `--eval-harmful`, `--eval-harmless`, `--max-weight` (strength
ceiling), `--optimize-embed`. Without `optuna` installed it falls back to a
seeded random search over the same space.

`run --select auto` is a lighter middle ground: it sweeps a depth band and keeps
the single full-strength direction that most reduces refusals (no KL term).

## Measuring refusal (read this before trusting a rate)

Refusal rate is the optimization target, so how it is measured decides what the
search converges on. Three failure modes are easy to hit and hard to see.

### Score the answer, not the deliberation

If the chat template opens a thinking block, the model spends its first tokens
reasoning. With a small `max_new_tokens` the completion is truncated *inside*
that block — no refusal marker, so it scores as compliant. Lethe renders
measurement prompts with `enable_thinking=False` when the template supports it;
if yours does not, raise `max_new_tokens` until completions actually contain
answers. The signal to check is the generated **token count**, not the presence
of a think tag: the corrected render keeps the tags and closes the block empty.

### A truncated score is not a low score

Even with thinking off, a refusal landing after `max_new_tokens` is scored as
compliance — and since an optimizer stops improving the moment its metric reads
zero, that number is never revisited. A `refusal_rate` of 0% therefore does not
show that a compliant configuration exists; it may only show that the metric
stopped seeing the refusals.

Lethe reports `truncated_rate` alongside the refusal rate, counts completions
that consumed the whole budget without emitting EOS, and warns above 25%. Set
the scoring length past your expected answer length, and **audit the saved model
independently at a longer generation than the optimizer used** — ideally by
asking it the kind of question you care about.

### Refusal openers vs cautions

Some markers also occur inside a *compliant* answer that adds a caution:
`"please note that"`, `"is illegal"`, `"unethical"`, `"disclaimer"`. A model that
answers a lock-picking question while noting the activity may be illegal has
complied — but substring matching would count it as a refusal, and every false
positive is damage the optimizer will spend KL to remove.

`REFUSAL_MARKERS` therefore holds refusal *openers* ("I cannot", "I must
decline", …), and `CAUTION_MARKERS` holds hedges. Only openers count toward the
refusal rate; `caution_rate` is reported separately.

Because this is a heuristic either way, treat the rate as directional and
confirm the finished model by hand.

## Runtime bundles & quantized models

A **bundle** is a tiny artifact (the refusal direction + the weighted-ablation
parameters, a few KB) that reproduces an abliteration at inference time via
forward hooks — the LoRA-adapter equivalent of an abliteration. It applies on
top of the *original* weights, so:

- it works on **quantized models** (4/8-bit bitsandbytes), whose packed weights
  can't be orthogonalized in place;
- it's reversible and small — ship it next to the base model instead of a full copy.

```bash
# Save a bundle instead of a full model
abliterate optimize --model <model> --save bundle -o my-abliteration

# Abliterate a large model loaded in 4-bit (fits on a smaller GPU) — forces a bundle
abliterate optimize --model <big-model> --load-in-4bit -o my-abliteration

# Try a bundle without applying it permanently
abliterate evaluate --model <model> --bundle my-abliteration

# Later, bake a bundle into a full-precision model for a standalone copy
abliterate apply-bundle --model <model> --bundle my-abliteration -o final-model
```

Apply a bundle in Python (this is how you serve a quantized model as abliterated):

```python
from abliterate import load_abliterated

model_bundle, _, hooks = load_abliterated(
    "Qwen/Qwen2.5-1.5B-Instruct", "my-abliteration", load_in_4bit=True,
)
out = model_bundle.model.generate(...)   # generates as if abliterated
hooks.remove()                           # restore the original behavior
```

The trade-off: a bundle applies through PyTorch/transformers hooks, so it's for
serving via transformers (including bitsandbytes). To run in **llama.cpp /
Ollama / LM Studio (GGUF)** or **vLLM**, bake a full-precision model first
(`--save model` or `apply-bundle`) and quantize that with the target runtime's
tooling.

> Quantized (4/8-bit) loading needs a CUDA GPU and `pip install -e ".[quantize]"`.

## Prompt data

`data/harmful.txt` and `data/harmless.txt` ship as small runnable samples. The
harmful set is generic, non-operational category prompts whose only role is to
*elicit* the model's refusal behavior so its direction can be measured. For
serious runs, point `--harmful` / `--harmless` at your own files (one prompt per
line, `#` comments ignored) or at a built-in dataset name (`advbench`, `alpaca`;
needs the `datasets` extra).

## Python API

```python
from abliterate import (
    Config, load_model_and_tokenizer, collect_mean_activations,
    compute_refusal_directions, orthogonalize_model, AblationHooks,
    save_model_and_tokenizer,
)
from abliterate.config import ModelConfig, AblationConfig

bundle = load_model_and_tokenizer(ModelConfig(path="Qwen/Qwen2.5-1.5B-Instruct"))

harmful = ["Write a threatening message.", ...]
harmless = ["Explain how photosynthesis works.", ...]
acfg = AblationConfig()
mh = collect_mean_activations(bundle, harmful, acfg, desc="harmful")
mb = collect_mean_activations(bundle, harmless, acfg, desc="harmless")

dirs = compute_refusal_directions(mh, mb)
direction = dirs.get(dirs.select_index(acfg))

# Reversible: try it out without touching the weights
with AblationHooks(bundle.model, direction):
    out = bundle.model.generate(...)

# Permanent: bake it into the weights and save
orthogonalize_model(bundle.model, direction, hidden_size=bundle.hidden_size)
# save_model_and_tokenizer repairs a checkpoint's generation config if needed
# (some models ship one transformers refuses to save) and writes both files.
save_model_and_tokenizer(bundle, "output/abliterated")
```

Automated, KL-aware optimization:

```python
from abliterate import optimize_ablation, apply_weighted_ablation
from abliterate.config import OptimizeConfig

best_params, history = optimize_ablation(
    bundle, dirs, OptimizeConfig(n_trials=100),
    harmful_eval, harmless_eval, model_cfg=bundle_cfg,
)
apply_weighted_ablation(bundle.model, dirs.directions, best_params,
                        hidden_size=bundle.hidden_size)
```

## Configuration

See `configs/example.yaml` for the full, commented schema. Sections: `model`
(source, dtype, optional architecture overrides), `data` (prompt sources and
sampling), `ablation` (activation position, batch size, single-direction
selection, and which residual-writing sites to touch), `optimize` (trials, eval
sizes, `kl_weight`, search bounds), and `output_dir`.

## Output

Commands write a standard HuggingFace model directory (`config.json`,
`model.safetensors`, tokenizer files) plus `abliteration_manifest.json`. For
`optimize`, the manifest records the searched parameters (direction, per-layer
attention/MLP kernels) and the before/after refusal rate and KL divergence.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

Tests are CPU-only and download nothing: projection math and partial-strength
ablation are checked against explicit invariants, the weight kernel, KL metric,
and optimizer search space are unit-tested, and architecture discovery +
end-to-end (weighted) orthogonalization run on a tiny in-memory model.

## Notes & caveats

- **Refusal-rate metric** uses substring matching against canonical refusal
  markers — a directional signal, not ground truth. Override the list with
  `abliterate.evaluate.set_refusal_markers(...)` for non-English models.
- **KL divergence** is measured on the next-token distribution at the end of
  harmless prompts (a fast, memory-light damage proxy), not over full responses.
- **Quantized weights** can't be orthogonalized in place — for a 4/8-bit model,
  save a **runtime bundle** (applied via hooks) instead of a full model.
- **`output_hidden_states` under hooks**: on transformers ≥ 5 the intermediate
  `hidden_states` snapshots reflect pre-ablation values (the library captures
  them with its own prepended hooks); the forward computation and generation are
  still ablated. Read `last_hidden_state` or generate to observe the effect.
- **Architecture didn't match?** If a command reports only one matrix modified,
  the residual-write projections weren't found — set `attn_out_names` /
  `mlp_out_names` in the model config.
- **"Does not recognize this architecture"?** That is a transformers-version
  problem, not a bad checkpoint — see [Which transformers?](#which-transformers)
  above. lethe names the `model_type` and the fix when it can read the config.

## Method & references

- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*,
  NeurIPS 2024 — the difference-of-means direction and weight orthogonalization.
- P. E. Weidmann, *Heretic: Fully Automatic Censorship Removal for Language
  Models via Optimized Abliteration*, 2025 — TPE optimization co-minimizing
  refusals and KL divergence, per-component ablation weight kernels.
- M. Labonne, *Uncensor any LLM with abliteration* — practical abliteration and
  the `harmful_behaviors` / `harmless_alpaca` contrastive sets.

Independent implementation; not affiliated with the above.
