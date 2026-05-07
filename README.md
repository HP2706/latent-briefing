# Latent Briefing Reproduction

This repository is an attempted reproduction of Ramp's **Latent Briefing** idea:
sharing orchestrator context with a worker model by converting the orchestrator's
text trajectory into the worker model's KV cache, then compacting that cache with
task-guided attention signals.

Original Ramp article thread:
https://x.com/RampLabs/status/2042660310851449223

The original article archive is included in `latent_briefing.md`, with downloaded
article media under `post/`.

## Current State

This is not a completed reproduction yet. The repository currently contains:

- Typed cache-compaction primitives under `src/latent_briefing/`.
- A small Attention Matching style adapter with attribution to
  `adamzweiger/compaction`.
- Synthetic tests for shared masks, MAD thresholding, cache slicing, and compacted
  attention outputs.
- Modal runners for Qwen3-14B worker experiments.
- LongBench v2 subset selection matching the three Ramp-style buckets:
  - Easy `<32k`: 42 examples
  - Easy `32k-100k`: 42 examples
  - Hard `<32k`: 42 examples
- A first-pass latent-briefing eval path that:
  - calls Claude through OpenRouter to produce an orchestrator briefing,
  - encodes that briefing with Qwen3-14B,
  - scores briefing KV positions using Qwen Q/K projection hooks,
  - applies a MAD threshold mask,
  - slices the Qwen `DynamicCache`,
  - generates with Qwen using the compacted briefing cache plus the task prompt.

## Latest Measurements

These are early debugging measurements, not final reproduction numbers.

Direct Qwen3-14B baseline, interrupted partial run:

- Completed: 55 examples
- Correct: 6
- Accuracy: 10.9%
- First 20 examples: 2/20 = 10%
- First 25 examples: 3/25 = 12%

Latent-briefing first-pass run:

- GPU: Modal A100-80GB
- Worker: `Qwen/Qwen3-14B`
- Max input tokens: 16,384
- Threshold: 0.0
- Examples: first 25 selected LongBench v2 examples
- Correct: 1/25
- Accuracy: 4%
- Mean trajectory compaction ratio: about 0.50

The latent-briefing run is currently worse than direct Qwen. Inspection showed
the generations are not random garbage, but they often continue the document or
cached context instead of producing a clean multiple-choice answer. This points
to a prompt/cache-positioning problem in the current implementation rather than a
meaningful negative result for the method.

## Inference Engine

The reproduction uses **Hugging Face Transformers** directly.

It does not use vLLM or SGLang because this experiment needs fine-grained access
to Q/K projections and per-position KV cache slicing. Those serving engines are
optimized for throughput and do not expose the cache manipulation interface needed
for this implementation.

## Running Locally

Use the project's ML conda environment:

```bash
conda activate ML
pytest
PYTHONPATH=src python -m latent_briefing.demo --synthetic
```

Generate a local `.env` with only the expected experiment secrets:

```bash
PYTHONPATH=src python scripts/create_env.py
```

Expected secret names:

- `OPENROUTER_API_KEY`
- `WANDB_API_KEY`
- `HF_WRITE_TOKEN`

## Modal Examples

Synthetic speed smoke:

```bash
PYTHONPATH=src:. modal run experiments/latent_briefing/modal_runner.py --mode smoke
```

Latent-briefing probe:

```bash
PYTHONPATH=src:. modal run experiments/latent_briefing/modal_runner.py \
  --mode latent-briefing \
  --max-questions 1 \
  --max-input-tokens 16384 \
  --threshold 0.0 \
  --model-name Qwen/Qwen3-14B
```

First-25 latent-briefing run:

```bash
PYTHONPATH=src:. modal run experiments/latent_briefing/modal_runner.py \
  --mode latent-briefing \
  --max-questions 25 \
  --max-input-tokens 16384 \
  --threshold 0.0 \
  --model-name Qwen/Qwen3-14B
```

## Known Gaps

- This is not yet Ramp's full RLM loop.
- The AM implementation is a lightweight adapter, not a complete vendor of the
  upstream repository.
- The first-pass cache stitching needs more work around position IDs, prompt
  formatting, and generation behavior.
- Result artifacts are intentionally ignored by git because they can be large.

## Upstream Attribution

The attention matching adapter is based on the public reference implementation:

- Repository: `https://github.com/adamzweiger/compaction`
- Observed HEAD during scaffold creation:
  `2020f6d37940fe013e7e7f1ebf409e5d107c5670`
- License: MIT, copyright Adam Zweiger

This project wraps the algorithmic structure and keeps attribution in
`src/latent_briefing/am_reference.py`. If more upstream code is vendored later,
include the upstream MIT license text with the vendored files.
