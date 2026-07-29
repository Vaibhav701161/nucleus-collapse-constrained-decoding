# When grammar masks meet top-p

I started this because I could not tell what `temperature=0.8, top_p=0.9`
meant once a JSON grammar had removed most of a model's vocabulary. My
question is narrow: among steps where the grammar leaves more than one legal
token, how often does nucleus sampling still keep only one? Forced braces,
quotes, commas, and other one-token steps are counted separately.

The study records one set of raw logits and masks, then evaluates a grid of
temperatures and top-p values from that same generation. It also records
constraint mass, entropy, effective vocabulary size, and a rough grammar
position tag. XGrammar supplies the main masks. Outlines is used on a sample of
prefixes as a separate check.

```bash
make setup-cpu
make smoke
make smoke-model
make test
make e1
make e2
make e4
make e5
make figs
```

The setup needs `uv` and Python 3.11. `make setup-cpu` installs the CPU PyTorch
wheel. On a CUDA machine I install the matching PyTorch wheel first, then use
`make setup`.

`make smoke` uses fixed toy logits and finishes in a few seconds on CPU. It
checks the metrics and result pipeline, but it is not evidence for the claim.
`make smoke-model` runs up to 32 steps with Qwen2.5-0.5B on one schema.
`make e1` downloads the configured model and runs the real per-step capture.
Raw run files go in `data/runs/` and stay out of git. Small aggregate CSVs are
kept in `data/aggregates/`.

## Results

At `T=0.7` and `top_p=0.9`, Qwen2.5-1.5B collapsed on 336 of 427 free-choice
steps, or 78.7%, while TinyLlama-1.1B collapsed on 384 of 504, or 76.2%;
schema rates ranged from 56.9% for TinyLlama's free string to 94.4% for Qwen's
tight enum.

At the same logits, Qwen's mask changed nucleus size on 0 of 427 steps, while
TinyLlama's changed 38 of 504 and raised collapse from 71.2% to 76.2%; mean
legal probability mass was 0.9984 and 0.9239, so the grammar effect looks
model dependent and smaller than the raw rates suggest.

In E2's 6,144 Qwen samples at `top_p=0.9`, mean constrained distinct-output
rate rose from 14.3% at `T=0.3` to 60.7% at `T=1.5`, compared with 14.3% to
65.9% free; free-string and mixed counts matched in every cell, so the
constrained curve was not flat.

When I reversed the Hugging Face processor order for twelve enum and
free-string seeds, mask-first finished all twelve and top-p-first failed all
twelve on an invalid probability row.

## Caveats

Two models and two prompts are still a small sample. E2 covers Qwen only, and
some `T=1.5` samples hit the 128-token limit. TinyLlama's free control produced
no valid JSON and often hit the token limit, so its same-logit counterfactual
is the cleaner comparison. Separate constrained and free generations cannot
be matched step by step. The position tagger works from the decoded prefix
and will be wrong around some escaped strings. These six schemas cover a few
useful shapes, not JSON Schema as a whole.

Article: [not published yet](#)

## Repository map

The experiment entry points are in `experiments/`. Metric code is isolated in
`src/metrics.py`, and the generation hook is in `src/instrument.py`. I kept the
working notes in `notes/`, including failed attempts and questions I have not
settled.
