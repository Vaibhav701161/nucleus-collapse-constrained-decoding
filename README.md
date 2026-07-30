# Nucleus collapse in JSON generation

I expected a JSON grammar mask to make top-p sampling much narrower. That was
not the main result. For Qwen2.5-1.5B, the model's distribution was already so
sharp that applying the mask did not change the nucleus size on any measured
free-choice step. TinyLlama showed a modest mask effect, so this looks more
like a model property than a general consequence of constrained decoding.

The question I measured was narrow: when the grammar leaves more than one
legal token, how often does nucleus sampling still keep only one? The study
records one set of raw logits and masks, then evaluates a grid of temperatures
and top-p values from that same generation. Forced braces, quotes, commas, and
other one-token steps are counted separately. XGrammar supplies the main
masks, with a hand-written recognizer and Outlines used as checks.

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

The clearest result is the same-logit comparison. At `T=0.7` and `top_p=0.9`,
Qwen's mask changed nucleus size on 0 of 427 free-choice steps. Its mean legal
probability mass was 0.9984. TinyLlama's mask changed 38 of 504 steps and
raised the pooled collapse rate from 71.2% to 76.2%; its mean legal mass was
0.9239.

For Qwen, those 427 steps came from 12 constrained generations, not 427
independent samples. The pooled count was 336 collapses, or 78.7%. Giving each
generation equal weight, collapse averaged 82.5% with a 10.0 percentage-point
standard deviation and a 70.0% to 100% range. TinyLlama had 384 collapses
across 504 steps from 12 generations, or 76.2%; its generation-level mean was
76.7% with an 11.6-point standard deviation and a 54.5% to 90.9% range.
Schema-pooled rates ranged from 56.9% for TinyLlama's free string to 94.4% for
Qwen's tight enum.

Constraint mass did not explain which steps collapsed. Pearson correlation
between `Z_t` and the collapse flag was -0.020 for Qwen and -0.056 for
TinyLlama.

E2 used three schemas, two prompts, 64 seeds, four temperatures, two top-p
values, and two conditions: 6,144 Qwen samples in total. At `top_p=0.9`, mean
constrained distinct-output rate rose from 14.3% at `T=0.3` to 60.7% at
`T=1.5`, compared with 14.3% to 65.9% free. Free-string and mixed counts
matched in every cell, so the constrained curve was not flat.

When I reversed the Hugging Face processor order for twelve enum and
free-string seeds, mask-first finished all twelve and top-p-first failed all
twelve on an invalid probability row.

## Caveats

Two models, two prompts, and 12 constrained generations per model are still a
small sample. Steps within a generation share a prompt, schema, and prefix, so
the step totals are descriptive rather than independent sample sizes. E2
covers Qwen and three schemas only, and some `T=1.5` samples hit the 128-token
limit.

TinyLlama's free control produced valid JSON in 0 of 12 generations. Both
prompts reached the 128-token cap in four of the six schemas. Its cross-model
comparison therefore rests on the same-logit counterfactual, not the separate
free generations.

TinyLlama also retokenized its opening brace from `29912` to `426` in all 12
constrained generations because of SentencePiece leading-space handling. The
decoded bytes were unchanged, so E5 reports byte changes rather than calling
those generations non-canonical. The position tagger works from the decoded
prefix and will be wrong around some escaped strings. At `top_p=1.0`,
`k_free` is the full vocabulary by definition; the nucleus-size histogram is
therefore drawn from the `top_p=0.9` step table. These six schemas cover a few
useful shapes, not JSON Schema as a whole.

Article: [not published yet](#)

## Repository map

The experiment entry points are in `experiments/`. Metric code is isolated in
`src/metrics.py`, and the generation hook is in `src/instrument.py`. I kept the
working notes in `notes/`, including failed attempts and questions I have not
settled.
