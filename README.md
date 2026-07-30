# When the prompt gets there before the grammar

I expected a JSON grammar mask to make top-p sampling much narrower. That was
not the main result when the full schema was included in the prompt. For
Qwen2.5-1.5B, applying the mask did not change the nucleus size on any measured
free-choice step. When I withheld the schema in a controlled follow-up, legal
probability mass fell and the mask began changing nuclei. Prompt conditioning
was part of the mechanism.

**Article:** [I Expected JSON Grammar Masks to Kill Sampling Diversity. The
Prompt Got There
First.](https://dev.to/vaibhav_mittal_ac22a2c5d6/i-expected-json-grammar-masks-to-kill-sampling-diversity-the-prompt-got-there-first-55fj)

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
make e6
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

The original prompts included the full JSON schema. In a follow-up on the
mixed-object schema, I kept the model, user request, grammar, sampler settings,
and eight seeds fixed while removing only the schema text from the prompt.
Generation-level mean legal mass fell from 0.9996 to 0.7962. The mask changed
0 of 543 free-choice nuclei when the schema was shown and 120 of 556 when it
was withheld. In the withheld condition it raised collapse from 59.5% to
72.3%, a 12.8 percentage-point increase.

E2 used three schemas, two prompts, 64 seeds, four temperatures, two top-p
values, and two conditions: 6,144 Qwen samples in total. At `top_p=0.9`, mean
constrained distinct-output rate rose from 14.3% at `T=0.3` to 60.7% at
`T=1.5`, compared with 14.3% to 65.9% free. Free-string and mixed counts
matched in every cell, so the constrained curve was not flat.

When I reversed the Hugging Face processor order for twelve enum and
free-string seeds, mask-first finished all twelve and top-p-first failed all
twelve on an invalid probability row.

## Checks that mattered

I did not want the experiment to depend on trusting one grammar library.
For the small schema `{"a":<integer>}`, I wrote a byte-level recognizer and
compared its allowed tokens with XGrammar at every prefix. I also compared
XGrammar with Outlines on the same prefixes.

The first hand check exposed 271 padded model-head rows that were not real
tokenizer entries. TinyLlama then exposed a separate SentencePiece
leading-space case. Both bugs were in my checking code rather than XGrammar,
which is why the independent check was useful.

I also read the sampling paths in pinned versions of Transformers, vLLM, and
SGLang to confirm that their built-in grammar masks run before top-p. The
commit links and line references are in
[`experiments/e3_audit.md`](experiments/e3_audit.md).

## Reading that shaped the experiment

These were the closest papers I found before running the full sweep:

- [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047) studies how
  local token masking can distort a model's distribution. My measurement is
  narrower and asks what happens to the post-mask top-p nucleus.
- [JSONSchemaBench](https://arxiv.org/abs/2501.10868) compares structured
  generation systems on schema coverage, efficiency, and output quality. It
  helped define what this project was not trying to benchmark.
- [Let Me Speak Freely?](https://aclanthology.org/2024.emnlp-industry.91/)
  measures how format restrictions affect task performance. It gave me a
  reason to look beyond simple JSON validity.
- [Lost in Space](https://arxiv.org/abs/2502.14969) studies token formats and
  leading whitespace. It became directly relevant when the Llama tokenizer
  produced two token IDs for the same visible opening brace.
- [XGrammar](https://arxiv.org/abs/2411.15100) and
  [Efficient Guided Generation](https://arxiv.org/abs/2307.09702) describe the
  grammar-mask machinery and its runtime cost.

I did not find a paper reporting the exact fraction of non-forced steps whose
post-mask nucleus has size one. The full search terms and the prediction I
wrote before running the models are in
[`notes/01-what-im-testing.md`](notes/01-what-im-testing.md).

## Data and figures

Raw JSONL runs stay out of Git because they are large. The smaller artifacts
needed to check the claims are committed:

| artifact | contents |
| --- | --- |
| [`e4_step_summary.csv`](data/aggregates/e4_step_summary.csv) | reference-setting per-step results for both models |
| [`e5_model_summary.csv`](data/aggregates/e5_model_summary.csv) | generation-level collapse means, spread, and pooled counts |
| [`e5_correlations.csv`](data/aggregates/e5_correlations.csv) | `Z_t` and collapse correlations |
| [`e2_diversity.csv`](data/aggregates/e2_diversity.csv) | the 6,144-output diversity sweep |
| [`e6_prompt_ablation.csv`](data/aggregates/e6_prompt_ablation.csv) | schema-shown versus schema-withheld summary |
| [`figures/`](figures/) | PNG and PDF versions of all seven plots |

## Caveats

Two models, two prompts, and 12 constrained generations per model are still a
small sample. Steps within a generation share a prompt, schema, and prefix, so
the step totals are descriptive rather than independent sample sizes. E2
covers Qwen and three schemas only, and some `T=1.5` samples hit the 128-token
limit.

The prompt ablation covers one model, one schema, one prompt, and eight matched
seeds per condition. It isolates the schema text in this setup, but it does
not establish the size of that effect across models or production prompts.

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

## Repository map

The experiment entry points are in [`experiments/`](experiments/). Metric code
is isolated in [`src/metrics.py`](src/metrics.py), and the generation hook is
in [`src/instrument.py`](src/instrument.py). Configured schemas and sampling
grids are in [`configs/`](configs/). I kept the dated working notes in
[`notes/`](notes/), including failed attempts and questions I have not settled.
The DEV article source is kept in
[`article/devto.md`](article/devto.md).
