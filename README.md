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

The only model result so far is a one-seed pipeline check, not the full study.
Qwen2.5-0.5B finished the tight enum schema in ten constrained tokens. One
step was forced. At `T=0.7` and `top_p=0.9`, eight of the other nine steps had
a one-token nucleus, or 88.9%. The matching unconstrained run produced the
same JSON object. The rows behind this number are in
`data/aggregates/cpu_smoke_e1_summary.csv`.

This check uses one model, prompt, schema, and seed. I will treat it as a
headline result only after both configured model and tokenizer pairs have run
across all six schemas.

With the weights already cached, `make smoke-model` took 28.5 seconds and
peaked at about 3.2 GiB of resident memory in my CPU environment.

I also reversed the Hugging Face processor order for four paired seeds. The
normal mask-first order finished all four tight-enum generations. Applying
top-p first failed all four because sampling reached an invalid probability
row. This is an edge-case check rather than a quality comparison. Its rows
are in `data/aggregates/e3_hf_order.csv`.

## Caveats

Two models will still be a small sample. The unconstrained control cannot be
matched step by step with the constrained output, so I compare distributions.
The position tagger works from the decoded prefix and will be wrong around
some escaped strings. These six schemas cover a few useful shapes, not JSON
Schema as a whole.

Article: [not published yet](#)

## Repository map

The experiment entry points are in `experiments/`. Metric code is isolated in
`src/metrics.py`, and the generation hook is in `src/instrument.py`. I kept the
working notes in `notes/`, including failed attempts and questions I have not
settled.
