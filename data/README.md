# Data files

Raw JSONL runs are written to `data/runs/` and ignored by git. Each file starts
with the package versions, platform details, and experiment configuration.
Per-step records include the metric grid, top 4096 logits, packed grammar
mask, and captured probability mass.

Each aggregate set also has a `generation_summary.csv` with completion,
JSON-validity, and output-length counts.

The small CSVs in `data/aggregates/` are kept in git:

- `smoke_*` comes from fixed synthetic logits.
- `cpu_smoke_*` comes from the one-schema Qwen2.5-0.5B check.
- files without a prefix are reserved for the full E1 run.
- `e2_diversity.csv` summarizes all 6,144 sampled outputs.
- `e3_*` contains the paired Hugging Face order checks.
- `e4_*` compares the two model and tokenizer pairs.
- `e5_*` contains the two follow-up checks.

The synthetic and model smoke files are pipeline checks. Neither is a
substitute for the six-schema runs.
