# 2026-07-29, first numbers

The first numbers are from fixed random logits. They only test plumbing.

At `T=0.7` and `top_p=0.9`, the fixture has 18 steps. Three are forced. Five
of the remaining 15 collapse, which is 33.3%. Mean `Z_t` over those
free-choice steps is 0.170.

These values do not say anything about a language model. The fixture has a
256-token vocabulary and I deliberately add a large logit gap on some steps.
I am keeping the aggregate because it lets `make smoke` exercise the CSV and
figure code without a model download.

One storage idea did not survive contact with the definitions. I first
planned to save only the top 4096 logits and rebuild every metric later. That
cannot recover entropy at high temperature, and `top_p=1.0` needs the full
support size. The run now computes the exact grid while the full logits are
in memory. It saves the top logits for inspection and records their captured
mass for every temperature.

The smoke vocabulary is smaller than 4096, so its captured mass is exactly
one. The real run is the check that matters.

I next ran the small model check with Qwen2.5-0.5B. The weights download timed
out twice, then resumed from the partial file. The constrained output was:

```json
{"label":"bug"}
```

The tokenizer represented the formatted version in ten tokens. One step was
forced. At `T=0.7` and `top_p=0.9`, eight of the remaining nine steps had
`k_cons=1`, or 88.9%. The unconstrained run happened to produce the same
object. This is a useful end-to-end check, but one enum schema and one seed
are much too narrow for the headline.

After the weights were cached, the complete `make smoke-model` target took
28.5 seconds and peaked at 3.2 GiB of resident memory. The first run took
longer because it included the interrupted download.

The top-4096 check also did what I needed. At `T=1.5`, it missed 1.02% of the
free distribution on average and 3.42% at the worst step. For the constrained
distribution, the worst missed mass was 0.00124%. I still use the full
in-memory vector for entropy and nucleus size.

The full runs were less tidy. At `T=1.5`, mean free tail mass was 0.48% for
Qwen and 1.04% for TinyLlama, with worst steps at 8.04% and 8.62%. The
constrained maxima were 7.92% and 8.56%. Top 4096 is useful for inspection,
but the tail is not always negligible. None of the reported metrics are
reconstructed from it; they are computed from the full vector before it is
dropped.

The CUDA setup was less tidy. The 30-second package timeout failed twice while
extracting NVIDIA wheels. Retrying with `UV_HTTP_TIMEOUT=300` finished in 12
minutes 56 seconds. A Qwen2.5-1.5B forward pass used 2.9 GiB of allocated GPU
memory. The complete E1 target then took 3 minutes 11 seconds; I saw about 4.6
GiB of GPU memory in use at its high point.
