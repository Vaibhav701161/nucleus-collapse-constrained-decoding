# 2026-07-29, output diversity

E2 is 6,144 Qwen2.5-1.5B samples: three schemas, two prompts, eight sampler
cells, two conditions, and 64 seeds.

My first batched version still moved the full logits to CPU for top-p. I
stopped it after five cells because the sort was the bottleneck. Keeping the
E2 logits, masks, and seeded samplers on the GPU cut the complete run to 37
minutes 24 seconds. Batch size eight peaked below the memory used by E1.

At `top_p=0.9`, averaged across schemas and prompts:

| temperature | constrained distinct / 64 | free distinct / 64 |
| ---: | ---: | ---: |
| 0.3 | 14.3% | 14.3% |
| 0.7 | 42.4% | 42.4% |
| 1.0 | 49.5% | 51.8% |
| 1.5 | 60.7% | 65.9% |

This kills the flat-diversity version of my starting idea for Qwen. The
constrained curve moves a lot with temperature. For the free-string and mixed
schemas, constrained and free distinct counts matched in every `top_p=0.9`
cell on both prompts. The enum caused the visible high-temperature gap because
the grammar caps it at five values.

There is a length caveat at `T=1.5`. With `top_p=0.9`, 354 of 384 constrained
outputs and 333 of 384 free outputs parsed as JSON. At `top_p=1.0`, those
counts fell to 303 and 237. Distinct truncated strings still count as distinct
outputs, so I would not use the final high-temperature points as a clean
measure of useful JSON diversity.

The pairwise edit-distance curve says the same thing as the distinct counts.
At `top_p=0.9`, mean constrained distance rose from 0.116 at `T=0.3` to 0.376
at `T=1.5`; the free curve rose from 0.116 to 0.443. Constraint effects appear
at the high end, but the sampler knobs plainly still do something.
