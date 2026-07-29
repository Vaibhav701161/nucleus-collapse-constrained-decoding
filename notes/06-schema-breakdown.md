# 2026-07-29, schema breakdown

The six schemas are in `configs/schemas/`.

I chose one enum, one integer, one free string, one pattern string, a mixed
object, and the same object with a reasoning string first. The ordering is
intentional. I want the enum and free string to act as opposite ends, then see
where the other four land.

The position tagger reads the decoded prefix. It distinguishes key names,
string values, numbers, enums, booleans, array delimiters, whitespace, and
other structural text. It is approximate. Escaped strings and a token that
crosses two grammar positions can give it trouble.

E1 finished on Qwen2.5-1.5B. At `T=0.7` and `top_p=0.9`:

| schema | free-choice steps | collapsed | rate |
| --- | ---: | ---: | ---: |
| tight enum | 18 | 17 | 94.4% |
| integer | 19 | 15 | 78.9% |
| free string | 34 | 25 | 73.5% |
| pattern string | 26 | 24 | 92.3% |
| mixed object | 144 | 117 | 81.2% |
| reasoning first | 186 | 138 | 74.2% |
| all | 427 | 336 | 78.7% |

The ordering prediction mostly survived. Enum and pattern positions were
high, and ordinary string values were lower. The gap was smaller than I had
pictured. Free strings still collapsed on nearly three quarters of their
steps.

The part I got wrong was the implied cause. `k_cons` and `k_free` were equal
at every one of the 427 free-choice steps. The mask also left the top token
unchanged every time. Mean `Z_t` was 0.9984, with a minimum of 0.8112. This
model was already following the requested JSON closely enough that the mask
removed very little probability mass.

The separate free generations tell the same story. They collapsed on 349 of
441 steps, or 79.1%. Eleven of the twelve constrained/free output pairs had
identical token IDs. The exception was the pattern schema: the free run wrote
`ERROR-1234`, which missed the three-letter pattern, while the constrained run
wrote `XYZ-1234`.

This is a weak result for the original grammar-collapse story. The sampler
often acts greedily, but this E1 run does not show the grammar causing it at
the reference setting.

## Second tokenizer

TinyLlama changed the answer:

| schema | free-choice steps | collapsed | rate |
| --- | ---: | ---: | ---: |
| tight enum | 22 | 20 | 90.9% |
| integer | 18 | 14 | 77.8% |
| free string | 51 | 29 | 56.9% |
| pattern string | 38 | 30 | 78.9% |
| mixed object | 158 | 132 | 83.5% |
| reasoning first | 217 | 159 | 73.3% |
| all | 504 | 384 | 76.2% |

At the same logits, the free counterfactual collapsed on 71.2% of steps. The
mask raised that to 76.2%. It changed nucleus size on 38 of 504 free-choice
steps and changed the top token on 36. Mean `Z_t` was 0.9239, and the minimum
was 0.000221. A small set of low-mass steps matters here.

The independent free control is messy. None of TinyLlama's twelve free runs
parsed as JSON, and nine reached the 128-token limit. I do not want to compare
its 73.2% collapse rate directly with the shorter constrained trajectories.
The per-step same-logit counterfactual is the fairer number.

My current read is narrower than the starting claim. Both models have high
one-token nucleus rates. The grammar added no collapse for Qwen at the
reference setting and about five percentage points for TinyLlama. That is a
tokenizer and model interaction, not a general switch to greedy decoding.
