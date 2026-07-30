# 2026-07-30, schema in the prompt

The first five experiments put the complete JSON schema in the user message.
That is important context for Qwen's mean legal probability mass of 0.9984.
The model saw the exact field names, types, enum values, and required
properties before the grammar mask was applied.

I ran one paired follow-up with the mixed-object schema. It has strings, an
enum, an integer, a boolean, an array, and a nested object. I used the prompt
`Return a plausible record for a failed API request.` because it still makes
sense without the schema. The model, grammar, sampler settings, and seeds 101
through 108 stayed fixed. The only change was whether `_prompt_text` appended
the schema.

At `T=0.7` and `top_p=0.9`:

| measurement | schema shown | schema withheld |
| --- | ---: | ---: |
| generations | 8 | 8 |
| prompt tokens | 306 | 30 |
| free-choice steps | 543 | 556 |
| mean generation `Z_t` | 0.9996 | 0.7962 |
| SD of generation `Z_t` | 0.0001 | 0.0173 |
| mask changed nucleus size | 0 | 120 |
| free counterfactual collapse | 82.9% | 59.5% |
| constrained collapse | 82.9% | 72.3% |
| mask-added collapse | 0.0 points | 12.8 points |
| mask changed top token | 0 | 106 |

All sixteen constrained generations finished and parsed as JSON. Every matched
seed had lower mean `Z_t` when the schema was withheld. The mean paired drop
was 0.2034.

This changes how I read the original negative. The grammar mask did nothing to
Qwen when the prompt had already concentrated almost all probability on legal
tokens. In the withheld condition, the mask removed enough probability to
change 21.6% of the measured nuclei. The grammar and model do not determine
the mask effect alone. What the model was told before decoding also matters.

This is still one schema, one prompt, and eight seeds per condition. It is a
mechanism check, not a production benchmark.
