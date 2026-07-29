# 2026-07-29, order of operations

The short version is in [the source audit](../experiments/e3_audit.md).

Hugging Face puts a custom grammar processor after its normal penalties and
before the sampling warpers. vLLM applies the structured-output mask before
entering its sampler, then applies penalties, temperature, min-p, top-k, and
top-p. SGLang applies penalties first, then its grammar mask, then temperature
and probability filters.

So the claim under test is using the real order in all three default paths:
the mask is visible to top-p.

Hugging Face is the easiest place to reverse the order deliberately because
its processor list is sequential. I ran four paired seeds with the tight enum
schema. Mask-first finished with valid JSON each time. Mask-last failed each
time when sampling received an invalid probability tensor. Applying top-p
before the mask can leave no token in the intersection.

I tried eight more seeds with the free-string schema. Mask-last failed on all
of those too. The value field is loose, but the surrounding object still
needs structural tokens that top-p can remove. I did not get a clean
comparison between two completed outputs.
