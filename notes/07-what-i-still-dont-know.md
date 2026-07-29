# 2026-07-29, what I still do not know

I have per-step results for Qwen2.5-1.5B and TinyLlama-1.1B, plus the Qwen E2
diversity run. I still do not know whether TinyLlama's five-point per-step
effect survives many sampled outputs.

The GPU available for this setup has 6 GiB of memory, below the 16 GiB target
I set for the full sweep. Qwen2.5-1.5B E1 fit with about 4.6 GiB in use, and
TinyLlama used about 3.5 GiB. Batched E2 fit too.

Other loose ends:

- Does the top-4096 slice keep enough mass at `T=1.5` for useful inspection?
- How often does the prefix tagger disagree with a matcher-level position?
- Do XGrammar and Outlines diverge on patterns or nested arrays?
- At which grammar position does the mask-last Hugging Face run first empty
  the candidate set?
- Is `Z_t` useful after controlling for the number of allowed tokens?
- Does TinyLlama's beginning-of-sequence token change matter beyond an exact
  token-ID comparison?
- How much of the `T=1.5` diversity survives if I raise the token limit?

One possible follow-up is to change the sampling rule based on the post-mask
entropy. I am not testing a fix here. I would want the TinyLlama diversity run
and more prompts first.
