# 2026-07-29, what I still do not know

The main result is open. I do not know the free-choice collapse rate on either
configured model.

The GPU available for this setup has 6 GiB of memory, below the 16 GiB target
I set for the full sweep. I used the CPU wheel for the small model checks and
left E1, E2, and E4 pending instead of shrinking their grids without recording
the change.

Other loose ends:

- Does the top-4096 slice keep enough mass at `T=1.5` for useful inspection?
- How often does the prefix tagger disagree with a matcher-level position?
- Do XGrammar and Outlines diverge on patterns or nested arrays?
- Does the order reversal in Hugging Face change complete outputs, or only
  low-probability branches?
- Is `Z_t` useful after controlling for the number of allowed tokens?
- How often does re-encoding a constrained output change its token IDs?

One possible follow-up is to change the sampling rule based on the post-mask
entropy. I am not testing a fix here. I need the measurement first.
