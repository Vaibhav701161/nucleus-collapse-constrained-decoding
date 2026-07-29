# 2026-07-29, two wider links

I only did these after E1 through E4 were running cleanly.

The proposed connection between constraint pressure and collapse is absent in
this sample. Pearson correlation between `Z_t` and the collapse flag is
-0.020 for Qwen and -0.056 for TinyLlama. The scatter is mostly a pile of
points near `Z_t=1`, especially for Qwen. I would not use `Z_t` as an
explanation for the headline collapse rate here.

The encode/decode check splits perfectly by tokenizer. All twelve Qwen
constrained generations are canonical. All twelve TinyLlama generations are
noncanonical, in every schema. The mismatch is at the first token:

```text
generated:  29912  "{"
re-encoded:   426  "▁{"
```

Both decode to the same visible opening brace at the beginning of a sequence.
This is the SentencePiece leading-space behavior that already broke my first
hand-mask check. Token counts stay the same. Since the flag is constant within
each model, its correlation with per-generation collapse is undefined. A
cross-model correlation with two tokenizers would not mean much.
