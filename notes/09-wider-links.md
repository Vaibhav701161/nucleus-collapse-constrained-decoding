# 2026-07-29, two wider links

I only did these after E1 through E4 were running cleanly.

The proposed connection between constraint pressure and collapse is absent in
this sample. Pearson correlation between `Z_t` and the collapse flag is
-0.020 for Qwen and -0.056 for TinyLlama. The scatter is mostly a pile of
points near `Z_t=1`, especially for Qwen. I would not use `Z_t` as an
explanation for the headline collapse rate here.

The token-ID round trip splits perfectly by tokenizer. Qwen's twelve
constrained generations re-encode to the same IDs. TinyLlama's twelve
generations re-encode to a different first ID:

```text
generated:  29912  "{"
re-encoded:   426  "▁{"
```

Both IDs decode to the same opening-brace byte at the beginning of a sequence.
This is the SentencePiece leading-space behavior that already broke my first
hand-mask check. Token counts stay the same, and the full decoded byte strings
also stay the same after re-encoding. I now keep the changed token IDs as a
diagnostic in the generation details, but the E5 summary reports decoded-byte
changes. There are zero for both models. Treating TinyLlama's twelve ID changes
as twelve non-canonical outputs was misleading.

The byte-change flag is constant within each model, so its correlation with
per-generation collapse is undefined. A cross-model correlation with two
tokenizers would not mean much.
