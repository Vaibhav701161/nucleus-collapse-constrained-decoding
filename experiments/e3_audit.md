# Sampling order audit

Checked on 2026-07-29. I read the files at the commits linked below.

## Hugging Face Transformers

Commit:
[`753d611`](https://github.com/huggingface/transformers/tree/753d61104116eefc8ffc977327b441ee0c8d599f),
the code behind the pinned `v4.57.6`.

The processor list runs in list order
([`logits_process.py`, lines 83 to 94](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/generation/logits_process.py#L83-L94)).
Repetition penalties are added early
([lines 1141 to 1143](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/generation/utils.py#L1141-L1143)).
User processors are merged at line 1248, before the sampling warpers
([lines 1247 to 1248](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/generation/utils.py#L1247-L1248)).
Temperature, top-k, top-p, and min-p are appended in that order
([lines 1266 to 1279](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/generation/utils.py#L1266-L1279)).

Default order with an XGrammar processor:

```text
penalties -> grammar mask -> temperature -> top-k -> top-p -> min-p
```

A caller can build all of these as custom processors and choose another list
order. The ordinary `generate(temperature=..., top_p=...)` path puts those
warpers after the custom grammar processor.

I found no empty-mask check in this path. Sampling an all-negative-infinity
row reaches an invalid softmax. Greedy decoding would take the first index
returned by `argmax`.

## vLLM V1

Commit:
[`a0c092e`](https://github.com/vllm-project/vllm/tree/a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b).

The model runner applies the grammar bitmask before calling the sampler
([`gpu_model_runner.py`, lines 4582 to 4589](https://github.com/vllm-project/vllm/blob/a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b/vllm/v1/worker/gpu_model_runner.py#L4582-L4589)).
Inside the sampler, allowed-token filtering, bad-word filtering, custom
processors, and penalties run before sampling
([`sampler.py`, lines 390 to 403](https://github.com/vllm-project/vllm/blob/a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b/vllm/v1/sample/sampler.py#L390-L403)).
Temperature follows, then the argmax-invariant processors, whose default is
min-p, then top-k and top-p
([lines 273 to 291](https://github.com/vllm-project/vllm/blob/a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b/vllm/v1/sample/sampler.py#L273-L291)).

```text
grammar mask -> allowed IDs -> bad words -> custom processors -> penalties
-> temperature -> min-p -> top-k/top-p
```

The structured-output mask sits outside the user-configurable sampler, so a
request cannot move it after top-p. I found no explicit empty-mask guard
between mask application and sampling.

## SGLang

Commit:
[`bfc4502`](https://github.com/sgl-project/sglang/tree/bfc450248efe06af2853464d390021d6d8bbf4ce).

SGLang applies accumulated penalties, then the grammar mask, then logit bias
([`sampling_batch_info.py`, lines 284 to 301](https://github.com/sgl-project/sglang/blob/bfc450248efe06af2853464d390021d6d8bbf4ce/python/sglang/srt/sampling/sampling_batch_info.py#L284-L301)).
The standard sampler divides by temperature and takes softmax
([`sampler.py`, lines 186 to 205](https://github.com/sgl-project/sglang/blob/bfc450248efe06af2853464d390021d6d8bbf4ce/python/sglang/srt/layers/sampler.py#L186-L205)).
Its PyTorch path applies top-k, then top-p, then min-p
([lines 575 to 592](https://github.com/sgl-project/sglang/blob/bfc450248efe06af2853464d390021d6d8bbf4ce/python/sglang/srt/layers/sampler.py#L575-L592)).

```text
penalties -> grammar mask -> logit bias -> custom processor -> temperature
-> top-k -> top-p -> min-p
```

The grammar position is fixed in the built-in path. A custom processor runs
after it and could write over the masked logits. I found no explicit
empty-mask check before softmax. Optional NaN sanitizing is off by default and
would replace negative infinity with a finite value if enabled.

## XGrammar examples

Commit:
[`3fb48bf`](https://github.com/mlc-ai/xgrammar/tree/3fb48bfd422a349b7278a7f9221dcff3dd50e654).

The engine integration guide applies the mask and then calls an
engine-supplied sampler
([`engine_integration.md`, lines 84 to 88](https://github.com/mlc-ai/xgrammar/blob/3fb48bfd422a349b7278a7f9221dcff3dd50e654/docs/using_xgrammar/engine_integration.md#L84-L88)).
The longer workflow example applies the mask, softmax, and greedy argmax
([`workflow_of_xgrammar.md`, lines 176 to 187](https://github.com/mlc-ai/xgrammar/blob/3fb48bfd422a349b7278a7f9221dcff3dd50e654/docs/start/workflow_of_xgrammar.md#L176-L187)).

XGrammar does not choose top-p order for an engine. Its documented contract is
to set illegal logits to negative infinity before the engine samples. The
Hugging Face example uses a custom processor, so it gets the Transformers
order above.

## Empirical check

`experiments/e3_hf_order.py` runs the same seeds with:

```text
mask -> temperature -> top-p
temperature -> top-p -> mask
```

I ran four tight-enum seeds and eight free-string seeds on 2026-07-29 with
Qwen2.5-0.5B. Mask-first produced a complete valid object for all twelve.
Mask-last failed all twelve with `probability tensor contains either inf, nan
or element < 0`. The top-p set and legal-token set had an empty intersection
during those runs, then the ordinary sampling path reached an invalid
probability row.

The looser string values did not help because the object still has required
structural tokens. This is a failure-mode check, not an output-quality
comparison. The rows are in `data/aggregates/e3_hf_order.csv` and
`data/aggregates/e3_hf_order_free_string.csv`.
