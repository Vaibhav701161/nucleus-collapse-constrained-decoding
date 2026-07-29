# 2026-07-29, what I am testing

I want to know whether top-p and temperature still change much after a grammar
mask has removed most of the vocabulary. I have seen both settings carried
over from ordinary chat generation into structured output calls. I have not
seen a measurement of what survives.

The number I care about is the fraction of free-choice steps whose
post-mask nucleus has size one. A free-choice step has at least two legal
tokens. Braces and other forced pieces are a separate count.

## Prior work search

I searched arXiv for `nucleus collapse constrained decoding`, `top-p JSON
schema decoding`, `temperature grammar constrained generation`, `effective
temperature constrained`, `canonical tokenization constrained decoding`, and
`token alignment constrained decoding`. I also searched issues in vLLM,
XGrammar, and Outlines.

The closest work I found:

- [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047) proves that
  local masking distorts the model distribution and gives a method aimed at
  the correctly conditioned distribution. It studies a deeper distribution
  problem than my sampler question.
- [JSONSchemaBench](https://arxiv.org/abs/2501.10868) measures efficiency,
  schema coverage, and output quality across six systems. I could not find a
  post-mask nucleus-size measurement in it.
- [Let Me Speak Freely?](https://aclanthology.org/2024.emnlp-industry.91/)
  measures task performance under format restrictions. The paper gives a good
  reason to care about output effects, though it does not isolate top-p.
- [Lost in Space](https://arxiv.org/abs/2502.14969) studies token formats,
  including leading whitespace, and finds that formats which look equivalent
  can change accuracy. This is the nearest paper to the tokenizer part of my
  notes.
- [XGrammar](https://arxiv.org/abs/2411.15100) and
  [Efficient Guided Generation](https://arxiv.org/abs/2307.09702) explain the
  mask machinery and its cost.

The searches did not turn up the exact free-choice collapse measurement. That
is only a negative search result. I may have missed a workshop paper or an
issue using different words.

## Prediction before running

I expect enum positions to collapse often at `top_p=0.9`, even after forced
steps are removed. I expect free strings to show a much lower rate. The mixed
schema should sit between them.

I wrote this prediction before the model run. The result is in
[`06-schema-breakdown.md`](06-schema-breakdown.md).
