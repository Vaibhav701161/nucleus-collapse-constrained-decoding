# 2026-07-29, getting the mask out

I started with the smallest schema I could check without trusting another
parser:

```json
{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}
```

For the compact form `{"a":12}`, my recognizer has ten states. It handles the
literal prefix, a minus sign, zero as a special integer state, non-zero digits,
the closing brace, and the stop token.

The first comparison looked bad. Every prefix differed by exactly 271 token
IDs. This took a while because the first real token choices looked right. The
Qwen model head has 151,936 rows while the tokenizer has 151,665 entries. I
had treated the 271 padded entries as empty byte strings, which made them
legal no-op tokens in my checker. XGrammar had masked them correctly.

After fixing that, the hand recognizer and XGrammar had zero mismatches at all
seven token prefixes. I then compared XGrammar with Outlines on the same
prefixes. That also gave zero mismatches. The check is run at the start of
`experiments/e1_run.py` and written into the result header.

This is still a small check. It covers integer syntax and model-head padding.
It does not establish agreement on nested objects, patterns, escapes, or
property order.

The Llama tokenizer found a second bug. Encoding `{"a":12}` at the start of a
sequence returns a SentencePiece token whose grammar bytes are actually
` {"`, with a leading space. The normal tokenizer decode hides that initial
space, so my prefix printout looked fine while XGrammar correctly rejected
the token in the no-whitespace test.

I now obtain the same text after a one-character marker and keep the suffix
whose grammar bytes exactly equal `{"a":12}`. With that tokenization, the hand
recognizer, XGrammar, and Outlines have zero mismatches at all seven prefixes
for both Qwen and TinyLlama. This is precisely the sort of tokenizer detail
the tiny check was meant to catch.
