# 2026-07-29, the forced-step problem

My first rough version counted every `k_cons == 1` as collapse. That makes the
answer mostly a count of JSON punctuation.

The code now stores `forced = n_allowed == 1` before looking at top-p. All
headline tables filter those rows out. Forced steps still stay in the raw
record because their fraction is useful for understanding jump-forward
decoding.

There is a second edge case. I expected an all-masked row filled with the
smallest float to behave like a row of negative infinity. It does not:

```text
softmax([-inf, -inf, -inf, -inf])       -> [nan, nan, nan, nan]
softmax([finfo.min, ... four times])    -> [0.25, 0.25, 0.25, 0.25]
```

The finite version silently restores every token. `src/metrics.py` checks for
an empty mask before either representation reaches softmax.
