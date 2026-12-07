# brierbook in one page

This page covers the problem `brierbook` solves, why it matters now, how the mechanism works and what it measurably does. Every number below comes from a command on this page, and each command is shown with its real output. Commands run from the repository root with the Python environment from the README's [Python build](../README.md#install--docs) active.

## The problem

When several model judges grade the same output, the usual ways to combine them are a majority vote or a plain average. Both treat every judge as an independent witness. Judges built on similar models, data or prompts can fail on the same cases. Three judges that share a blind spot then outvote one judge that is right, and the combined answer is wrong on exactly those cases.

Two things are missing from a vote. The first is a record of which judges have actually been right. The second is a measure of which judges are wrong together, so that a group of near copies counts as roughly one opinion.

## Why it matters now

Panels of model judges are a common way to make automated evaluation, review and agent approval more reliable than a single judge. A panel only adds evidence when its members fail on different cases. Adding a judge that fails like the others adds cost and false confidence. Ground truth also often arrives later than the decision, or never, so a panel needs a way to rank answers with no labels at all.

## The mechanism

`brierbook` keeps a persistent market over the judges. Each question is quoted, then settled when its outcome is known.

1. **Bankrolls from a proper scoring rule.** At settlement each judge gets a Brier or log score `s_i`. Its bankroll is multiplied by `exp(kelly_fraction x (s_i - s_bar))`, where `s_bar` is the weight-averaged score of the judges on that question, and it never drops below `bankroll_floor`. Judges that beat the pool gain weight and judges that trail it lose weight.
2. **A correlation discount.** Each settlement also records every judge's residual, its forecast minus the outcome. For each pair of judges the market tracks the correlation of their residuals and shrinks it toward zero by `n / (n + shrinkage_k)` for `n` shared questions. A judge's pooling weight is its bankroll divided by `1 + corr_penalty x` the sum of its positive correlations with the others. An optional mode (`use_cholesky=True`) solves a regularized correlation system instead.
3. **Log odds pooling.** The consensus is the weighted mean of the judges' log odds, mapped back to a probability. The market also reports `effective_n`, the number of independent judges the panel is worth.
4. **Truth serums for unlabeled questions.** `score_bts` (Prelec's Bayesian Truth Serum) and `score_rbts` (the Robust variant of Witkowski and Parkes, for panels as small as three) ask each judge for an answer and a prediction of how its peers will answer. They reward the answer that turns out more common than the judges predicted.

[how-it-works.md](./how-it-works.md) works each step by hand on the quickstart.

## Measured results

### Two copies and one calibrated judge

Two identical judges are wrong together on 12 of 24 settled questions. A third judge is calibrated. On a new question the copies say 0.90 and the calibrated judge says 0.15.

```sh
cargo run -q -p brierbook --example quickstart
```

Output:

```text
Consensus p_market=0.2363 effective_n=1.093 weights={"calibrated": 0.857153103827057, "clone_a": 0.07142344808647147, "clone_b": 0.07142344808647147}
BTS winning_option=1 option_scores=[-0.29351198213819807, 1.092783315958503]
```

An equal-weight average would quote 0.65. `brierbook` quotes 0.2363, gives the two copies 0.1428 of the weight together, and counts the three judges as 1.093 independent ones.

### A five-judge panel with a shared blind spot

The benchmark script simulates 600 questions. Three judges share a blind spot and are confidently wrong together on about 35% of them. One judge is calibrated but noisy. One deterministic check fires on about 45% of questions. The script prints its own runtime and wall time, which vary by machine, so this command filters those two lines out.

```sh
python benchmarks/bench_council_vs_majority.py | grep -v -e '^Runtime' -e '^Wall time'
```

Output:

```text
brierbook 5-Judge Council Benchmark (600 trials, 3 correlated blind-spot judges + 2 independent)
--------------------------------------------------------------------------
Aggregator                     Mean Brier    Mean LogLoss       Accuracy
--------------------------------------------------------------------------
brierbook (corr-LMSR)              0.1422          0.4369         82.17%
Equal-weight average               0.2159          0.6153         63.00%
Majority vote                      0.3700          0.5988         63.00%
--------------------------------------------------------------------------
Final bankrolls: det_signal=575.4, fast_cal=20.8, llm_a=5.0, llm_b=5.0, llm_c=5.0
Calibration (10-bin reliability over settled forecasts):
  llm_a        ECE 0.3180  MCE 0.9128  (600 obs)
  llm_b        ECE 0.3187  MCE 0.9119  (600 obs)
  llm_c        ECE 0.3462  MCE 0.9143  (600 obs)
  fast_cal     ECE 0.0302  MCE 0.1199  (600 obs)
  det_signal   ECE 0.0618  MCE 0.0700  (600 obs)
```

Mean Brier loss falls from 0.2159 for the equal-weight average to 0.1422, about 34% lower. Mean log loss falls from 0.6153 to 0.4369, and accuracy rises from 63.00% to 82.17%. The three judges with the shared blind spot end at the bankroll floor of 5.0, and their calibration reports show why, with expected calibration errors near 0.32 against 0.03 and 0.06 for the other two.

### Which part does the work

[`examples/council_ablation.py`](../examples/council_ablation.py) replays the same 600 questions with one part of the mechanism switched off at a time. The first column covers the first 50 questions, while bankrolls are still close to equal.

```sh
python examples/council_ablation.py
```

Output:

```text
benchmark settings             first 50 Brier 0.2148  all 600 Brier 0.1422  LogLoss 0.4369  Accuracy 82.17%
no correlation discount        first 50 Brier 0.2225  all 600 Brier 0.1432  LogLoss 0.4391  Accuracy 81.50%
no bankroll learning           first 50 Brier 0.2719  all 600 Brier 0.2266  LogLoss 0.6419  Accuracy 63.00%
benchmark settings, Cholesky   first 50 Brier 0.1555  all 600 Brier 0.1431  LogLoss 0.4289  Accuracy 79.50%
```

On this benchmark the bankroll does most of the work. Without it the mean Brier loss is 0.2266, worse than the plain average. Turning off the correlation discount costs little over all 600 questions (0.1422 against 0.1432) and more over the first 50 (0.2148 against 0.2225). Cholesky pooling is the strongest early, at 0.1555 over the first 50, and ends with a similar Brier loss, a lower log loss and lower accuracy. The correlation discount matters most before the scoring history has separated the judges, and the bankroll takes over once it has.

### Ranking answers with no ground truth

Three judges review a patch. Two say it does not fix the bug and expect nearly everyone to agree. One says it does and expects 40% of its peers to agree.

```sh
python examples/small_council_truth_serum.py
```

Output:

```text
score_bts  winning_option=1 option_scores=[-0.4228, 0.6758] judge_scores=[-0.4228, -0.4228, 0.6758]
score_rbts winning_option=1 option_scores=[-0.3962, -0.1725] judge_scores=[-0.3962, -0.3962, -0.1725]
```

Both serums rank the minority answer first. One in three judges gave it, more than the panel's predictions implied.

### Speed

The benchmark's `Runtime` line times only the `brierbook` calls through the Python bindings. Those are building the market, 600 quotes and 600 settlements over five judges, and the final reports. Seven runs on an Apple M3 Max that was shared with other jobs, with Python 3.12.7 and rustc 1.100.0, on 2026-12-03, gave a median of 4.77 ms, with the runs ranging from 3.09 to 15.57 ms. Timing varies by machine and load, so rerun it locally.

```sh
for i in 1 2 3 4 5 6 7; do python benchmarks/bench_council_vs_majority.py | sed -n 2p; done
```

## Limits

- The benchmark and the ablation are simulations from a seeded script, not real model judges. They show how the mechanism behaves on a known failure pattern.
- Correlations and bankrolls need settled questions. Before two shared settlements a pair's correlation is 0, and every judge starts with the same bankroll.
- The truth serums rank answers by how much more common they are than predicted. They do not prove an answer correct.
- `brierbook` does not call model judges. Forecasts and outcomes are inputs from the caller.

## Reproduce everything on this page

```sh
cargo run -q -p brierbook --example quickstart
python benchmarks/bench_council_vs_majority.py
python examples/council_ablation.py
python examples/small_council_truth_serum.py
```
