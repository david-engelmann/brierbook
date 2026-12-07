# How brierbook works, with numbers

This page works the two lines of the quickstart by hand. The first is the consensus on a 25th question after 24 settled ones. The second is the Bayesian Truth Serum poll. The Python block at the end of the page prints each result, and the steps in between can be checked with a calculator. The code is in [`crates/brierbook/src/lib.rs`](../crates/brierbook/src/lib.rs).

## The setup

Three judges forecast 24 yes or no questions. The truth alternates, yes on even questions and no on odd ones.

- `calibrated` says 0.88 when the answer is yes and 0.12 when it is no.
- `clone_a` and `clone_b` always say the same thing, 0.92 on every third question and 0.10 otherwise. That is wrong on 12 of the 24 questions.

The market uses `corr_penalty` 1.2, `shrinkage_k` 4.0 and Brier scoring.

## What the 24 settled questions leave behind

Each settlement scores every judge with the Brier rule and moves bankroll toward the better scores. After 24 questions the bankrolls and mean Brier losses are these.

| Judge | Bankroll | Mean Brier loss |
| :--- | ---: | ---: |
| `clone_a` | 23.17 | 0.4155 |
| `clone_b` | 23.17 | 0.4155 |
| `calibrated` | 257.05 | 0.0144 |

Each settlement also records every judge's residual, its forecast minus the outcome. The market tracks the correlation of each pair's residuals and shrinks it toward zero by n / (n + `shrinkage_k`), where n is the number of questions both judges answered.

- The clones' residuals are identical, so their raw correlation is 1. Shrunk over 24 questions it is 24 / 28 x 1 = 0.8571.
- `clone_a` and `calibrated` have a raw residual correlation of 0.7911, which shrinks to 24 / 28 x 0.7911 = 0.6781.

## The consensus on question 25

A judge's weight is its bankroll divided by 1 + `corr_penalty` times the sum of its positive correlations with the other judges.

- Each clone gets 23.17 / (1 + 1.2 x (0.8571 + 0.6781)) = 23.17 / 2.8423 = 8.152.
- `calibrated` gets 257.05 / (1 + 1.2 x (0.6781 + 0.6781)) = 257.05 / 2.6275 = 97.833.

The weights sum to 114.137. As shares that is 0.0714 for each clone and 0.8572 for `calibrated`, the `weights` the quickstart prints.

On question 25 the clones say 0.90 and `calibrated` says 0.15. The market averages log odds with those weights. The log odds of 0.90 is 2.1972 and of 0.15 is -1.7346.

theta = (2 x 8.152 x 2.1972 + 97.833 x (-1.7346)) / 114.137 = (35.824 - 169.701) / 114.137 = -1.1730

The consensus is 1 / (1 + e^1.1730) = 1 / (1 + 3.2315) = 0.2363. An equal-weight average of the three forecasts would be (0.90 + 0.90 + 0.15) / 3 = 0.65.

`effective_n` counts how many independent judges the council is worth. With bankroll shares u (0.0764 for each clone, 0.8473 for `calibrated`), it is 1 divided by the sum over every ordered pair of u_i x u_j x max(0, rho_ij), where a judge's correlation with itself is 1.

- Each judge with itself gives 2 x 0.0764^2 + 0.8473^2 = 0.7295.
- The two clones with each other give 2 x 0.0764^2 x 0.8571 = 0.0100.
- Each clone with `calibrated` gives 4 x 0.0764 x 0.8473 x 0.6781 = 0.1755.

The sum is 0.9150, so `effective_n` is 1 / 0.9150 = 1.093. Three judges are worth about one.

## The truth serum poll

Five judges answer a question with two options and no known answer. Four pick option 0 and predict that 95% of peers will pick 0 and 5% will pick 1. One picks option 1 and predicts 80% and 20%.

The actual shares are 0.8 for option 0 and 0.2 for option 1. The predicted shares are the geometric means of the five predictions, normalized to sum to 1. For option 0 that is (0.95^4 x 0.80)^(1/5) = 0.9179, and for option 1 it is (0.05^4 x 0.20)^(1/5) = 0.0660. Normalized, the predicted shares are 0.9329 and 0.0671.

A judge's information score is the log of its option's actual share over its predicted share.

- Option 0 gives ln(0.8 / 0.9329) = -0.1537.
- Option 1 gives ln(0.2 / 0.0671) = 1.0928.

Option 1 is surprisingly common. It was picked more often than the judges predicted.

A judge's prediction score rewards predicting the actual shares. It is the sum over options of the actual share times the log of the judge's prediction over that share.

- A majority judge gets 0.8 x ln(0.95 / 0.8) + 0.2 x ln(0.05 / 0.2) = 0.1375 - 0.2773 = -0.1398.
- The minority judge predicted 0.8 and 0.2 exactly, so it gets 0.

Each option's score is the mean total score of the judges who picked it. Option 0 gets -0.1537 - 0.1398 = -0.2935, and option 1 gets 1.0928. Option 1 wins.

## Check it yourself

With the environment from the README's [Python build](../README.md#install--docs) active, this block prints each result above.

```python
import math
from brierbook import Market, score_bts

judges = ["clone_a", "clone_b", "calibrated"]
market = Market(judges=judges, kelly_fraction=0.25, corr_penalty=1.2, shrinkage_k=4.0, scoring_rule="brier")
for m in range(24):
    y = 1 if m % 2 == 0 else 0
    p_clone = 0.92 if m % 3 == 0 else 0.10
    market.quote(f"m_{m}", {"clone_a": p_clone, "clone_b": p_clone, "calibrated": 0.88 if y == 1 else 0.12})
    market.settle(f"m_{m}", y)

stats = market.judge_stats()
for j in judges:
    print(f"{j:<10} bankroll {stats[j].bankroll:7.2f}  mean Brier loss {stats[j].mean_brier_loss:.4f}")
print(f"rho(clone_a, clone_b) {market.residual_correlation('clone_a', 'clone_b'):.4f}")
print(f"rho(clone_a, calibrated) {market.residual_correlation('clone_a', 'calibrated'):.4f}")

probe = {"clone_a": 0.90, "clone_b": 0.90, "calibrated": 0.15}
q = market.quote("probe", probe)
raw = {j: stats[j].effective_weight for j in judges}
theta = sum(raw[j] * math.log(probe[j] / (1 - probe[j])) for j in judges) / sum(raw.values())
print("raw weights", {j: round(w, 3) for j, w in raw.items()})
print(f"theta {theta:.4f}  sigmoid {1 / (1 + math.exp(-theta)):.4f}  p_market {q.p_market:.4f}  effective_n {q.effective_n:.4f}")

bts = score_bts(reports=[0, 0, 0, 0, 1], peer_predictions=[[0.95, 0.05]] * 4 + [[0.80, 0.20]])
print("information", [round(s, 4) for s in bts.information_scores])
print("prediction ", [round(s, 4) + 0.0 for s in bts.prediction_scores])
print("option_scores", [round(s, 4) for s in bts.option_scores], "winning_option", bts.winning_option)
```

Output:

```text
clone_a    bankroll   23.17  mean Brier loss 0.4155
clone_b    bankroll   23.17  mean Brier loss 0.4155
calibrated bankroll  257.05  mean Brier loss 0.0144
rho(clone_a, clone_b) 0.8571
rho(clone_a, calibrated) 0.6781
raw weights {'clone_a': 8.152, 'clone_b': 8.152, 'calibrated': 97.833}
theta -1.1730  sigmoid 0.2363  p_market 0.2363  effective_n 1.0929
information [-0.1537, -0.1537, -0.1537, -0.1537, 1.0928]
prediction  [-0.1398, -0.1398, -0.1398, -0.1398, 0.0]
option_scores [-0.2935, 1.0928] winning_option 1
```
