"""Truth serum scoring for a three-judge council with no ground truth.

Three judges review the same patch and answer whether it fixes the bug
(option 1) or not (option 0). Each also predicts how its peers will answer.
Two say no and expect nearly everyone to say no. One says yes and expects
40% of its peers to agree.

`score_bts` is Prelec's Bayesian Truth Serum. `score_rbts` is the Robust
variant of Witkowski and Parkes, built for councils as small as three. Both
reward the answer that is more common than the judges predicted.
"""

from __future__ import annotations

from brierbook import score_bts, score_rbts

REPORTS = [0, 0, 1]
PEER_PREDICTIONS = [[0.9, 0.1], [0.9, 0.1], [0.6, 0.4]]


def main() -> None:
    for name, scorer in (("score_bts", score_bts), ("score_rbts", score_rbts)):
        result = scorer(reports=REPORTS, peer_predictions=PEER_PREDICTIONS)
        print(
            f"{name:<10} winning_option={result.winning_option} "
            f"option_scores={[round(s, 4) for s in result.option_scores]} "
            f"judge_scores={[round(s, 4) for s in result.judge_scores]}"
        )


if __name__ == "__main__":
    main()
