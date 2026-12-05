# Decision-focused learning (Stage 3 U09): the comparison and the finding

Part 1 built the machinery: regret defined as the realised value of
the feasible hindsight-optimal squad minus the realised value of
the predicted squad, four chronologically separated decision
episodes on the frozen U04 fixture (40 players, 12 matches;
episodes ep01–ep04, digest `ff450caffa194eb2`), and the reranking
baselines. This note records what part 2 measured on the held-out
test episodes (ep03, ep04), and what it did not run.

## The comparison

Every candidate was fitted on the two training episodes only and
measured on the two test episodes, through the same paired harness
and the same exact MILP, at budgets 300,000 and 500,000. Full
numbers are frozen in `runs/u09_part2_comparison.json`.

| policy | mean test regret | mean realised VAEP | paired regret vs incumbent |
| --- | --- | --- | --- |
| pairwise ranker | 5.32 | 23.35 | -5.46 [-7.32, -3.60] |
| group mean | 8.66 | 20.01 | -2.12 [-2.90, -1.27] |
| reshrink k=90 | 10.05 | 18.62 | -0.73 [-0.91, -0.55] |
| incumbent | 10.78 | 17.88 | — |
| group blend 0.25 | 10.78 | 17.88 | 0.00 [0.00, 0.00] |
| group blend 0.5 / 0.75, reshrink k=2700 | 10.88 | 17.79 | +0.10 [0.00, 0.19] |

The pairwise ranker, fitted on the two training episodes and
applied as a pure rerank, also separates from the group mean:
-3.34 [-4.69, -1.98]. The oracle value on the test episodes is
28.67, so the ranker still leaves 5.32 of value on the table; the
gap is halved, not closed. Solver time is unchanged by policy
(mean about 0.008 seconds per squad, max 0.011): inference keeps
exact feasibility through the nominal MILP, and no policy wins by
picking an easier squad.

Per match group, the ranker beats the incumbent on both test
episodes (ep03: regret 5.83 vs 9.43; ep04: 4.81 vs 12.13). By
exposure stratum, the ranker's gain comes from the mid-exposure
tercile (mean realised 16.28 of the oracle's 17.61, against the
incumbent's 6.84), while it realises less than the incumbent in
the high-exposure tercile (5.81 vs 9.78 of the oracle's 10.12):
it wins by trusting durable mid-exposure players the incumbent
under-rates, not by chasing the most-played names.

## The finding: prediction error does not rank squad decisions

Two policies show the discrepancy the contract asks to be
published. The group-mean policy carries worse per-90 prediction
error than the incumbent (MSE 0.1118 vs 0.1044) and better regret
(8.66 vs 10.78). Reshrinkage at k=90 shows the same pattern on a
smaller scale (error 0.1216, regret 10.05). And the pairwise
ranker is a pure rerank, so its per-90 prediction error is
identical to the incumbent's (0.1044) while its regret is half the
incumbent's. A probability-level Brier score is not the operative
error here — these policies forecast VAEP totals, not goal
probabilities — so the discrepancy is stated on the per-90 MSE the
harness measures; the conclusion is the contract's: a better
per-player error does not translate into a better squad, and a
worse one does not imply a worse squad. Optimising the forecast
and optimising the decision are different objectives, and on these
episodes they disagree.

## What was not run: SPO+ and the data gate

The structured-loss comparison (SPO+, step 4 of the contract) was
not run on these episodes, and that is a finding, not a gap in the
work. SPO+ contributes one loss term per whole decision, unlike
pairwise ranking, which learns from hundreds of player pairs per
episode. Two training episodes at two budgets give four training
decisions for a three-feature model; the gate in
`src/effc/research/spo_plus.py` requires at least ten decisions
and three per feature, and fails on both counts. Fitting SPO+ on
four decisions would be fitting noise, so no SPO+ policy was
fitted on the real episodes.

The SPO+ machinery itself is implemented and verified: the loss,
its subgradient, and the linear trainer are tested on synthetic
decision instances (the surrogate upper-bounds the true SPO loss,
is zero for a perfect forecast, and its subgradient matches a
central difference), and the learner fits end to end on synthetic
episodes where data does suffice. The comparison runs once more
episodes exist.

## Caveats

The test evidence is two episodes, four paired episode-budget
rows. The paired intervals exclude zero where stated, but the
finding rests on two later decisions on one small fixture, not a
large sample: the ranker's train-selection gain (mean regret 3.31
on one validation episode) partly carried over (5.32 on test), and
whether it carries further is an open question for more episodes.
Nothing here is a claim about leagues or seasons outside the
fixture, and no model is promoted: the ranker is a measured
policy, not a shipped rating.
