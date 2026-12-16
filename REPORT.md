# Habit Memory Ranker for tgbn-reddit

**Technical report · December 2026 · Noncommercial research**

Can a model tell an enduring interest from a one-day spike? We combine decayed community shares, visit frequency, weekly patterns and community co-occurrence. A small boosted-tree model estimates the gain of placing each of 16 candidates near the top of the ranking. We use the previous-label streaming setting of TGB. The experiment requires the preceding date's target distribution to be available before the next prediction.

## Main result

Across five independent fits, the model achieved **0.590958 test NDCG@10** and **0.605239 validation NDCG@10**. Relative to NAVIS at 0.569 test and 0.584 validation on the [public board](https://tgb.complexdatalab.com/docs/leader_nodeprop/#leaderboard-for-tgbn-reddit) on December 16, 2026 UTC, the differences were +0.021958 and +0.021239. The reference values are rounded. These are local measurements and a comparison with the published scores. TGB controls acceptance and ranking.

| Seed | Validation | Test |
|---:|---:|---:|
| 17 | 0.6052119201 | 0.5908674722 |
| 43 | 0.6051817242 | 0.5908393033 |
| 79 | 0.6053173958 | 0.5912495486 |
| 131 | 0.6052317087 | 0.5909434838 |
| 211 | 0.6052508235 | 0.5908917835 |
| **Mean** | **0.6052387144** | **0.5909583183** |
| Sample SD | 0.0000508731 | 0.0001672421 |
| Dates | 83 | 77 |
| User queries | 562,526 | 517,845 |

[Full validation record](evidence/validation_scores.json) · [Full test record](evidence/test_scores.json) · [Five fits](evidence/fits.json) · [Protocol](PROTOCOL.md)

## Experiment

A user may spend one day in a single discussion or return to the same community across months. How much can a ranker gain by separating those cases? We evaluate on tgbn-reddit v1 under the [TGB rules](https://tgb.complexdatalab.com/docs/leader_rules/) and [node-property leaderboard](https://tgb.complexdatalab.com/docs/leader_nodeprop/#leaderboard-for-tgbn-reddit). The task assigns a distribution over 698 communities to each queried user. TGB computes NDCG@10 across that full vocabulary.

### When information becomes available

We use the previous-ground-truth-vector setting in [NAVIS, Table 2](https://arxiv.org/html/2510.06940v1). The [organizer moving average](https://github.com/shenyangHuang/TGB/blob/main/examples/nodeproppred/tgbn-reddit/moving_average.py) updates its state with each scored target. We wait until **all users and all five runs** have been scored at a date, then let the completed batch update a deterministic memory. At prediction time, the only current inputs are the query time and the user indices. The ranker uses neither edge messages nor information from the other users being queried on that date. The fitted trees never change.

The [official description](https://tgb.complexdatalab.com/docs/nodeprop/) concerns participation over the upcoming week. Feedback availability here follows the released label timestamps. In a [timing diagnostic](evidence/alignment.json) on nine sampled training dates, the eight dates after the first had essentially all target weight on communities with an interaction five to six days after the query. The last such window includes validation events. These windows were used solely to interpret the task. The [upstream construction script](https://github.com/shenyangHuang/TGB/blob/main/tgb/datasets/dataset_scripts/tgbn-reddit.py) advances the label date as it aggregates. In a deployment, a community distribution derived from future activity may be unavailable immediately. The measurement applies to the benchmark's streaming feedback convention. We include a separate, stricter event-only comparison to make that distinction visible.

### Splits and evaluation

The official archive has 27,174,118 edges and 11,068 users. We assign compact indices by first appearance with the official offset removed for user arrays. We check the real first 10,000 edges and first 5,000 label records against the package parsers. The TGB split masks on edge times yield 19,021,884 training, 4,076,118 validation and 4,076,116 test edges. Each mask is a contiguous slice. Last edge timestamps are 1279485232, 1286653870 and 1293839997, respectively. We use the organizer's 200-event batches, including short final batches, with a strict crossing of the next label time. Development uses only the training and validation label prefix. We do not allocate the historical dense user-by-subreddit label table. One date's dense float32 truth matrix suffices.

Give the 16 ordered candidates scores 16 through 1 and assign zero to the other 682 classes. Each date is scored once per fitted model by the unmodified py-tgb 2.3.0 node Evaluator with metric ndcg. The 10 highest predictions have distinct scores. A separate implementation checks the result to absolute tolerance 1e-10 on each batch. Compute an unweighted mean over dates, then a mean and sample standard deviation across the five fits. This follows the [0.8.0 averaging correction](https://tgb.complexdatalab.com/docs/update/). The reported standard deviation measures training randomness only.

## Method

### Personal histories and retrieval

For each prior label date and user, let y be the observed nonnegative share of one community. A missing user contributes no vector. For each user and community store three sums over prior dates, of y, its square root and the indicator of positive y. Each contribution from a date g days before the latest completed date is multiplied by 2 raised to the power −g/h. Half-lives h in days are 1.5, 5, 14, 42 and 126. For each h also track the decayed count A of dates on which the user received a label. Divide the weighted mixture of 0.68 times share, 0.22 times root share and 0.10 times presence sums by A + 0.25. Mix the five resulting values with coefficients 0.22, 0.30, 0.26, 0.15 and 0.07, in ascending half-life order. Add 0.09 times the population share of the community, computed from 5-day decayed sums across all users. These coefficients were fixed during development.

For example, a community with share 0.25 on both of two completed dates has two presence contributions and two square-root contributions of 0.5. A community with share 0.50 on only one of those dates has the same total share before decay, one presence contribution and one square-root contribution of about 0.71. The learner can favor the recurring pattern or the recent burst.

Rank the user's previously observed communities and the 16 most popular unseen communities by this score. This gives the same top 16 as scoring the full vocabulary because an unseen item receives only the popularity term. Ties favor the lower internal community index. A user without history gets a shortlist based on population activity. The trees can still reorder it. A previously unobserved community has no individual prior. The shortlist limits the possible recall of niche and newly popular communities.

### Scoring candidates

Each candidate has the same feature definition. The retrieval score, rank and ratio to the top candidate capture relative strength. Other inputs include user activity, breadth of interests, share history, streaks, time since prior participation, recurrence over 3, 7, 14 and 32 days, matching-weekday visits, and sums that decay only on active days. The model also observes an exponential moving average with update weight 1/7 on the user’s active dates, population reach, new visitors, share per visitor and changes in these quantities across time scales. All are computed from past labels. The feature names and exact order are in [feedback.py](feedback.py), with the arithmetic in [habits.cpp](habits.cpp). For compact storage and identical prediction-time rounding, cap nonnegative features at 65,504, cast to binary16, then promote to binary32 for LightGBM.

The extended model adds 14 features. Its population matrix B[i,j] accumulates the share of j in feedback vectors where i was present, using 42-day half-life decay. Divide by the similarly decayed audience count for i plus 20 to get a smoothed conditional share. For a candidate j, consider the other previously seen members i of the shortlist. Compute the mean conditional share weighted by retrieval score, the mean in the opposite direction, the largest conditional share, a separate mean using shares from the latest active date, and a ratio of the first mean to population share. The remaining nine features summarize visits per day since adoption, mean streak length, age relative to adoption density, last-active share, participation two dates ago and four short-to-long population ratios. The comparison tests the entire extension together and cannot isolate any single feature.

The persistent state uses sparse histories for observed user–community pairs and a flat integer lookup table. It also holds the population matrix, current per-user summaries and an age-decay lookup. Index lookup is constant time. The co-occurrence update is quadratic in the number of positive items for one user on one date, plus one decay pass over the 698 × 698 matrix per date. The ranker evaluates only 16 rows per user, with exact full-vocabulary scoring afterward.

For training user u at time t, define I as the ideal discounted cumulative gain of the entire target vector, using discounts 1/log2(r+1) for ranks r from 1 to 10. A candidate with share y has target q = y / I. We minimize the sum of fractional binary cross-entropies −q log p − (1−q) log(1−p) over the retrieved candidates, where p is the sigmoid of the candidate logit. All 16 candidates participate, including those with zero gain. The target is bounded by one because the largest share receives unit discount in the ideal order. For a fixed query, the expected NDCG of any ordering is the sum of the expected normalized gains at those ranks times decreasing discounts. Thus ordering by predicted normalized gain targets that metric directly within the shortlist. At inference we sort raw logits, retaining retrieval order for ties.

### Fitting

Use zero-based training dates 42 through 920 out of 929. This allows an initial history and an eight-date gap before validation. A NumPy generator seeded with 20261215 draws 180 query users without replacement per included date. Retain every second sampled query starting at the first, giving 79,110 queries and 1,265,760 training rows. The five tree ensembles independently subsample rows and columns through LightGBM seeds 17, 43, 79, 131 and 211. We use 31 leaves, a minimum of 300 examples per leaf, learning rate 0.1, L2 regularization 3, bin limit 127, 0.8 row sampling on each tree and 0.78 feature sampling. We force deterministic single-thread column-wise training. Each fit is evaluated separately, without combining model outputs.

## Validation and selection

We compared an exponential moving average with update weight 1/7, direct rankings from decayed histories, a strictly past-event model and two prior-label models. The event control ignores current and future edges, including any edges at exactly the query time. It tracks event counts, daily shares and distinct active days. Its time scales were 2, 7, 21, 60 and 180 days. The label method uses 1.5, 5, 14, 42 and 126 days. Both retrieval methods take 16 candidates. See the [comparison code](research/README.md).

| Validation method | First 42 dates | Last 41 dates | All 83 |
|---|---:|---:|---:|
| Moving average | 0.5792388 | 0.5688282 | 0.5740962 |
| Event retrieval | 0.5821658 | 0.5685834 | 0.5754564 |
| Label retrieval | 0.5956039 | 0.5848281 | 0.5902809 |
| Habit Memory Ranker | 0.6105749 | 0.5997723 | 0.6052387 |

The moving average uses all 698 classes and matches the displayed TGB baseline after rounding. The retrieval scores order the shortlisted items without a learned correction. Their denominator uses the full target. The learned row averages all five fits, and the gain over moving average is +0.031142 overall.

The screen below uses seed 17, a single 144-round fit per family, with intermediate checkpoints evaluated on all 83 validation dates. The [selection record](evidence/selection.json) contains the individual decay controls, temporal halves, parameters, model hashes, memory and times. Individual decay controls reorder the same shortlist. The diagnostic coverage ceiling in that file allows a perfect ordering of the retrieved items, and is never used to make predictions.

| Feature family | 32 rounds | 64 rounds | 96 rounds | 144 rounds |
|---|---:|---:|---:|---:|
| Event history, 98 features | 0.5814835 | 0.5829241 | 0.5834828 | 0.5836217 |
| Earlier labels, 94 features | 0.6025468 | 0.6042096 | 0.6047023 | 0.6048822 |
| Earlier labels, 108 features | 0.6031651 | 0.6045546 | 0.6050707 | 0.6052119 |

The 108-feature model improves on the 94-feature model by 0.0003298 at 144 rounds. It met the 0.0002 selection threshold and improved both halves. This small difference is a one-seed comparison. Most of the validation difference from the event-only model accompanies the switch to previous-label feedback. The event and label models also differ in their feature construction, so these numbers cannot isolate the effect of changing the available information. No hyperparameters were selected on test.

## Reproduction and checks

We froze the [protocol, sources, models and validation evidence](FREEZE.json) before the single test pass. We report all five runs. The official scorer and an independent implementation agreed within 1e-10 on each of 800 full date-by-model evaluations. The validation score of the seed-17 clean fit agrees with its screening score within 1e-6. The data parser verified the training and validation prefix of the final stream element by element across every structured field. Model hashes were checked before and after scoring. The five fits have distinct model hashes and distinct ranking hashes on each split. Checks also cover cold starts, delayed recurrence, direct dense retrieval, invalid timestamps, duplicates, tied scores and batch boundaries.

The [environment record](evidence/environment.json) describes the Apple M5 Max, 64 GiB host, Python 3.12.13, Apple Clang 17, LightGBM 4.6.0, scikit-learn 1.10.0 and py-tgb 2.3.0. All computations used one CPU thread and no accelerator. Each model has 144 trees, 4,464 leaf predictions and 4,320 split thresholds, giving 8,784 learned numeric values. The count excludes discrete split-feature choices, tree structure and streaming state.

| Phase | Elapsed seconds | Peak resident MiB |
|---|---:|---:|
| Training feature preparation | 39.1 | 880.3 |
| Five fits, sum of per-fit times | 1166.4 | 1286.9 |
| Official validation, five models | 1659.7 | 752.1 |
| Official test, five models | 2485.3 | 909.2 |

The timings are wall time on a shared machine. Individual fits took 144.3 to 335.1 seconds. The deterministic memory was replayed once per split and shared across the five fitted models. These phase measurements exclude downloads, compilation and raw parsing. The validation pass was restarted after an interruption, using the same saved models. The table includes only the completed pass. No test data was scored before the lock.

## Limitations and disclosure

The measurement assumes prompt access to previously scored labels. The event-only model is a more relevant comparison when feedback is delayed. New communities outside the shortlist cannot enter the final ranking, and the reported run-to-run variability does not measure uncertainty over datasets or future dates. The comparison has no independent replication or organizer confirmation.

This work uses only the released TGB data. OpenAI Codex assisted throughout research, implementation, experimentation, verification and writing. No AI model or external corpus provided training inputs. See [attribution, license scope and disclosure](ATTRIBUTION.md) and [reproduction instructions](README.md).
