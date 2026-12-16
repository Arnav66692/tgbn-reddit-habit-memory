# Habit Memory Ranker

Five independent CPU fits for [TGB tgbn-reddit v1](https://tgb.complexdatalab.com/docs/nodeprop/#tgbn-reddit). The model ranks 698 communities by combining a user's past participation shares, recurring visits, weekly patterns and community co-occurrence. It learns candidate gains with LightGBM.

| Split | TGB NDCG@10, mean ± sample SD | Dates | User queries |
|---|---:|---:|---:|
| Validation | 0.6052387144 ± 0.0000508731 | 83 | 562,526 |
| Test | 0.5909583183 ± 0.0001672421 | 77 | 517,845 |

These are locally measured scores. See the [TGB leaderboard](https://tgb.complexdatalab.com/docs/leader_nodeprop/#leaderboard-for-tgbn-reddit) for official listings.

**Feedback assumption.** A prediction uses earlier scored label vectors. No label at the current timestamp enters any prediction. This is the previous-label setting of [NAVIS Table 2](https://arxiv.org/html/2510.06940v1). When those labels are unavailable until later, the separate past-event control in the report gives a different comparison.

[Technical report](REPORT.md) · [Pre-test protocol](PROTOCOL.md) · [Model selection](evidence/selection.json) · [Five validation runs](evidence/validation_scores.json) · [Five test runs](evidence/test_scores.json)

## Verify the published evidence

From the root of a clean checkout, Python 3.12 is sufficient for the offline check.

```sh
python3.12 verify.py
```

This checks file hashes, matches the five model identities between splits and recomputes means and sample standard deviations from the five recorded scores. It does not download data or execute training. The [freeze record](FREEZE.json) and [pre-test commit](https://github.com/Arnav66692/tgbn-reddit-habit-memory/commit/548bd1b4e10365c886240862aa6be5264c6bfea5) document the inputs fixed before the test pass. The second commit adds only the results, documentation and offline verification files. A hash verifies integrity. It cannot independently establish wall-clock time.

## Reproduce validation

Use a 64-bit little-endian machine, a C++17 compiler, curl, Python 3.12 and the [pinned dependencies](requirements.txt). On macOS install the Xcode Command Line Tools and OpenMP runtime for LightGBM if missing. Allow 4 GiB of free memory and about 3 GiB of working disk after dependency installation. The optional control runs require extra space. The reference environment used Apple Clang 17 and Python 3.12.13 on an Apple M5 Max. See [environment details and package hashes](evidence/environment.json).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh reproduce.sh validation
python lock.py
```

The validation command fetches the unchanged official archive, checks its SHA-256, builds the memory library, runs synthetic tests and decodes only the development label prefix. It fits all five seeds on the training split and scores the validation dates. The launch script sets numerical libraries to one thread. Use standard Python with assertions enabled. Outputs are local under `data/`. See `data/fits.json` and `data/validation_scores.json`.

The lock check requires model and ranking hashes to agree with the reference run and numeric scores to agree within 1e-12. Compiler, architecture and numerical differences can prevent an exact match. If the check fails, compare the environment, hashes and validation diagnostics before attempting test. Keep the recorded lock intact.

## Reproduce the frozen test

Run once after validation and an exact lock match, with the same Python environment still active.

```sh
sh reproduce.sh test
```

This checks the lock, confirms that the full stream begins with the same development records, replays past feedback and scores the held-out dates without fitting. Compare `data/test_scores.json` with the [reference record](evidence/test_scores.json). No model selection uses this output. To explore the training and validation controls separately, see [optional comparisons](research/README.md).

## Source guide

- [prepare.py](prepare.py) checks official input parsing, edge masks and query scheduling.
- [habits.cpp](habits.cpp) and [feedback.py](feedback.py) maintain per-user histories and score a shortlist from completed dates.
- [samples.py](samples.py) and [ranker.py](ranker.py) construct normalized targets and fit the trees.
- [evaluate.py](evaluate.py) scores each full date before revealing feedback. [metric.py](metric.py) calls the official TGB evaluator and cross-checks every date.

## Data and AI disclosure

TGB distributes this dataset under CC BY-NC. This project is for noncommercial research. The repository contains no data rows, weights, per-user predictions or credentials. OpenAI Codex assisted with research, implementation, experiments, verification and writing. See [attribution and disclosure](ATTRIBUTION.md).
