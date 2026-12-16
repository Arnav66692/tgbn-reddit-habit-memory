# Optional development comparisons

The frozen result is reproduced by the root validation and test commands. These additional validation screens explain model selection. Run in the repository root with the same Python environment after validation. Keep the single-thread environment and use a build with both shared libraries.

```sh
. ./env.sh
c++ -std=c++17 -O3 -shared -fPIC research/memory.cpp -o data/memory.so
PYTHONPATH=. python research/alignment.py
python metric.py
PYTHONPATH=. python research/screen.py tree_1
PYTHONPATH=. python research/screen.py feedback_1
PYTHONPATH=. python research/screen.py feedback_2
```

The screen uses the original order of drawn queries, applying the stride before feature extraction to avoid writing multi-gigabyte validation caches. It fits only on training examples and reports shortlist NDCG@10 using the full ideal denominator. The held-out scores come from the unmodified TGB evaluator in the root evaluation script. The event model uses a separate memory. The two feedback models share retrieval and differ by the last 14 features. Model fingerprints and reference scores are in the [selection record](../evidence/selection.json).

The alignment diagnostic samples training queries every 116 dates and checks the fraction of target weight accounted for by events five to six days later. The last event window reaches into validation. Its output is aggregate evidence only, and no value from this check feeds the model. See [window measurements](../evidence/alignment.json).
