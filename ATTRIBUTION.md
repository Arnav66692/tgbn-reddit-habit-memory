# Attribution and scope

- [Temporal Graph Benchmark](https://tgb.complexdatalab.com/docs/nodeprop/) distributes tgbn-reddit under an Attribution–NonCommercial license (CC BY-NC). This work is noncommercial research. Obtain the unchanged data from TGB. Consult its license and attribution requirements before any reuse. No part of the dataset is redistributed here.
- A. Nadiri and F. W. Takes, “A large-scale temporal analysis of user lifespan durability on the reddit social media platform,” The Web Conference Companion, 2022, pp. 677–685. This is the source cited by the TGB dataset page.
- S. Huang et al., [Temporal Graph Benchmark for Machine Learning on Temporal Graphs](https://proceedings.neurips.cc/paper_files/paper/2023/hash/066b98e63313162f6562b35962671288-Abstract-Datasets_and_Benchmarks.html), NeurIPS 2023. We used [py-tgb 2.3.0](https://pypi.org/project/py-tgb/2.3.0/) and followed the [organizer example](https://github.com/shenyangHuang/TGB/blob/main/examples/nodeproppred/tgbn-reddit/moving_average.py) for the streaming control.
- [NAVIS, Table 2](https://arxiv.org/html/2510.06940v1) provides context for the previous-label comparison. [Genre Memory Ranker](https://github.com/Arnav66692/tgbn-genre-memory) informed the bounded-memory evaluation and multi-timescale retrieval approach. Neither model supplied weights or predictions.
- The tree learner uses [LightGBM](https://github.com/microsoft/LightGBM). Its dependencies and the benchmark package retain their own licenses.

## AI disclosure

OpenAI Codex performed the literature and rules review, designed and implemented the models, ran local experiments and checks, and drafted the documentation. No AI service supplied labels, embeddings, pretrained weights or predictions to the evaluated model. No independent human replication or organizer endorsement is asserted.
