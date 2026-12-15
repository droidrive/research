# MiniLM Python API reranker

Rerank Python API descriptions on CPU by splitting eight query–description pairs into batches of similar token lengths.

![Median reranking time was 319.797 ms for one FP32 batch, 225.315 ms for sorted FP32 4+4, 172.998 ms for the proposed split, and 233.072 ms for official AVX2 ONNX.](images/python-median.png)

## Install

From this folder, run this with Python 3.10 or later.

```sh
pip install -r requirements.txt
```

## Quick start

Run the following in Python from this folder, or run `python example.py`. The first nonempty request downloads the pinned revision of `cross-encoder/ms-marco-MiniLM-L6-v2` from Hugging Face.

```python
import torch
from rerank import rank

torch.set_num_threads(1)
descriptions = [
    "Turn on the moonbase greenhouse lamps for the next growing cycle.",
    "Reserve a docking port for an arriving cargo shuttle.",
    "Send the weekly rover maintenance report to the ground crew.",
    "List the measured ice samples stored in the lab freezer.",
]
scores, order = rank("reserve_shuttle_dock", descriptions)
for index in order:
    print(round(scores[index], 3), descriptions[index])
```

The return values are raw scores in input order and zero-based indices in descending score order. Ties keep the original order. Exactly eight descriptions use the measured batching strategy. Other nonempty inputs use one padded batch, including the four fictional descriptions above. An empty list returns two empty lists without loading the model.

## What you get

The CPython documentation test scored 512 queries against eight descriptions each. Latency covers raw text through ranking on one AVX2 CPU thread, after model setup and candidate retrieval.

| Test metric | One FP32 batch | Length-based FP32 batches |
| --- | ---: | ---: |
| Median elapsed time | 319.797 ms | 172.998 ms |
| 95th-percentile elapsed time | 527.487 ms | 303.525 ms |
| Mean reciprocal rank | 0.610886 | 0.610886 |

## When not to use it

- If startup time or disk footprint dominates, the publisher's AVX2 ONNX export used 24.15 MB of required files versus 91.82 MB and took 0.319 s to set up versus 2.136 s, excluding common runtime setup.
- If you usually supply a different number of candidates, the speedup was measured for exactly eight. Long pairs are truncated to 192 tokens, and small score changes can reorder near ties compared with one-batch FP32.

## How it works

The runner tokenizes the pairs once, sorts them by length, and chooses one to four batches by minimizing padded token slots plus a penalty of 32 slots per extra model call. The same FP32 classifier scores each batch, and the runner restores the scores to input order before ranking.

[Measurements](MEASUREMENTS.md)

## License

Droidrive's code is [MIT-licensed](../LICENSE). The separately downloaded model is Apache-2.0 per its [Hugging Face model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
