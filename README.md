# Droidrive Research

CPU search and reranking experiments with MiniLM, with runnable Python examples and benchmark results.

| Project | What it does | Main result | Folder |
| --- | --- | --- | --- |
| MiniLM long-document index | Search several parts of each document using a compact 4-bit index on disk. | Found the source article in the top ten for 670 of 800 English MLDR questions, up from 571 with a first-window FP32 index. | [Long-document index](minilm-long-index/) |
| MiniLM Python API reranker | Rerank eight candidate descriptions by grouping similarly sized inputs for CPU inference. | Median reranking time fell from 320 ms to 173 ms on one AVX2 CPU thread. | [Python API reranker](minilm-python-rerank/) |

Unless a folder has its own LICENSE file, everything here is released under the [MIT License](LICENSE).
