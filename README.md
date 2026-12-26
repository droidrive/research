# Droidrive Research

Droidrive research results, each with runnable Python code and measured results: CPU search and reranking with MiniLM and BGE, stopping AI coding agents that repeat a failing check, and predicting a drummer's next hit.

| Project | What it does | Main result | Folder |
| --- | --- | --- | --- |
| MiniLM long-document index | Search several parts of each document using a compact 4-bit index on disk. | Found the source article in the top ten for 670 of 800 English MLDR questions, up from 571 with a first-window FP32 index. | [Long-document index](minilm-long-index/) |
| MiniLM Python API reranker | Rerank eight candidate descriptions by grouping similarly sized inputs for CPU inference. | Median reranking time fell from 320 ms to 173 ms on one AVX2 CPU thread. | [Python API reranker](minilm-python-rerank/) |
| Lean Pilot | Stop an AI coding agent that keeps re-running the same failing check; the stop decisions come from gates proved in Lean 4. | On 10,031 held-out SWE-agent runs it stopped 3,802 repeated failures, 3.28 times as many as OpenHands' StuckDetector (1,160), with 37 false stops against 44. | [Lean Pilot](lean-pilot/) |
| Drum next-hit model | A 94,016-parameter model, released in this folder, that predicts when a drummer's next hit will come from the hits played so far. | On 4 drummers not used for training, the median timing error was 18.6 ms, 27.9% lower than repeating the last bar (25.8 ms). | [Drum next-hit model](drum-next-hit/) |
| BGE Small fast query | Search an existing BGE Small index with a faster English query encoder. | On one CPU thread, from raw query through ranking judged passages on English MIRACL dev, median wall time fell from 15.974 ms to 8.506 ms versus the publisher's twelve-layer ONNX model. Mean nDCG@10 fell from 0.808552 to 0.806657. | [BGE Small fast query](bge-small-en-v1.5-fast-query/), [weights on Hugging Face](https://huggingface.co/Droidrive/bge-small-en-v1.5-fast-query) |
| MiniLM fast query | Search an existing MiniLM article index with a four-layer query encoder. | On one AVX2 CPU, the median time from an English question to ranking all 1,988 articles fell by 26.4% compared with the official AVX2 model. We timed 64 held-out MIRACL questions on the shared pool of articles with positive passage judgments. | [MiniLM fast query](all-MiniLM-L6-v2-fast-query/), [weights on Hugging Face](https://huggingface.co/Droidrive/all-MiniLM-L6-v2-fast-query) |
| BGE base fast query | A six-layer English query encoder for an existing BGE base document index. | On one CPU thread, median time to rank judged passages was 45.6% lower than the publisher ONNX model on 128 timed questions. Mean nDCG@10 was 1.2% lower across all 640 questions. | [BGE base fast query](bge-base-en-v1.5-fast-query/), [weights on Hugging Face](https://huggingface.co/Droidrive/bge-base-en-v1.5-fast-query) |

Unless a folder has its own LICENSE file, everything here is released under the [MIT License](LICENSE).
