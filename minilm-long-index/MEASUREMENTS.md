# MiniLM long-document index measurements

## English MLDR

The benchmark used generated English questions about Wikipedia articles. Development used 200 questions and their 200 source articles. The held-out test used 800 questions and their 800 source articles. Every question ranked all articles in its split and only its source article earned credit. Recall@10 is the fraction of questions whose source appears in the top ten. For that source, nDCG@10 is 1/log₂(rank + 1) at ranks 1–10 and zero otherwise. All rankings completed.

All five methods used the same pinned `sentence-transformers/all-MiniLM-L6-v2` encoder on one CPU host with one thread. The software was Python 3.12, NumPy 2.4.6, PyTorch 2.4.1 CPU, Transformers 4.45.2, Tokenizers 0.20.3, and safetensors 0.7.0. The first-window and both-ends controls store FP32 vectors. The other three methods store the same six windows at FP32, int8, or int4 precision. Each window and query has room for 254 content tokens plus two special tokens.

Timings include query tokenization and encoding, scoring every window, and ranking all documents with the index already open. After three warmups, the first 48 questions per split were timed in five passes, giving 240 calls per method. The 95th percentile is the 228th sorted call.

| Split | Method | Top 1 | Top 10 | Mean nDCG@10 | Index file bytes | Loaded vector bytes | Median / p95 elapsed ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | First window FP32 | 133 | 170 | 0.751594 | 311,889 | 307,200 | 14.535 / 18.217 |
| Development | Both ends FP32 | 136 | 172 | 0.765497 | 619,889 | 614,400 | 14.594 / 17.917 |
| Development | Six windows FP32 | 155 | 182 | 0.845337 | 1,851,889 | 1,843,200 | 14.706 / 18.287 |
| Development | Six windows int8 | 155 | 182 | 0.845337 | 474,289 | 1,843,200 | 14.417 / 18.383 |
| Development | Six windows int4 | 154 | 182 | 0.842331 | 267,889 | 1,843,200 | 14.721 / 18.768 |
| Test | First window FP32 | 406 | 571 | 0.605228 | 1,247,464 | 1,228,800 | 14.002 / 17.582 |
| Test | Both ends FP32 | 407 | 587 | 0.616507 | 2,479,464 | 2,457,600 | 14.108 / 17.821 |
| Test | Six windows FP32 | 503 | 666 | 0.732016 | 7,407,464 | 7,372,800 | 14.803 / 18.566 |
| Test | Six windows int8 | 504 | 666 | 0.732410 | 1,897,064 | 7,372,800 | 15.094 / 18.835 |
| Test | Six windows int4 | 506 | 670 | 0.734796 | 1,071,464 | 7,372,800 | 14.525 / 18.173 |

The test results below subtract each control from int4. The 95% intervals are the 2.5th and 97.5th percentiles of 10,000 paired bootstrap resamples of questions, conditional on the fixed article set. The five timing samples per question stay together. The latency comparison is the difference between pooled medians.

| Test control | Mean nDCG@10 difference [95% interval] | Recall@10 difference [95% interval] | Median ms difference [95% interval] |
| --- | --- | --- | --- |
| First window FP32 | +0.129568 [+0.107008, +0.152452] | +0.123750 [+0.097500, +0.150000] | +0.523 [+0.389, +0.735] |
| Both ends FP32 | +0.118290 [+0.097266, +0.139804] | +0.103750 [+0.078750, +0.128750] | +0.418 [+0.280, +0.619] |
| Six windows FP32 | +0.002780 [−0.000975, +0.006687] | +0.005000 [−0.001250, +0.012500] | −0.278 [−0.464, −0.074] |
| Six windows int8 | +0.002386 [−0.001212, +0.006229] | +0.005000 [−0.001250, +0.012500] | −0.569 [−0.765, −0.340] |

The two same-window quality comparisons have intervals that include zero. Loaded vector bytes count the FP32 vector array alone. Document IDs, offsets, and model memory are additional. Building the benchmark indexes required shared tokenization and encoding of 4,800 windows. Tokenization took 25.133 seconds and encoding took 440.018 seconds in 300 batches of 16. A standalone baseline build was unmeasured. Opening the int4 index took 8.451 ms in one observation, compared with 1.974 ms for the first-window index.

## Human-written questions

A separate English MIRACL development check used 320 human-written questions and a fixed set of 713 articles. The collection was the union of parent articles with at least one passage judged relevant for any of the questions. Each article earned credit once per question if it contained a passage judged relevant to that question. All methods completed all questions.

Mean binary nDCG@10 was 0.923300 with first-window FP32 and 0.948758 with up to six int4 windows. The paired gain was 0.025459 with a 95% interval of [0.012113, 0.039256] from 10,000 paired question draws over the fixed article set. The gain fell below the 0.050 target. The labels were at passage level, and full Wikipedia retrieval and answer localization were outside both evaluations.
