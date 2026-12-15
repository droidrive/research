# MiniLM Python API reranker measurements

## Data and machine

The task paired a CPython 3.12.3 public API name with its description among eight candidates. Each group of eight descriptions supplied eight questions, one for each API name. The development sample used 48 groups (384 questions). The held-out test used 64 groups (512 questions) from disjoint packages, after excluding duplicates from development.

All paths ran sequentially on one Linux x86-64 AVX2 CPU host with one intra-op and one inter-op thread. The FP32 paths used the same pinned `cross-encoder/ms-marco-MiniLM-L6-v2` weights, PyTorch 2.4.1 CPU, Transformers 4.45.2, and Tokenizers 0.20.3 under Python 3.12.3. PyTorch used evaluation mode, inference mode, and scaled dot-product attention. The publisher's AVX2 ONNX export ran in ONNX Runtime 1.19.2 with the CPU execution provider and sequential execution.

The baselines were one padded FP32 batch, two sorted FP32 batches of four, and the publisher's AVX2 ONNX export. All methods scored the same unpadded tokens. Pairs used longest-first truncation at 192 tokens. Timing covered tokenization, inference, restoring input order, and ranking after three warmup calls per method. Model setup and candidate retrieval were outside that timing. The first question in each group was timed five times with method order rotated, for 240 development calls and 320 test calls per method.

## Latency and ranking

Mean reciprocal rank (MRR) averages the reciprocal rank of the correct description over all questions. Tied scores preserve input order. All recorded calls completed. The 95th percentile uses nearest rank (the 228th of 240 or the 304th of 320 timed calls).

| Sample | Method | Median elapsed ms | p95 elapsed ms | MRR |
| --- | --- | ---: | ---: | ---: |
| Development | One FP32 batch | 471.058 | 529.684 | 0.679591 |
| Development | Sorted FP32 4+4 | 313.169 | 407.260 | 0.679591 |
| Development | Length-based FP32 batches | 233.212 | 341.579 | 0.679591 |
| Development | Official AVX2 ONNX | 363.798 | 419.272 | 0.677855 |
| Test | One FP32 batch | 319.797 | 527.487 | 0.610886 |
| Test | Sorted FP32 4+4 | 225.315 | 375.579 | 0.610886 |
| Test | Length-based FP32 batches | 172.998 | 303.525 | 0.610886 |
| Test | Official AVX2 ONNX | 233.072 | 416.516 | 0.612649 |

The test ratios divide each baseline median by the median for length-based FP32 batches. MRR differences subtract the baseline from length-based FP32 batches. The paired 95% intervals use 10,000 whole-group bootstrap draws, keeping each group's eight ranking questions and five timed calls together.

| Test baseline | Median speed ratio [95% interval] | MRR difference [95% interval] |
| --- | --- | --- |
| One FP32 batch | 1.849 [1.588, 2.065] | 0.000000 [0.000000, 0.000000] |
| Sorted FP32 4+4 | 1.302 [1.165, 1.401] | 0.000000 [0.000000, 0.000000] |
| Official AVX2 ONNX | 1.347 [1.165, 1.549] | −0.001762 [−0.008592, +0.005139] |

The complete candidate order matched both FP32 controls on all 512 test questions. Two full orders changed against each FP32 control in development. The maximum absolute test score difference compared with one padded FP32 batch was 0.000004768.

## Footprint and scope

Required model, tokenizer, and inference code files took 91,818,919 bytes for length-based FP32 batches and 24,145,744 bytes for AVX2 ONNX. The sizes exclude installed libraries. Test setup, including the tokenizer and model or session, took 2.136 seconds for length-based FP32 batches and 0.319 seconds for ONNX, excluding common runtime setup. In the test, 165 of 4,096 pairs were truncated at the 192-token limit. Results cover this candidate count, CPU, and workload. Candidate retrieval, service latency, and other hardware were outside the benchmark.
