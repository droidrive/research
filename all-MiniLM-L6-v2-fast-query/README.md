# Search an existing MiniLM article index with a four-layer query encoder

[Model and model card](https://huggingface.co/Droidrive/all-MiniLM-L6-v2-fast-query)

Keep the int4 article index you built with `sentence-transformers/all-MiniLM-L6-v2`. Replace the encoder that handles one English question at a time. **Keep the original six-layer encoder for adding or rebuilding documents.** This folder holds the code that trained the four-layer encoder and the code that scored it.

## Use it

Install the dependencies with `pip install -r requirements.txt` and run `python3 -B example.py`. The example downloads the model, or reads a local model folder given as its argument. It encodes one made-up question, without a prefix, and prints the shape and length of the vector. It needs the matching document encoder and window layout; `src/index.py` builds and searches such an index.

## Results and limits

We wanted to keep an article index in service while reducing the time spent answering each question. We initialized four blocks from the original six, trained them to match its embeddings and quantized the exported graph. Three layers missed our diagnostic threshold. We selected the four-layer graph at epoch 18 on 320 development questions.

We then compared the frozen graph with the publisher's AVX2 export on one Linux x86-64 CPU host. Each runtime used one thread. We timed the first 64 questions in a fixed hash order five times, rotating method order after warmup. The clock started with a raw question and stopped with all 1,988 articles ranked. It excluded startup and index construction.

| Measure | Publisher AVX2 | Four layers |
|---|---:|---:|
| Median wall time | 6.183 ms | 4.554 ms |
| 95th percentile | 8.405 ms | 6.227 ms |
| Mean binary nDCG@10 on 910 questions | 0.916810 | 0.913492 |
| Query package including common benchmark code | 23,848,711 bytes | 20,025,551 bytes |

The median speed ratio was 1.358 with a paired 95% interval of 1.317 to 1.376. The mean quality change was −0.003318 with a paired interval of −0.007245 to +0.000583. Our preset limits allowed a mean change down to −0.010 and a lower endpoint down to −0.025. The top article changed on 70 questions. Against the publisher's FP32 ONNX graph the speed ratio was 1.878 and mean quality fell by 0.004941.

All six query paths in that test (ratio: that method's median time over the four-layer graph's; difference: four-layer graph minus that method):

| Query path | Median / p95 wall ms | Median ratio [95% interval] | Mean nDCG@10 | Difference [95% interval] | Query bytes |
|---|---:|---|---:|---|---:|
| Four layers QUInt8 | 4.554 / 6.227 | reference | 0.913492 | reference | 20,025,551 |
| Original Transformers | 17.096 / 21.493 | 3.754 [3.647, 3.809] | 0.918434 | −0.004941 [−0.008208, −0.001773] | 91,670,298 |
| Publisher FP32 ONNX | 8.553 / 10.906 | 1.878 [1.826, 1.911] | 0.918434 | −0.004941 [−0.008208, −0.001773] | 91,207,136 |
| Publisher AVX2 | 6.183 / 8.405 | 1.358 [1.317, 1.376] | 0.916810 | −0.003318 [−0.007245, +0.000583] | 23,848,711 |
| Untrained four layers | 12.241 / 15.921 | 2.688 [2.620, 2.733] | 0.901097 | +0.012396 [+0.005297, +0.019680] | 91,670,298 |
| Same student before quantization | 6.362 / 8.319 | 1.397 [1.370, 1.416] | 0.915978 | −0.002486 [−0.005418, +0.000348] | 76,949,607 |

The limits were fixed before the test: every call finishes; the query package is at most 94% of the publisher's FP32 package; against each of the publisher's two exports the median time ratio is at least 1.10, the lower end of its interval is above 1 and the 95th percentile does not go up; against the original Transformers model and both exports the mean nDCG@10 change is at least −0.010 with a lower endpoint of at least −0.025; and cosine similarity to the original model improves on the untrained copy by at least 0.010 with a positive lower endpoint. All 17 conditions passed.

We used 910 held-out English questions from MIRACL train. Human judgments concerned passages. For each question, we counted an article as relevant if it contained a passage judged relevant to that question. We ranked the same 1,988 articles for every question, using the union of all such articles across the 910 questions. Performance on the whole corpus, direct article judgments, other machines and batched traffic remains unmeasured. In a fictional mixed batch, a coordinate changed by as much as 0.022784 compared with singleton input. Test your own workload before changing how you group questions.

### How it was measured

`src/evaluate.py` does these steps, with the index code in `src/index.py`.

- **Questions.** Every English train question of `miracl/miracl` at revision `5be20db9509754dadad47689368639fcec739c00` is reduced to the SHA-256 of its ID and of its normalized text (NFKC, case folding, collapsed spaces). Repeats are dropped and the rest sorted by ID hash. The test takes the last 910 of the 2,862 that remain; the development questions came from the start of the same list.
- **Articles.** A question's relevant articles are the ones that hold a passage judged relevant to it. The pool is the union over the 910 questions. Each article is its title, once, followed by all its passages in order, from `miracl/miracl-corpus` at revision `d921ec7e349ce0d28daf30b2da9da5ee698bef0d`.
- **Documents.** The original six-layer model encodes each article in up to six windows of 254 tokens spread over its length, with mean pooling over all tokens and scaling to length 1. The 10,484 windows are stored as an int4 index.
- **Questions to vectors.** No prefix; the first 254 WordPieces between CLS and SEP; zero segment IDs; mean of all unmasked final hidden states, including CLS and SEP; scaled to length 1. The original test compared our quantized four-layer graph with the original model in Transformers, the publisher's FP32 and AVX2 ONNX files, an untrained copy of the same four blocks, and the original four-layer graph before quantization.
- **Ranking.** Inner product with every window; an article scores its best window; equal scores fall back to the article ID in UTF-8 byte order.
- **nDCG@10.** Relevance is yes or no. A relevant article among the first ten, at rank `r` (counting from zero), adds 1 / log2(`r` + 2); the sum is divided by the best possible sum for that question. A failed call scores 0.
- **Paired interval.** Questions are resampled 10,000 times with a fixed NumPy seed; the interval is the linear 95% percentile interval. For time ratios, the five repetitions of a sampled question stay together.
- **Time.** Three warmup calls per method, then the first 64 questions in ID hash order, five passes. The method order rotates by question and pass. The clock covers tokenizing, encoding, scoring every window, taking each article's best and sorting. Model and index loading are recorded separately. The script records wall and process CPU time and the nearest-rank 95th percentile.

## How it was made

`src/train.py` does all of these except the last, in this order.

- **Copy the blocks.** Blocks 0, 1, 3 and 5 of `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` become the student. The embeddings and pooler are copied and frozen. The tokenizer is the original one.
- **Prepare the data.** The data is the English training split of `Shitao/MLDR` at revision `d67138e705d963e346253a80e59676ddb418810a`, whose English articles come from Wikipedia. That gives 8,982 generated questions for training, 1,018 questions held out as diagnostics, and 105,706 short excerpts from articles not linked to a diagnostic question.
- **Encode with the original model.** Each question and excerpt is encoded as described above (no prefix). Both models stay in evaluation mode, and the original model's vector is computed once per distinct input.
- **Loss.** Mean of 1 minus cosine, plus 10 times the mean of the squared off-diagonal entries of `(S - T) @ T.T`, where `S` and `T` are the student and teacher vectors. With a single row the second term is zero.
- **Train.** 18 epochs. Each epoch shuffles every training question five times and every excerpt once, 150,616 rows, with seed 20261215: 2,353 batches of 64 and one of 24, so 2,354 updates, 42,372 in total. AdamW with learning rate 2e-5 for ten epochs, then multiplied by 0.9 down to 0.2 for epochs 11–18; weight decay 0.01; gradient norm cap 1. The script starts no new batch after 38 minutes.
- **Export, quantize and check.** After epochs 10, 14 and 18, a CPU copy is exported to FP32 ONNX (opset 17) and quantized with ONNX Runtime dynamic QUInt8 (MatMul and Gather, per tensor). Every coordinate of the FP32 graph's scaled vectors must agree with PyTorch within 0.0001, and the mean cosine between the QUInt8 and FP32 vectors on the diagnostics must be at least 0.98.
- **Select.** This step used development data only, before the test. A three-layer version of the same recipe stayed below that 0.98 limit. Among the four-layer quantized graphs we took the highest mean nDCG@10 on the 320 development questions: epoch 18.

## Files

- `example.py`, `requirements.txt`: the example and its dependencies.
- `results.json`: the main measured numbers.
- `RIGHTS.md`: license and rights.
- `src/train.py`: training, export and quantization. `src/sources.json` pins the public model and data files; `src/job.json` records the job settings.
- `src/evaluate.py`: the independent scoring: how each method encodes, how questions and articles are selected, ranking, timing, nDCG@10, intervals and limits.
- `src/index.py`: the document encoder, the int4 index and the ranking.
- `src/inputs.json`: sizes and SHA-256 of the public files `evaluate.py` reads.

## Running the scripts

All folders below are inside one work folder of your choice. Scoring runs directly from the pinned public inputs. Running production training first is optional and enables the training overlap check.

**Training.** The original run used an L4 GPU with a limit of 45 minutes. Use Linux and Python 3.12 with CUDA, PyTorch 2.4.1, Transformers 4.45.2, ONNX 1.16.2, ONNX Runtime 1.19.2, Hugging Face Hub 0.36.2, safetensors and NumPy. Copy `src/job.json`, `src/sources.json` and `src/train.py` into `input/`, create an empty `output/`, and run `python3 -B src/train.py --work your-work-folder` from the code folder. Production downloads the pinned teacher and MLDR data and checks the resulting question and excerpt tables against the recorded digests. Its wall clock includes downloads, preprocessing, training and export. The script stops starting new batches at 38 minutes and sets a 43-minute deadline. For a small CPU run, prepare the same layout in a separate work folder and run `SMOKE=1 python3 -B src/train.py --work your-smoke-work-folder`. Smoke downloads the pinned teacher, uses fictional rows and produces smoke-only tables.

**Scoring.** It was run on a Linux x86-64 CPU with AVX2 and one thread. Use Python 3.12 with the packages in `requirements.txt`, the CPU build of PyTorch 2.4.1 and safetensors. Download these into the work folder as regular files (not links):

- `teacher/`: `sentence-transformers/all-MiniLM-L6-v2` at the revision above, including `onnx/model.onnx` and `onnx/model_quint8_avx2.onnx`.
- `student/`: `Droidrive/all-MiniLM-L6-v2-fast-query`.
- `miracl/`: the `miracl/miracl` files, with their folder `miracl-v1.0-en/`.
- `miracl-corpus/`: the `miracl/miracl-corpus` English files, with their folder `miracl-corpus-v1.0-en/`.
- `output/`: optional. Use the output of a production training run to check for overlap. Use a separate work folder for smoke training.

Then:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B src/evaluate.py --work your-work-folder
```

The summary is written to `evaluation/test.json`. Encoding the article index once is the slow part.

**What you cannot reproduce from this folder.**

- The choice of epoch. It used a development index built by an earlier step, which we do not publish. The development comparison script is not included: it mainly rechecks earlier private runs.
- The three-layer recipe. Only the four-layer training script is published.
- The exact query byte totals. Ours also counted the benchmark code of that run; the published script counts its own two code files, so its totals differ slightly. The model, configuration and tokenizer bytes are counted the same way.
- Our saved outputs for each question and our run records. The script writes your own.
- Our six-path timing run. The standard scoring command rotates five paths on your host. The recorded run used six on one CPU host, including the exact FP32 checkpoint for the released graph. That checkpoint is unpublished. A fresh run of training creates its own weights.

## Changes made for this release

SHA-256 of the files as they ran:

- training script: `6cce3e4973bdc1ccae8147512c3b64b5fb201f3718b80d7604cd0325d2054a54`
- independent scoring script: `c9804cfcf7140dd17718ddcd278877a6ee2588f498650b0ca25c97afcc356a95`
- its preparation module: `1ff0d4c433df4a6ef132253602187226ef53aaefa65dc1e42a19d603c714b0cd`
- development comparison script (not published): `6da8a2a13591ebd016b4c646ee3288bb81ad907dfccb229745d39ce3d88ca6b0`
- recheck script (not published): `97639e28ab295a635965586459746cb9155588206959710957599ce3c3ebfb1f`
- index module, published unchanged: `3a47d5b5c868e29e6b9bab3c14122c64a933b2828aebd78142c2969f88483c33`
- earlier preparation script whose question hashing is used: `0a4c2d7125de69b8135c7af031a98c3949a18b221cbd9ad77d610683320158d5`

`train.py` accepts one work folder, uses the neutral variable `SMOKE` and keeps its temporary files below that folder. Its recipe, source hashes, selection and numerical thresholds are unchanged. No checks were removed from it.

`evaluate.py` is one file assembled from the independent scoring script, its preparation module and the query encoder of the development comparison script. Functions that encode, select, rank, time, score and apply the limits were copied with identical syntax trees. What changed:

- Paths are below the work folder. `inputs.json` replaces our private download records.
- Removed: the one-attempt freeze and consumption records, the deadline and time budget, checks of private run folders and saved records, and hashes of our own scripts. None of them enters a number.
- The environment check no longer requires the `-B -s` flags.
- The MIRACL question hashes are computed from the public topics instead of read from a saved table. They match that table, and the fixed digests of the development and test questions are still checked.
- The check that no test question appears in the training data runs only if your training tables are present.
- The test adds the matched FP32 control only when the original checkpoint is available and matches the recorded file identity. With the public files, the timing rotation includes five paths.
- The query byte count includes the two published code files instead of our four.
- A space was added between adjacent square brackets in both scripts.

The development comparison and recheck scripts are not published. What a reader needs from them is in `evaluate.py`. No training or measurement was rerun for this release.

## License

Original code and documentation use MIT. Copyright (c) 2026 Droidrive Inc. The model and upstream material are subject to the notices on the model card and in `RIGHTS.md`. Source texts, questions, judgments and individual outputs are not included.
