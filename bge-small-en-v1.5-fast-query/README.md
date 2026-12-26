# Search an existing BGE Small index with a faster English query encoder

[Model and model card](https://huggingface.co/Droidrive/bge-small-en-v1.5-fast-query)

This is a six-layer ONNX encoder for English questions. It searches an index that was built with the original twelve-layer `BAAI/bge-small-en-v1.5`. Keep using the original model to add or change documents. This folder holds the code that trained the encoder and the code that scored it.

## Use it

Install the dependencies with `pip install -r requirements.txt` and run `python3 -B example.py`. The example downloads the model, or reads a local model folder given as its argument. It encodes one made-up question and prints the shape and length of the vector. Keep the instruction `Represent this sentence for searching relevant passages: ` in front of each question, including the final space. If `docs` is your matrix of document vectors and `query` is the vector from the example, `np.argsort(-(docs @ query), kind="stable")` gives the rows in score order.

## Results and limits

On one CPU host, the median time from raw question through ranking the passages already judged for that question fell from **15.974 ms to 8.506 ms**. We compared our six-layer graph with the publisher's twelve-layer ONNX graph. The ratio of medians was 1.878, with a paired 95% interval of 1.842 to 1.900. The 95th percentile fell from 20.032 to 10.688 ms. We used one thread, three warmups and five passes over 128 English questions. The timing excludes loading the model, building the index and finding an initial set of candidates.

An independent evaluator checked ranking quality on 798 English MIRACL questions after removing one overlap with MLDR. Each question had its own set of judged passages. Mean nDCG@10 fell from 0.808552 to 0.806657. The paired difference was −0.001896, with a 95% interval from −0.008035 to +0.004212. The registered limits allowed a mean drop of 0.010 and a lower endpoint of −0.025. Individual ranks can change.

All six query methods in that test:

| Query method | Bundle bytes | Mean nDCG@10 | Wall median / p95 (ms) |
| --- | ---: | ---: | ---: |
| Publisher 12-layer ONNX | 134,037,628 | 0.808552 | 15.974 / 20.032 |
| Original 12-layer Transformers | 134,410,442 | 0.808552 | 29.778 / 35.409 |
| Qdrant BGE | 67,411,943 | 0.808422 | 46.780 / 55.871 |
| Dynamic qint8 | 70,950,986 | 0.807436 | 19.247 / 23.262 |
| Trained 6-layer ONNX | 91,324,601 | 0.806657 | 8.506 / 10.688 |
| Untrained 6-layer Transformers | 91,808,297 | 0.651768 | 15.650 / 18.475 |

Qdrant BGE and dynamic qint8 both used fewer query bytes than our graph and scored higher. Bundle bytes count the model file, its configuration and tokenizer files, plus the ONNX Runtime configuration file in the Qdrant bundle.

Before the test, we set the following limits for each twelve-layer reference (publisher ONNX and original Transformers). The reference-to-student wall median ratio had to be at least 1.25 with a lower 95% endpoint above 1. Student wall p95 had to be no higher than the reference, and the student bundle could use at most 85% of the reference bytes. Mean nDCG@10 could fall by at most 0.010 with a lower endpoint at or above −0.025. A separate check required the trained encoder to improve mean cosine similarity to the original Transformers teacher by at least 0.010 over the matching untrained copy, with a positive lower endpoint. All checks passed.

What remains open: the timed comparison covered a different small pool for each question. It leaves the cost and quality of searching a whole collection open. We have no speed measurements for other hosts or languages. A related ten-layer model was tested on a separate set of 800 questions. Those results cannot tell us which of the two students would rank the same documents better.

### How it was measured

`src/evaluate.py` does these steps.

- **Questions.** All official English dev questions of `miracl/miracl` at revision `5be20db9509754dadad47689368639fcec739c00`. Exclude ID or normalized-text matches to English MIRACL train questions or to any MLDR question in the training or diagnostic split. Exclude normalized-text matches to training excerpts. Among the remaining questions, keep the first occurrence of each ID and normalized text in UTF-8 ID order, with source order breaking equal IDs. Normalization applies NFKC, case folding and whitespace collapse. 798 of 799 questions remained, with 8,340 judgments and 7,911 distinct passages from `miracl/miracl-corpus` at revision `d921ec7e349ce0d28daf30b2da9da5ee698bef0d`.
- **Documents.** The original twelve-layer model encodes each passage once, as title, one space and text, with no instruction, at most 512 tokens, final CLS vector scaled to length 1. Every method searches this one float32 matrix.
- **Questions to vectors.** Every method adds the instruction, cuts at 512 tokens including special tokens, takes the final CLS vector and scales it to length 1. The six methods are the publisher's ONNX file, the original model in Transformers, Qdrant's quantized ONNX file with its own tokenizer files, a dynamically quantized qint8 copy of the original (all linear layers), our six-layer graph, and an untrained copy of the same six blocks.
- **Ranking.** Inner products, sorted from high to low. Equal scores keep the order of the SHA-256 of the passage ID.
- **nDCG@10.** Gain of 2 to the power of the grade, minus 1; log2 rank discount over the first ten ranks; the ideal order comes from the question's whole judged pool. A failed or missing answer, or a pool with no relevant passage, scores 0.
- **Paired interval.** Questions are resampled 10,000 times with NumPy `default_rng(314159)`; the interval is the linear 95% percentile interval. For time ratios, the five repetitions of a sampled question stay together.
- **Time.** Three warmup questions per method, then the first 128 questions (in SHA-256 order of their IDs) five times each. The order of the methods rotates by question and pass. The clock starts with the raw question and stops when its judged passages are ranked: instruction, tokenizer, model, scaling, inner products and sort. Model loading and index building are outside it. The script records wall and process CPU time, the median and the nearest-rank 95th percentile.

## How it was made

`src/train.py` does steps 1 to 6 in this order.

1. **Copy the blocks.** Blocks 0, 2, 4, 7, 9 and 11 of `BAAI/bge-small-en-v1.5` at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` become a six-layer student. The embeddings and pooler are copied and frozen; only the six blocks are trained. The tokenizer is the original one.
2. **Prepare the data.** The data is the English training split of `Shitao/MLDR` at revision `d67138e705d963e346253a80e59676ddb418810a`, which identifies English Wikipedia as its source. A question is kept the first time its ID and normalized text appear. Questions whose ID hash is divisible by ten are held out as diagnostics, which leaves 8,982 generated questions for training and 1,018 diagnostics. From the training articles, without those linked to a diagnostic question, it cuts 105,706 excerpts of 8 to 16 words from separate 16-word windows, at most one per article in each round, and skips text already used.
3. **Encode with the original model.** The instruction goes in front of every question and excerpt, cut at 512 tokens. The target is the original model's final CLS vector scaled to length 1, computed once per input and cached.
4. **Loss.** Mean of 1 minus cosine, plus 10 times the mean of the squared off-diagonal entries of `(S - T) @ T.T`, where `S` and `T` are the student and teacher vectors. Both models stay in evaluation mode.
5. **Train.** Schedule up to 18 epochs. Each epoch shuffles five occurrences of each training question and one of each excerpt together, with seed 20261215, in batches of at most 64 (2,354 updates per completed epoch). AdamW uses learning rate 2e-5, weight decay 0.01 and a gradient norm cap of 1. The rate is constant for ten epochs, then multiplied by 0.9, 0.8 and so on down to 0.2. The 38-minute cutoff includes setup, downloads, preprocessing, teacher encoding and checkpoint work. The job has a 43-minute hard deadline.
6. **Export and check.** At completed epochs 10, 14 and 18, export a CPU copy to FP32 ONNX (opset 17), run the ONNX checker, reopen it in ONNX Runtime and compare with PyTorch. Every coordinate of the scaled CLS vector must agree within 0.0001 on the verification inputs. The job keeps only checkpoints exported and verified before the cutoff.
7. **Select.** This step used development data only, before the test. We trained three recipes with 6, 8 and 9 copied blocks (the 9-block one without the second loss term) and ranked their checkpoints on 512 development questions. Within each depth we took the checkpoint with the highest mean nDCG@10, and among those we chose the fastest that passed the limits: six layers, epoch 14.

## Files

- `example.py`, `requirements.txt`: the example and its dependencies.
- `results.json`: the main measured numbers.
- `RIGHTS.md`: license and rights.
- `src/train.py`: training and export. `src/sources.json` pins the public model and data files; `src/job.json` records the job settings.
- `src/evaluate.py`: the independent scoring: how each method encodes, how passages and questions are selected, ranking, timing, nDCG@10, intervals and limits.
- `src/inputs.json`: sizes and SHA-256 of the public files `evaluate.py` reads, and of the three tables the training run wrote.

## Running the scripts

Run these commands from this folder. Use the same work folder for the training outputs and scoring inputs. Use separate Python environments for CUDA training and CPU scoring.

**Training.** Use Python 3.12 with CUDA-enabled PyTorch 2.4.1, Transformers 4.45.2, ONNX 1.16.2, ONNX Runtime 1.19.2, Hugging Face Hub 0.36.2, NumPy and safetensors. The original job used an L4 GPU with a 45-minute job limit. Put `src/job.json`, `src/sources.json` and `src/train.py` in `your-work-folder/input/` and create an empty `your-work-folder/output/`. Run `WORK_DIR=your-work-folder python3 -B src/train.py` with Hub access enabled to obtain the pinned inputs. For a small CPU run on fictional rows, use a fresh work folder with the same layout and run `SMOKE=1 WORK_DIR=your-smoke-folder python3 -B src/train.py`. The smoke run still obtains the pinned teacher.

**Scoring.** Switch to a Python 3.12 environment with the packages in `requirements.txt`, the CPU build of PyTorch 2.4.1 and safetensors 0.7.0 on Linux x86-64. The evaluator uses one thread and the released student graph. It requires `query-hashes.tsv`, `span-hashes.tsv` and `span-sources.tsv` under `your-work-folder/output/internal/`. The production training script writes them during preprocessing, before the first training update. Each must match its byte count and SHA-256 in `src/inputs.json`. This release supplies the fingerprints and the code to generate the tables. The CPU smoke tables cannot be used for scoring. Obtain the pinned public files listed in `src/inputs.json` and `src/sources.json` and put them in the following locations as regular files.

- `teacher/`: `BAAI/bge-small-en-v1.5` at the revision above, including `onnx/model.onnx`.
- `qdrant/bge/`: `Qdrant/bge-small-en-v1.5-onnx-Q` at revision `aa8f8b060edb00e03bfdd08813a2949946c8ba55`.
- `student/`: `Droidrive/bge-small-en-v1.5-fast-query`.
- `miracl/`: the `miracl/miracl` files, with their folder `miracl-v1.0-en/`.
- `miracl-corpus/`: the `miracl/miracl-corpus` English files, with their folder `miracl-corpus-v1.0-en/`.

Then:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B src/evaluate.py --work your-work-folder
```

The summary is written to `evaluation/test.json`. The script builds the qint8 and untrained copies itself. In the frozen test, building the shared index took 959.271 wall seconds and the attempt from test consumption to result creation took 24.923 wall minutes.

**What you cannot reproduce from this folder.**

- The choice of depth and epoch. It used a prepared development set and the graphs of all three recipes, which we do not publish. The development comparison script is not included: it mainly rechecks earlier private runs.
- The other two recipes. Only the six-block training script is published.
- Our saved outputs for each question and our run records. The script writes your own.
- Our timings. They belong to one CPU host. We have not shown that a new training run gives the same weights; the scoring uses the released graph.

## Changes made for this release

SHA-256 of the files as they ran:

- training script: `9969143ca2b100d10aa3f769f8193cd9d877e72b6007b3fc38180a70f24d426a`
- independent scoring script: `629ba292622e73a8719a2fee6fea8c62642c71a96031942cb950f58bfd6e3761`
- development comparison script (not published): `38b8d8ca5f342d0c0c5c97d82150f73b946d97fbcad91e8ee056d1dd03e77b25`
- development audit script (not published): `a390a363d5333eb42269c7c9bf55927f60450fc0ace879e5aaf501cca6e90093`
- earlier evaluation and preparation scripts that they loaded: `9955483db20ef0568598d61168b93dfc1d5a60dcef82723ef93b8ec96e7c0e83`, `f31c24339799b13de22ecf2f670f1a3f31dcb811e7c040021e9f1c4d30cdd3b9`, `f06660a597362135a49d65f267eb53281f5e5631bca393eace71c07a14088499`, `0a4c2d7125de69b8135c7af031a98c3949a18b221cbd9ad77d610683320158d5`

`train.py` now reads and writes below `WORK_DIR`, uses `SMOKE` for its small test run, keeps temporary files in the output folder and has a neutral recipe label; the made-up question IDs of the small test run were renamed. The recipe, seed, pins and data selection are unchanged.

`evaluate.py` is one file assembled from the scripts above. Functions that encode, select, rank, time, score and apply the limits were copied with identical syntax trees; the one edit inside a copied function removes an import of a function that is now in the same file. What changed:

- Paths are below the work folder. `inputs.json` replaces our private download records.
- Removed: the one-attempt freeze and consumption records, the deadline, checks of private run folders and saved records, and hashes of our own scripts. None of them enters a number.
- The environment check no longer requires our private folders or the `-B -s` flags.
- The hashes of MIRACL train questions, used only for exclusions, are computed from the public topics instead of read from a saved table. They match that table.
- The script rebuilds the qint8 and untrained controls using the original builders. A rebuild during release preparation matched the recorded hashes. A new run uses the control files it generates and records their identities.
- The unused profiling option of one function was removed.
- A space was added between adjacent square brackets in both scripts.

The development comparison script is not published. What a reader needs from it (loading each method, the timing loop, the aggregation and the limits) is in `evaluate.py`. No training or measurement was rerun for this release.

## License

The code is MIT licensed, Copyright (c) 2026 Droidrive Inc. The model and upstream materials have their own notices, described in the model card and `RIGHTS.md`.
