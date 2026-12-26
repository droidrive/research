# Use six layers for English queries on an existing BGE base index

[Model and model card](https://huggingface.co/Droidrive/bge-base-en-v1.5-fast-query)

This folder has the code that trained, exported and scored that model, and an example that runs it. The model turns one English search query into a 768-dimensional vector with six transformer blocks instead of the twelve in `BAAI/bge-base-en-v1.5`, and searches document vectors that the twelve-layer model already made. No weights are stored here.

On one CPU thread, ranking passages with relevance judgments for each English question took **45.6% less time at the median** than the official ONNX version. Mean nDCG@10 was **1.2% lower**. We did not time a search over the full collection.

## Use it

```bash
pip install -r requirements.txt
python3 -B example.py
```

Use Python 3.12. The example downloads the model from the model page, encodes one made-up question and prints the shape and length of the vector. For a local copy, pass the path to the folder containing `model.onnx` and the tokenizer files, for example `python3 -B example.py "/path/to/model"`.

Keep your document vectors if you built them with the original `BAAI/bge-base-en-v1.5` and normalized each 768-dimensional CLS vector. Use this FP32 ONNX graph for one English query at a time. **Keep the original twelve-layer model for adding or rebuilding documents.**

Rank compatible document vectors by decreasing dot product with `query`. In our test the original encoder read the passage title, a space and the passage text, without the query instruction. Both encoders used a limit of 512 tokens including special tokens. The limit includes the instruction on the query side.

## Results and their limits

We selected the fastest qualifying model on 512 development questions. We then ranked the passages with human judgments for each of 640 separate English MIRACL training-split questions. There were 6,575 judgments across 6,340 distinct passages. Each method used the same document vectors. All five methods ranked passages for all 640 questions. We timed the first 128.

| Query encoder | Median to ranking, ms | p95, ms | Mean nDCG@10 |
|---|---:|---:|---:|
| Original twelve layers, Transformers | 90.320 | 107.155 | 0.819573 |
| Publisher ONNX | 53.851 | 64.727 | 0.819573 |
| Qdrant quantized ONNX | 185.752 | 211.966 | 0.818998 |
| Six layers before training, Transformers | 47.386 | 56.071 | 0.728606 |
| Six trained layers, ONNX | 29.314 | 35.282 | 0.809751 |

Mean nDCG@10 fell by 0.009821 against the publisher’s ONNX model, about 1.2% of its score. The paired 95% interval for the difference ran from −0.017854 to −0.002141. The entire interval was below zero. We had allowed a mean loss of up to 0.010 and required the lower endpoint to stay at or above −0.025. The mean passed by just 0.000179. All three public alternatives scored higher. Qdrant also had a smaller query package.

On one Linux x86-64 CPU thread we warmed up each method three times, then timed the first 128 questions five times each, rotating the order. Timing started with raw query text and ended with the ranked candidates. The publisher’s median divided by ours was 1.837, with a paired 95% interval of 1.773 to 1.853. Through query encoding alone, the medians were 53.741 and 29.200 ms. Both intervals used 10,000 paired resamples of questions, keeping each question’s repetitions together.

We did not measure full-corpus retrieval, index construction as part of a request, network latency, other machines or other languages. Check the ranking cost on your own queries before switching.

Each question had between 1 and 15 judged passages. The score says how well those passages are put in order, not whether a search over a whole collection would find them. Our overlap check between training and test text only rules out exact matches after normalization: shared source documents, near-duplicates and overlap with the base model's own pretraining data remain possible.

The aggregate results are in `results.json`. The query package sizes count the graph or weights, configuration, four tokenizer files and two runtime scripts used in the benchmark. They exclude the shared runtime libraries and document data. The Hugging Face download has a different set of files.

## How it was made

We copied blocks 0, 2, 4, 7, 9 and 11 from `BAAI/bge-base-en-v1.5` at revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`. We kept the tokenizer and embeddings and trained the blocks to match the original query vectors. We used 8,982 generated English questions and 105,706 short excerpts from Wikipedia-derived articles in `Shitao/MLDR` train. We excluded 1,018 diagnostic questions and their articles from training. The graph comes from 18 epochs and 42,372 updates.

In the order `src/train.py` does it:

1. **Base model.** It downloads `BAAI/bge-base-en-v1.5` at revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` and checks the public metadata, the MIT declaration, each file's size and hash, the 12-layer, 768-wide BERT shape and that the model pools by its first (CLS) token.
2. **Questions.** It reads `mldr-v1.0-en/train.jsonl.gz` from `Shitao/MLDR` at revision `d67138e705d963e346253a80e59676ddb418810a` and drops repeated questions. About a tenth of the questions, picked by the hash of their ID, is set aside for checking the exported file: 8,982 questions remain for training and 1,018 are set aside, and the articles of the set-aside questions are left out of training.
3. **Short excerpts.** It cuts 105,706 excerpts of 8 to 16 consecutive words from the remaining articles, taking one from each article in turn and starting near the middle of each article. An excerpt that equals a question or an earlier excerpt is skipped.
4. **Input text.** Every question and every excerpt gets the query instruction `Represent this sentence for searching relevant passages: ` in front, and is cut at 512 tokens including special tokens.
5. **Starting point.** The student takes the tokenizer and embeddings of the base model and copies of its blocks 0, 2, 4, 7, 9 and 11 (counted from zero). The embeddings are frozen; only the six blocks are trained.
6. **Targets.** The twelve-layer model encodes each row once. The target is its CLS vector scaled to length 1. Teacher and student both run without dropout.
7. **Loss.** The mean of (1 - cosine similarity between student and target), plus 10 times the mean squared off-diagonal entry of `(S - T) @ T.T` over the batch, where `S` and `T` are the student and target vectors. The second part asks the student to keep the teacher's similarities between different rows.
8. **Training.** Each epoch shuffles five copies of every training question and one of every excerpt, 150,616 rows, in batches of 64: 2,354 updates an epoch, 42,372 updates in 18 epochs. AdamW, learning rate 2e-5, weight decay 0.01, gradient norm limit 1, seed 20261215. The learning rate stays at its full value for ten epochs and then steps down from 0.9 to 0.2 of it. No new batch starts after minute 50.
9. **Which weights.** The latest finished checkpoint among epochs 10, 14 and 18 is exported, without looking at any score. In our run that was epoch 18.
10. **Export.** An FP32 ONNX graph (opset 17, with dynamic batch and sequence dimensions and a sequence limit of 512 tokens including special tokens) is checked against PyTorch on made-up inputs and the 1,018 set-aside questions: no coordinate of the scaled vector may differ by more than 0.0001. The script also tries an 8-bit copy; in our run that copy did not pass the script's conversion check. The `model.onnx` on the model page is the FP32 graph of this run.

Then the choice and the test:

- We also trained an eight-block version (blocks 0, 1, 3, 4, 6, 7, 9 and 11) with the same file, changing only the `BLOCKS` line. `src/compare.py` measured eight ways of encoding queries on 512 development questions. The six-block model was the fastest one that passed the speed, size and quality limits written in the script.
- `src/evaluate.py` then ran the development comparison again with the same functions, writing new records, after re-checking the saved document vectors.
- `src/holdout.py` fixed the files, software and question list, then scored the 640 reserved questions once. `src/recheck.py` recomputes the aggregates from the saved per-question records.

## Files

| File | What it is |
|---|---|
| `example.py` | The model card's example, with an optional model folder |
| `requirements.txt` | What the example needs; the versions the scripts ran with, as comments |
| `results.json` | Aggregate test results as numbers |
| `RIGHTS.md` | License of the code |
| `src/train.py` | Training, ONNX export and the checks of the exported file |
| `src/sources.json` | Revisions, sizes and hashes of the base model and training data that `train.py` checks |
| `src/prepare.py` | Encodes the development passages with the twelve-layer model; shared loading code |
| `src/compare.py` | Development comparison: audit of inputs, timing, ranking, aggregation |
| `src/inputs.py` | Question split, source-file checks and passage pools of the reserved test |
| `src/evaluate.py` | Second run of the development comparison, after re-checking the document vectors |
| `src/holdout.py` | The one scored run on the reserved questions |
| `src/recheck.py` | Recomputes quality, intervals and pass decisions from saved records |

## Running the scripts

The scripts read and write below one folder, given by the environment variable `WORK_DIR` (default: `work` in the current folder). Run the commands from this folder. We have not run the published copies from start to finish; read "What you cannot reproduce" first.

**Hardware.** Training ran on one NVIDIA L40S GPU with a 60-minute job limit. On a slower GPU the 50-minute stop can end training before epoch 18, and `compare.py` then refuses the run. Scoring ran on one Linux x86-64 CPU thread, and `holdout.py` wants more than 3 GiB of free disk.

**Software.** Training and scoring used different package versions, listed in `requirements.txt`. Use a separate virtual environment for each. `train.py` runs with `python3 -I`, which only sees packages of the environment itself.

**1. Training** (needs network access; the script downloads the base model and the 1,255,029,982-byte training file itself):

```bash
export WORK_DIR="$PWD/work"
for n in 6 8; do
  mkdir -p "$WORK_DIR/train/$n-blocks/smoke" "$WORK_DIR/train/$n-blocks/production"
  cp src/train.py src/sources.json "$WORK_DIR/train/$n-blocks/"
done
# In the 8-blocks copy, change the BLOCKS line to (0, 1, 3, 4, 6, 7, 9, 11).
for n in 6 8; do
  SMOKE=1 python3 -I -B "$WORK_DIR/train/$n-blocks/train.py"   # one update on made-up data, CPU
  python3 -I -B "$WORK_DIR/train/$n-blocks/train.py"           # the real run, GPU
done
```

The released model is the six-block run: `production/onnx/model.onnx` in its folder. `compare.py` needs both block counts and both kinds of run.

**2. Inputs for scoring.** Place these below `WORK_DIR` yourself. The scripts do not download them.

- `assets/teacher/`: from `BAAI/bge-base-en-v1.5` at the revision above: `README.md`, `config.json`, `tokenizer_config.json`, `tokenizer.json`, `vocab.txt`, `special_tokens_map.json`, `model.safetensors`, `onnx/model.onnx`, `1_Pooling/config.json`, `modules.json`, and `api.json`, which is the Hub's model information response for that revision with file details (`blobs=true`).
- `assets/qdrant/`: from `Qdrant/bge-base-en-v1.5-onnx-Q` at revision `199291fdd1aa89faf9c20b722dc72ad5e17aa0d0`: the same `README.md`, configuration and tokenizer files and `api.json`, plus `model_optimized.onnx` and `ort_config.json`.
- `miracl/catalog/`: the Hub's dataset information responses with file details for `miracl/miracl` at revision `5be20db9509754dadad47689368639fcec739c00` (`miracl.json`) and `miracl/miracl-corpus` at revision `d921ec7e349ce0d28daf30b2da9da5ee698bef0d` (`miracl-doc.json`), and each repository's card as `miracl.README.md` and `miracl-doc.README.md`.
- `miracl/topics-qrels/miracl-v1.0-en/`: `topics/topics.miracl-v1.0-en-train.tsv` and `qrels/qrels.miracl-v1.0-en-train.tsv`.
- `miracl/corpus/miracl-corpus-v1.0-en/`: all English `docs-N.jsonl.gz` files of the corpus.
- `inputs/cache/`: four files for the development questions.
  - `queries.json`: a list of `[question ID hash, question text, [rows in documents.json]]`, sorted by hash. The hash is the SHA-256 of the MIRACL query ID.
  - `documents.json`: a list of `[passage ID, title, text]`, ordered by the SHA-256 of the passage ID.
  - `judgments.json`: a list of `[question ID hash, [grades]]` in the order of `queries.json`, one grade for each of that question's rows.
  - `miracl-train-hashes.tsv`: the header `id_sha256`, tab, `normalized_query_sha256`, then one line for every English training topic. The text is normalized with NFKC, case folding and single spaces before hashing.

**3. Scoring**, in this order:

```bash
mkdir -p "$WORK_DIR"/development/{cache,out} "$WORK_DIR"/independent/{cache,out} "$WORK_DIR"/scratch/tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B src/prepare.py            # document vectors for the development passages
python3 -B src/compare.py plan       # check inputs and training runs, fix the protocol
python3 -B src/compare.py infer      # encode, rank and time
python3 -B src/compare.py aggregate
python3 -B src/evaluate.py selftest
python3 -B src/evaluate.py dev       # second run
python3 -B src/recheck.py dev
DEADLINE="$(date -u -d '+4 hours' +%Y-%m-%dT%H:%M:%SZ)"
python3 -B src/holdout.py --deadline-utc "$DEADLINE" &&
  test -f "$WORK_DIR/independent/test.json" &&
  python3 -B src/recheck.py test
```

`holdout.py` requires a passing second development run that selects the six-block model. It estimates the time it needs before freezing the test. Adjust the UTC deadline for your machine. A completed run writes `independent/test.json` below `WORK_DIR`.

### What you cannot reproduce

- **The four development input files.** The scoring commands require files matching the published size and SHA-256 checks in `src/prepare.py`. This folder omits the four files and the script that serialized them. `src/inputs.py` includes the split, topic, label and passage processing functions. A reader must reconstruct the matching files from the pinned public inputs before running the scoring commands.
- **Our records.** The per-question observations, vectors, judged pools, the freeze record and the audit files are not published.
- **Identical numbers.** Timings depend on the machine, and another training run need not give the same weights. The reported query package size counts the files of `compare.py` and `prepare.py`; the published copies differ in size from the ones that ran, so those byte counts will differ slightly.

What we did check on the published copies: from our saved records, `recheck.py` and the aggregation in `compare.py` give exactly our saved development and test aggregates, and the question selection and input checks return the same results as the originals on our files. We did not repeat training, encoding or timing.

## Changes made for this release

The training recipe, the scoring formulas, the seeds and the thresholds have the same syntax trees as what ran. The data selection gives the same results on our files; the checks around it changed as listed below. The SHA-256 of the files that ran:

| File | SHA-256 of what ran |
|---|---|
| `src/train.py` | `bf2577d3e27ce032f58e326f80af0aa609d2e06ca56b4fc359c444ea70457f29` |
| eight-block copy of `train.py` | `4337064cd7ea99a4b718922e286100309a944ea08d9821e8bf4879afd80285ac` |
| `src/sources.json` (unchanged) | `2914aec73a633476d6de73ad1495d4fdcec76c6fd7f111650586c6241f31dfbb` |
| `src/prepare.py` | `b945e7581f259f7f6bc7088a0ccc25f385f2a00796629e6151dedff19c456567` |
| `src/compare.py` | `9d5382562358d7938e0b7a8e696692decee28e2854ebb10c4164137186547e3e` |
| `src/inputs.py` | `a6f0e7493c183483eb3ae2d1cda042699d81a7abf359c99b23764e0a55dff91a` |
| `src/evaluate.py` | `b756fc32cd6e3a2a8d9a2fe49e034761c8976ad4e473b9d4524bcfef6c03aa6d` |
| `src/holdout.py` | `9fab9b18fd7c10dab42a8239030c5b60c18a98fdbabcafb679c2e91e13e6f27e` |
| `src/recheck.py` | `b56d951be5aa3f31743a58caef77ebfc02be18c87c6d6918ab9e9225ce6141c5` |

- **All scripts:** they sit in one folder and read and write below `WORK_DIR`. Spaces, and in one place a pair of parentheses, were added where the publication check misread the code; this does not change what Python runs.
- **`train.py`:** the environment variables are now `WORK_DIR` and `SMOKE`; `sources.json` is read from the script's folder; the configuration file of our job runner is no longer recorded among the inputs; internal words were removed from the description, one variable name, two messages and the temporary folder name.
- **`prepare.py`:** removed the checks against the earlier registration, preparation plan and download list. The development input identities and the public base-weight hash are checked directly.
- **`compare.py`:** removed the use of our download list and of an earlier copy of the model catalog (the current catalog and the public file hashes are still checked); removed the checks of our run IDs, run record hashes, run logs and job configuration from the training audit; removed the check of our split list; of our own code files the plan now records only the published ones, and it no longer records our registration files or download tool or quotes the registration hash.
- **`inputs.py`:** removed the checks against the split list, the earlier trial record, the question hash table and the development vector file. The public catalog supplies the MIRACL file details, which are checked against the fixed benchmark identities.
- **`evaluate.py`:** removed the hash checks of our earlier development plan, result and document vectors.
- **`holdout.py`:** our split list and another project's registration file are no longer in the list of frozen files, the registration hash is no longer recorded, and one split name was reworded.
- **`recheck.py`:** spacing only.

## License

The code is under the MIT License, Copyright (c) 2026 Droidrive Inc.. `RIGHTS.md` has the license text and the license declarations of the upstream model and datasets.
