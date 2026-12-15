# MiniLM long-document index

Search up to six parts of each document on CPU with a compact 4-bit index on disk.

![Opening FP32 found 571 source articles in the top ten, both ends FP32 found 587, six windows FP32 found 666, and six windows int4 found 670.](images/long-top10.png)

## Install

From this folder, run this with Python 3.10 or later.

```sh
pip install -r requirements.txt
```

## Quick start

Run the following in Python from this folder, or run `python example.py`. The first call downloads the pinned revision of `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. The example uses fictional documents and a temporary index.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from index import build, search

documents = [
    ("greenhouse", "The moonbase greenhouse grows basil under violet lamps."),
    ("hangar", "The moonbase hangar holds two ice survey rovers."),
    ("radio", "The radio room relays supply schedules to visiting crews."),
]
with TemporaryDirectory() as directory:
    path = Path(directory) / "articles.idx"
    build(documents, path)
    for document_id, score, start in search(path, "Where does the crew grow herbs?", k=3):
        print(document_id, round(score, 3), start)
```

Pass distinct, nonempty string IDs paired with document text. Each result contains the document ID, score, and starting token offset of its best-scoring window. Keep the text in your document store so you can display results by ID.

## What you get

The test ranked the same 800 articles for each of 800 generated English MLDR questions. Latency includes encoding the query and ranking the articles on one CPU thread, with the index already open.

| Test metric | First window FP32 | Six windows int4 |
| --- | ---: | ---: |
| Questions with the source in the top ten | 571 / 800 | 670 / 800 |
| Index size on disk | 1,247,464 bytes | 1,071,464 bytes |
| Median query latency | 14.002 ms | 14.525 ms |

## When not to use it

- If RAM is tight, the loaded FP32 vector array was six times as large as the first-window array. The 4-bit compression saves space on disk.
- If the use case depends on gains for human-written questions, the separate English MIRACL development check improved mean binary nDCG@10 by 0.025459, below the 0.050 target.
- If you only have an existing first-window index, you need the original document text to build a new index. Very long documents can have gaps between sampled windows.

## How it works

The encoder samples up to six nearly evenly spaced windows of 254 content tokens per document. It mean-pools and normalizes the window embeddings. The index expands the stored 4-bit vectors to FP32 when opened. A document's best window score determines its rank. Queries use the first 254 content tokens.

[Measurements](MEASUREMENTS.md)

## License

Droidrive's code is [MIT-licensed](../LICENSE). The separately downloaded model is Apache-2.0 per its [Hugging Face model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
