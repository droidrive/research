import sys
import huggingface_hub as hub, numpy as np, onnxruntime as ort
from transformers import BertTokenizerFast
folder = sys.argv[1] if len(sys.argv) > 1 else hub.snapshot_download("Droidrive/bge-small-en-v1.5-fast-query", token=False)
tokenizer = BertTokenizerFast.from_pretrained(folder, local_files_only=True)
inputs = tokenizer("Represent this sentence for searching relevant passages: How do I renew a library card?", truncation=True, max_length=512, return_tensors="np")
options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
session = ort.InferenceSession(f"{folder}/model.onnx", options, providers=["CPUExecutionProvider"])
query = session.run(["last_hidden_state"], dict(inputs))[0] [0, 0]
query = query / np.linalg.norm(query)
assert query.shape == (384,)
assert np.isfinite(query).all() and np.isclose(np.linalg.norm(query), 1.0)
print("shape", query.shape, "norm", float(np.linalg.norm(query)))
