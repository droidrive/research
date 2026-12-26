import sys
import huggingface_hub as hub, numpy as np, onnxruntime as ort
from transformers import BertTokenizerFast
folder = sys.argv[1] if len(sys.argv) > 1 else hub.snapshot_download("Droidrive/all-MiniLM-L6-v2-fast-query", token=False)
tokenizer = BertTokenizerFast.from_pretrained(folder, local_files_only=True)
inputs = tokenizer("When does the museum reopen?", truncation=True, max_length=256, return_tensors="np")
options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
session = ort.InferenceSession(f"{folder}/model.onnx", options, providers=["CPUExecutionProvider"])
vector = session.run(["last_hidden_state"], dict(inputs))[0] [0].mean(axis=0)
vector = vector / np.linalg.norm(vector)
assert vector.shape == (384,)
assert np.isfinite(vector).all() and np.isclose(np.linalg.norm(vector), 1.0)
print("shape", vector.shape, "norm", float(np.linalg.norm(vector)))
