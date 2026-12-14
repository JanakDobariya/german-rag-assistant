"""Local multilingual embeddings with ONNX Runtime (no PyTorch needed).

Runs intfloat/multilingual-e5-base as an ONNX model. This gives the same
vectors as sentence-transformers, but avoids PyTorch, which often fails to
load on Windows (WinError 126). onnxruntime and tokenizers are already
installed as ChromaDB dependencies.

The model (~1.1 GB) is downloaded from Hugging Face on first use and cached.
"""
import os

import numpy as np

# Repos that publish an ONNX export of multilingual-e5-base, tried in order.
ONNX_SOURCES = [
    ("intfloat/multilingual-e5-base", "onnx/model.onnx"),
    ("Xenova/multilingual-e5-base", "onnx/model.onnx"),
]
MAX_TOKENS = 512
BATCH_SIZE = 16


def _cached_or_download(hf_hub_download, repo: str, onnx_file: str) -> tuple[str, str]:
    """Use the local cache if the model is already there (works offline), else download."""
    try:
        return (
            hf_hub_download(repo, "tokenizer.json", local_files_only=True),
            hf_hub_download(repo, onnx_file, local_files_only=True),
        )
    except Exception:  # noqa: BLE001 - not cached yet
        return hf_hub_download(repo, "tokenizer.json"), hf_hub_download(repo, onnx_file)


class OnnxEmbedder:
    def __init__(self, sources=None):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        errors = []
        for repo, onnx_file in sources or ONNX_SOURCES:
            try:
                print(f"Loading embedding model {repo} ...", flush=True)
                tokenizer_path, model_path = _cached_or_download(hf_hub_download, repo, onnx_file)
                break
            except Exception as error:  # noqa: BLE001 - try the next source
                errors.append(f"{repo}: {error}")
        else:
            raise RuntimeError("Could not download the ONNX model:\n" + "\n".join(errors))

        self.name = repo
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            if show_progress:
                print(f"  {min(start + BATCH_SIZE, len(texts))}/{len(texts)}", end="\r")
            vectors.append(self._encode_batch(batch))
        if show_progress:
            print()
        return np.vstack(vectors)

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids)
        last_hidden_state = self.session.run(None, feeds)[0]
        return mean_pool_and_normalize(last_hidden_state, attention_mask)


def mean_pool_and_normalize(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average token vectors (ignoring padding), then scale each to length 1.

    This is exactly how e5 models build one vector per text.
    """
    mask = mask[..., None].astype(hidden.dtype)
    summed = (hidden * mask).sum(axis=1)
    counts = np.clip(mask.sum(axis=1), 1e-9, None)
    pooled = summed / counts
    norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
    return pooled / norms
