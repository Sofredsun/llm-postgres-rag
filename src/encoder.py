from functools import lru_cache

import numpy as np

MODEL = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
MAX_TOKENS = 512
PASSAGE_STRIDE = 64
DIMENSIONS = 768

ENCODER = {
    "model": MODEL,
    "revision": REVISION,
    "dimensions": DIMENSIONS,
    "query_prefix": "query: ",
    "passage_prefix": "passage: ",
    "max_tokens": MAX_TOKENS,
    "passage_token_overlap": PASSAGE_STRIDE,
    "pooling": "masked mean; L2 per window; mean and L2 across passage windows",
    "similarity": "cosine",
}


class E5Encoder:
    def __init__(self, cache_dir):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        options = {"revision": REVISION, "cache_dir": cache_dir, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
        self.model = AutoModel.from_pretrained(MODEL, use_safetensors=True, **options).eval()

    def passages(self, texts):
        # Each window is encoded as a passage, including its own E5 prefix.
        tokenizer = self.tokenizer
        prefix = tokenizer(ENCODER["passage_prefix"], add_special_tokens=False)["input_ids"]
        window_size = MAX_TOKENS - len(prefix) - tokenizer.num_special_tokens_to_add()
        step = window_size - PASSAGE_STRIDE
        windows = []
        counts = []
        for content in tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]:
            start = 0
            count = 0
            while True:
                windows.append(tokenizer.build_inputs_with_special_tokens(prefix + content[start:start + window_size]))
                count += 1
                if start + window_size >= len(content):
                    break
                start += step
            counts.append(count)
        vectors = self._encode(windows)
        pooled = np.stack([part.mean(axis=0) for part in np.split(vectors, np.cumsum(counts)[:-1])])
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def query(self, text):
        inputs = self.tokenizer(
            ENCODER["query_prefix"] + text, truncation=True, max_length=MAX_TOKENS,
        )
        return self._encode([inputs["input_ids"]])[0]

    def _encode(self, windows):
        torch = self.torch
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(windows), 8):
                inputs = self.tokenizer.pad(
                    {"input_ids": windows[start:start + 8]}, padding=True, return_tensors="pt",
                )
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
                vectors.append(torch.nn.functional.normalize(mean, dim=1).numpy())
        return np.concatenate(vectors)


@lru_cache(maxsize=1)
def get_encoder(cache_dir):
    return E5Encoder(cache_dir)
