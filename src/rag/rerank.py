from __future__ import annotations

from typing import Any, Mapping, Sequence


class CrossEncoderReranker:
    def __init__(self, config: Mapping[str, Any], *, seed: int):
        self.model_name = str(config["model_name"])
        self.revision = str(config["revision"])
        self.max_length = int(config["max_length"])
        self.batch_size = int(config["batch_size"])
        self.num_threads = int(config["num_threads"])
        self.seed = int(seed)
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(self.num_threads)
        torch.manual_seed(self.seed)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=self.revision,
            trust_remote_code=False,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            revision=self.revision,
            trust_remote_code=False,
            use_safetensors=True,
        )
        if int(self._model.config.num_labels) != 1:
            raise RuntimeError("H8.2 ожидает один логит кросс-энкодера")
        self._model.to("cpu")
        self._model.eval()

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        import numpy as np
        import torch

        if self._model is None or self._tokenizer is None:
            self.load()
        assert self._model is not None and self._tokenizer is not None
        out: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = list(pairs[start : start + self.batch_size])
            encoded = self._tokenizer(
                [query for query, _ in batch],
                [passage for _, passage in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.inference_mode():
                logits = self._model(**encoded).logits
                if logits.ndim != 2 or logits.shape[1] != 1:
                    raise RuntimeError(f"Неожиданная форма логитов CE: {tuple(logits.shape)}")
                scores = torch.sigmoid(logits[:, 0]).detach().float().cpu().numpy()
            out.extend(float(x) for x in np.asarray(scores, dtype=np.float64))
        return out
