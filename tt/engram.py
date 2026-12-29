# SPDX-License-Identifier: Apache-2.0
"""Text-only Engram addressing for both lookup layers."""

import hashlib
import json
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

import numpy as np
import torch

CONFIG = Path(__file__).resolve().parents[1] / "config"


@dataclass(frozen=True)
class EngramHash:
    """The host lookup kernel consumes these four contiguous, signed int64 arrays."""

    token_map: torch.Tensor
    offsets: torch.Tensor
    primes: torch.Tensor
    multipliers: torch.Tensor

    @classmethod
    def from_checkpoint(cls, model_dir):
        """Check the original tokenizer on the lead host and its frozen mapping on every host."""
        assets = json.loads((CONFIG / "model_config.json").read_text())["assets"]
        if model_dir is not None:
            tokenizer = Path(model_dir) / "tokenizer.json"
            if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != assets["tokenizer_sha256"]:
                raise ValueError(f"Unexpected tokenizer at {tokenizer}")
        data = (CONFIG / "token_map.u32").read_bytes()
        if hashlib.sha256(data).hexdigest() != assets["token_map_sha256"]:
            raise ValueError("Engram token map checksum mismatch")
        return cls._from_map(np.frombuffer(data, dtype="<u4").astype(np.int64))

    @classmethod
    def from_tokenizer(cls, tokenizer):
        """Generate the compressed text vocabulary from the raw Rust tokenizer."""
        from tokenizers import Regex
        from tokenizers import normalizers as norm

        space = "\ue000"
        pipeline = norm.Sequence(
            [
                norm.NFKC(),
                norm.NFD(),
                norm.StripAccents(),
                norm.Lowercase(),
                norm.Replace(Regex(r"[ \t\r\n]+"), " "),
                norm.Replace(Regex("^ $"), space),
                norm.Strip(),
                norm.Replace(space, " "),
            ]
        )
        vocab = {}
        mapping = []
        for i in range(tokenizer.get_vocab_size(with_added_tokens=True)):
            text = tokenizer.decode([i], skip_special_tokens=False)
            # Incomplete UTF-8 bytes must keep their original, distinct identities.
            key = tokenizer.id_to_token(i) if "\ufffd" in text else (pipeline.normalize_str(text) or text)
            mapping.append(vocab.setdefault(key, len(vocab)))
        return cls._from_map(np.asarray(mapping, dtype=np.int64))

    @classmethod
    def _from_map(cls, mapping):
        if mapping.shape != (129280,) or not np.array_equal(np.unique(mapping), np.arange(99092)):
            raise ValueError("Invalid compressed vocabulary")
        # Each of the 48 hash columns has a distinct prime-sized bucket.
        sizes = []
        current = 16000001
        while len(sizes) < 48:
            if all(current % divisor for divisor in range(3, isqrt(current) + 1, 2)):
                sizes.append(current)
            current += 2
        sizes = torch.tensor(sizes, dtype=torch.long).reshape(2, 24)
        if sizes.sum(1).tolist() != [384006168, 384016682]:
            raise ValueError("Engram table layout mismatch")
        offsets = sizes.cumsum(1) - sizes
        limit = (2**63 - 1) // 99092 // 2
        factors = np.stack(
            [np.random.default_rng(layer * 10007).integers(limit, size=4, dtype=np.int64) for layer in (1, 14)]
        )
        return cls(torch.from_numpy(mapping), offsets, sizes.reshape(2, 3, 8), torch.from_numpy(2 * factors + 1))

    def __call__(self, ids):
        """Hash complete text sequences [..., length] into [..., length, 2, 24] table rows."""
        if ids.ndim == 0 or ids.dtype != torch.long or not ids.numel() or ids.min() < 0:
            raise ValueError("Expected nonempty, nonnegative int64 token IDs")
        compressed = self.token_map[ids]
        pad = self.token_map[2].expand(*compressed.shape[:-1], 3)
        history = torch.cat((pad, compressed), -1).unfold(-1, 4, 1).flip(-1)
        products = history.unsqueeze(-2) * self.multipliers
        value = products[..., 0]
        columns = []
        for i in range(3):
            value = value ^ products[..., i + 1]
            columns.append(value.unsqueeze(-1) % self.primes[:, i])
        return torch.cat(columns, -1) + self.offsets
