# SPDX-License-Identifier: Apache-2.0
"""Capacity and execution policy. Loading this module does not open a device."""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"


@dataclass(frozen=True)
class ModelConfig:
    capacity: int
    tail_layers: int
    guard_kib: tuple[int, int]
    batch: int
    tree_nodes: int
    steps: int
    noise: int
    model_dir: Path

    @classmethod
    def load(cls, ctx):
        raw = json.loads((CONFIG / "model_config.json").read_text())
        profile = raw["contexts"][ctx]
        return cls(
            profile["capacity"],
            profile["tail_layers"],
            tuple(profile["guard_kib"]),
            raw["batch"],
            raw["tree_nodes"],
            raw["steps"],
            raw["dspark_noise_token_id"],
            Path(raw["assets"]["model"]),
        )


@dataclass(frozen=True)
class RuntimeConfig:
    ctx: str = "4k"
    mode: str = "dspark"
    draft: str = "ctrl"
    audit: bool = False
    ledger: bool = False
    dry_run: bool = False

    def __post_init__(self):
        if (
            self.ctx not in ("4k", "512k", "1m")
            or self.mode not in ("dspark", "rag", "code")
            or self.draft not in ("ctrl", "sweet")
        ):
            raise ValueError("Invalid capacity, workload or Draft")
        if self.ledger and (self.ctx, self.mode, self.draft) != ("1m", "dspark", "ctrl"):
            raise ValueError("The fixed input ledger requires 1m dspark ctrl")

    @property
    def model(self):
        return ModelConfig.load(self.ctx)

    @property
    def draft_plan(self):
        return self.draft + ("_4k" if self.ctx == "4k" else "")
