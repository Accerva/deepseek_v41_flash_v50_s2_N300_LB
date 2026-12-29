# SPDX-License-Identifier: Apache-2.0
"""B16C8 single-window launcher. The dry run requires only Python."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__:
    from ..tt.model_config import CONFIG, RuntimeConfig
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from models.demos.deepseek_v41_flash_v50_s2.tt.model_config import CONFIG, RuntimeConfig


def run(config: RuntimeConfig):
    if config.dry_run:
        profile = config.model
        for key in ("operators", config.ctx, config.draft_plan):
            json.loads((CONFIG / "programs" / f"{key}.json").read_text())
        if config.mode != "dspark":
            json.loads((CONFIG / "corpora" / f"{config.mode}_{config.ctx}.json").read_text())
        return dict(
            runtime=asdict(config),
            profile=asdict(profile),
            prefix_tokens=4096,
            target_layers=40,
            draft_layers=3,
            hardware_checked=False,
        )
    from models.demos.deepseek_v41_flash_v50_s2.tt.mesh import RANK, finish, open_mesh
    from models.demos.deepseek_v41_flash_v50_s2.tt.model import DeepSeekV41FlashModel

    d = open_mesh()
    try:
        model = DeepSeekV41FlashModel(d, config)
        try:
            result = model.run()
            return {k: v for k, v in result.items() if k not in ("by_rank", "generated")} if not RANK else None
        finally:
            model.close()
    finally:
        finish(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctx", choices=("4k", "512k", "1m"), default="4k")
    parser.add_argument("--mode", choices=("dspark", "rag", "code"), default="dspark")
    parser.add_argument("--draft", choices=("ctrl", "sweet"), default="ctrl")
    parser.add_argument("--audit", action="store_true", help="Audit resident W13 and all verification nodes")
    parser.add_argument("--ledger", action="store_true", help="Instrument a separate 1m dspark ctrl run")
    parser.add_argument("--dry-run", action="store_true", help="Validate local profiles without opening a device")
    config = RuntimeConfig(**vars(parser.parse_args()))
    result = run(config)
    if result is not None:
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
