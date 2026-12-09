"""Entry point of the v11 encoder pretraining (docs/programme/encoder-v11.md).

    python -m masked_stellar_autoencoder.training.pretrain_v11 --config configs/pretrain-v11.yaml
    python -m masked_stellar_autoencoder.training.pretrain_v11 --config configs/pretrain-v11-smoke.yaml
    python -m masked_stellar_autoencoder.training.pretrain_v11 --config ... --describe   # model, bands, FI bands
    python -m masked_stellar_autoencoder.training.pretrain_v11 --config ... --estimate   # FLOPs, memory, MIG rows/s
    python -m masked_stellar_autoencoder.training.pretrain_v11 --config ... --max-steps 500  # stop early, resumable

Everything is read from the one config file (unknown keys fail); the run writes
``config.yaml``, ``manifest.json``, ``scalers.json``, ``metrics.jsonl`` and
``checkpoints/`` under ``run.output_dir`` and resumes from ``checkpoints/latest.pt``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# The 40 GB pilot held up to 43.7 GB for 29 GB allocated, with failed-then-retried
# allocations; expandable segments close that gap. Set before CUDA initialises.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from masked_stellar_autoencoder.v11.config import load_config


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="MSA v11 encoder pretraining")
    p.add_argument(
        "--config",
        required=True,
        help="YAML config (masked_stellar_autoencoder.v11.config)",
    )
    p.add_argument(
        "--describe",
        action="store_true",
        help="print bands, FI bands and parameter counts, then exit",
    )
    p.add_argument(
        "--estimate",
        action="store_true",
        help="print the FLOP/memory/throughput estimate, then exit",
    )
    p.add_argument(
        "--device",
        default=None,
        help="override run.device for --describe/--estimate only",
    )
    p.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=40.0,
        help="--estimate: memory of the target GPU slice (40 = H100 MIG 3g.40gb; the "
        "Nov 2026 pilot ran on 1g.12gb)",
    )
    p.add_argument(
        "--gpu-sms",
        type=int,
        default=60,
        help="--estimate: streaming multiprocessors of the target slice (3g 60, 1g 16, "
        "full H100 132)",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="override train.max_steps (pilots, resume tests); the schedule keeps "
        "its length",
    )
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.max_steps is not None:
        if args.max_steps <= 0:
            p.error("--max-steps must be > 0")
        cfg.train.max_steps = args.max_steps
    if args.estimate:
        from masked_stellar_autoencoder.v11.estimate import estimate

        est = estimate(
            cfg, device=args.device or "cpu", gpu_memory_gb=args.gpu_memory_gb,
            gpu_sms=args.gpu_sms,
        )  # fmt: skip
        print(json.dumps(est, indent=1))
        return 0
    from masked_stellar_autoencoder.v11.model import parameter_count
    from masked_stellar_autoencoder.v11.schema import describe
    from masked_stellar_autoencoder.v11.train import Pretrainer, build_components

    if args.describe:
        comp = build_components(cfg)
        info = {
            "contract": describe(comp.registry),
            "bands_read": [comp.registry.bands[i].name for i, *_ in comp.reader.plan],
            "fi_operator": None if comp.operator is None else comp.operator.to_dict(),
            "parameters": parameter_count(comp.model),
            "total_steps": cfg.total_steps,
        }
        print(json.dumps(info, indent=1))
        return 0
    last = Pretrainer(cfg).run()
    print(
        json.dumps(
            {"final": {k: v for k, v in last.items() if not isinstance(v, dict)}}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
