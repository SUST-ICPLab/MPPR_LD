#!/usr/bin/env python3
"""Corrected, auditable entry point for formal Step19C High64 training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import torch

import train_high64_formal as implementation
from high64_common import project_q2, project_unit_noise_q2
from three_scale_common import repo_path


@torch.inference_mode()
def fixed_validate(ema, loader, schedule, scale, mean, std, device, seed):
    ema.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    values: List[float] = []
    for raw, low, condition in loader:
        raw, low, condition = [value.to(device).float() for value in (raw, low, condition)]
        clean = project_q2(raw / scale)
        low = (low - mean) / std
        timesteps = torch.randint(0, schedule.timesteps, (len(clean),), generator=generator, device=device)
        noise = project_unit_noise_q2(torch.randn(clean.shape, generator=generator, device=device))
        noisy = project_q2(schedule.q_sample(clean, timesteps, noise))
        target = project_q2(schedule.v_target(clean, timesteps, noise))
        prediction = project_q2(ema(noisy, timesteps, low, condition))
        values.append(float(implementation.weighted_loss(prediction, target, condition).cpu()))
    return float(np.mean(values)) if values else float("nan")


def update_receipts(args) -> None:
    run_dir = args.output_dir / args.run_name
    base_path = Path(implementation.__file__).resolve()
    entry_path = Path(__file__).resolve()
    implementation_hashes = {
        "train_high64_formal_sha256": implementation.sha256_file(base_path),
        "train_high64_formal_entry_sha256": implementation.sha256_file(entry_path),
    }
    for name in ("run_contract.json", "training_summary.json"):
        path = run_dir / name
        value = json.loads(path.read_text(encoding="utf-8"))
        value.pop("official_validation_used", None)
        value["validation_used_for_checkpoint_selection"] = True
        value["generated_validation_not_scored_as_paired"] = True
        value["test_used"] = False
        value["implementation_hashes"] = implementation_hashes
        if name == "run_contract.json":
            value["validation_condition"] = "true_low32_only_paired_checkpoint_metric"
            value["formal_entry"] = repo_path(entry_path)
        implementation.write_json(path, value)


def main() -> None:
    args = implementation.parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("epochs, batch size and gradient accumulation must be positive.")
    original_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR

    def epoch_scheduler(optimizer, T_max, *scheduler_args, **scheduler_kwargs):
        del T_max
        return original_scheduler(optimizer, T_max=args.epochs, *scheduler_args, **scheduler_kwargs)

    implementation.validate = fixed_validate
    implementation.torch.optim.lr_scheduler.CosineAnnealingLR = epoch_scheduler
    implementation.train(args)
    update_receipts(args)
    print("[receipt] corrected formal High64 contract recorded", flush=True)


if __name__ == "__main__":
    main()
