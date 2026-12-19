#!/usr/bin/env python3
"""Bound entry point that supplies the formal no-batch-limit cross-fit field."""

from __future__ import annotations

import sys
from pathlib import Path

from train_mid32_crossfit import parser, train


def main() -> None:
    args = parser().parse_args()
    args.limit_train_batches = 0
    train(args)


if __name__ == "__main__":
    main()
