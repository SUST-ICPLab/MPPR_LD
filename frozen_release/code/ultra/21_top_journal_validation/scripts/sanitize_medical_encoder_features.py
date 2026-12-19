from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert trusted internal NPZ object strings to pickle-free Unicode arrays.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    trusted = np.load(args.input, allow_pickle=True)
    converted = {}
    converted_keys = []
    for key in trusted.files:
        value = np.asarray(trusted[key])
        if value.dtype == object:
            value = value.astype(str)
            converted_keys.append(key)
        converted[key] = value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **converted)
    verified = np.load(args.output, allow_pickle=False)
    if set(verified.files) != set(converted):
        raise RuntimeError("sanitized archive keys changed")
    if any(np.asarray(verified[key]).dtype == object for key in verified.files):
        raise RuntimeError("sanitized archive still contains object arrays")
    write_json(args.receipt, {
        "status": "PASS_PICKLE_FREE_MEDICAL_FEATURE_ARCHIVE",
        "input": str(args.input).replace("\\", "/"),
        "input_sha256": sha256_file(args.input),
        "output": str(args.output).replace("\\", "/"),
        "output_sha256": sha256_file(args.output),
        "keys": sorted(converted),
        "object_to_unicode_keys": sorted(converted_keys),
        "allow_pickle_required_for_output": False,
        "numeric_features_changed": False,
    })
    print("PASS_PICKLE_FREE_MEDICAL_FEATURE_ARCHIVE")


if __name__ == "__main__":
    main()
