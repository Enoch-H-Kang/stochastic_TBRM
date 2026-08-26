#!/usr/bin/env python3
"""Validate two completed evaluation bundles as a matched publishable pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tbrm_alignment.paired_eval import validate_paired_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tbrm-dir", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument(
        "--allow-non-test",
        action="store_true",
        help="Permit a development pair; final publication validation requires test.",
    )
    args = parser.parse_args()
    report = validate_paired_eval(
        Path(args.tbrm_dir).expanduser().resolve(),
        Path(args.baseline_dir).expanduser().resolve(),
        require_test=not args.allow_non_test,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
