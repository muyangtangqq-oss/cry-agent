"""Append one newly audited source family to an existing noise bank."""

import argparse
import os
import time
import warnings

import numpy as np

from train_noise_robust_cause import (
    BACKGROUND_CATEGORIES,
    background_sets,
    build_noise_bank,
)

warnings.filterwarnings("ignore")

BASE_CACHE = os.path.expanduser(
    os.environ.get(
        "CRY_AGENT_INCREMENTAL_BASE_NOISE_CACHE",
        "~/.cache/cry-agent/noise_robust_cause_pain_v2.npz",
    )
)
OUTPUT_CACHE = os.path.expanduser(
    os.environ.get(
        "CRY_AGENT_INCREMENTAL_OUTPUT_NOISE_CACHE",
        "~/.cache/cry-agent/noise_robust_cause_pain_v3.npz",
    )
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="ccbysa4_fiveclass",
    )
    parser.add_argument("--jobs", type=int, default=9)
    args = parser.parse_args()
    started = time.time()

    if not os.path.isfile(BASE_CACHE):
        raise FileNotFoundError(BASE_CACHE)
    old = np.load(BASE_CACHE, allow_pickle=True)
    old_train_meta = old["train_meta"].tolist()
    old_validation_meta = old["validation_meta"].tolist()
    old_train_files = {row["file"] for row in old_train_meta}
    old_validation_files = {
        row["file"] for row in old_validation_meta
    }

    backgrounds = background_sets()
    new_train_x, new_train_meta = build_noise_bank(
        backgrounds["train"],
        segment_offset=1,
        max_per_file=4,
        snrs=(3.0, 5.0, 8.0, 10.0, 12.0, 15.0),
        prefix="incremental-train",
        jobs=args.jobs,
        source_filter={args.source},
    )
    new_validation_x, new_validation_meta = build_noise_bank(
        backgrounds["validation"],
        segment_offset=0,
        max_per_file=1,
        snrs=(3.0, 5.0, 8.0, 10.0, 12.0),
        prefix="incremental-validation",
        jobs=args.jobs,
        source_filter={args.source},
    )

    new_train_files = {row["file"] for row in new_train_meta}
    new_validation_files = {
        row["file"] for row in new_validation_meta
    }
    assert not (new_train_files & old_train_files)
    assert not (new_validation_files & old_validation_files)

    os.makedirs(os.path.dirname(OUTPUT_CACHE), exist_ok=True)
    np.savez_compressed(
        OUTPUT_CACHE,
        train_x=np.vstack([
            old["train_x"].astype(np.float32),
            new_train_x.astype(np.float32),
        ]),
        train_meta=np.asarray(
            old_train_meta + new_train_meta, dtype=object
        ),
        validation_x=np.vstack([
            old["validation_x"].astype(np.float32),
            new_validation_x.astype(np.float32),
        ]),
        validation_meta=np.asarray(
            old_validation_meta + new_validation_meta, dtype=object
        ),
    )
    print(
        f"saved {OUTPUT_CACHE}: "
        f"train={len(old_train_meta) + len(new_train_meta)} "
        f"(+{len(new_train_meta)}), "
        f"validation={len(old_validation_meta) + len(new_validation_meta)} "
        f"(+{len(new_validation_meta)}), "
        f"backgrounds={len(BACKGROUND_CATEGORIES)}, "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
