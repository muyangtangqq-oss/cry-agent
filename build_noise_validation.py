"""Build a multi-segment fold-3 noise validation bank without playback."""

import os
import time
import warnings

import numpy as np

from train_noise_robust_cause import background_sets, build_noise_bank

warnings.filterwarnings("ignore")

OUTPUT = os.path.expanduser(
    "~/.cache/cry-agent/noise_robust_validation_multi_v1.npz"
)


def main():
    started = time.time()
    backgrounds = background_sets()["validation"]
    print(
        f"building independent fold-3 bank with "
        f"{len(backgrounds)} backgrounds",
        flush=True,
    )
    features, metadata = build_noise_bank(
        backgrounds,
        segment_offset=0,
        max_per_file=3,
        snrs=(8.0, 10.0, 12.0),
        prefix="validation3",
        jobs=9,
    )
    np.savez_compressed(
        OUTPUT,
        x=features,
        meta=np.asarray(metadata, dtype=object),
    )
    print(
        f"saved {OUTPUT} {features.shape} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
