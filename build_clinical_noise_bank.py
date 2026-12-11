"""Build an IFPaLVD-only fold-3 noise bank without audio playback."""

import os
import time
import warnings

import numpy as np

from train_noise_robust_cause import background_sets, build_noise_bank

warnings.filterwarnings("ignore")

OUTPUT = os.path.expanduser(
    os.environ.get(
        "CRY_AGENT_CLINICAL_NOISE_BANK",
        "~/.cache/cry-agent/ifpalvd_noise_validation_v1.npz",
    )
)


def main():
    started = time.time()
    backgrounds = background_sets()["validation"]
    print(
        f"building IFPaLVD pain bank with {len(backgrounds)} fold-3 "
        "backgrounds",
        flush=True,
    )
    features, metadata = build_noise_bank(
        backgrounds,
        segment_offset=0,
        max_per_file=12,
        snrs=(3.0, 5.0, 8.0, 10.0),
        prefix="ifpalvd-validation",
        jobs=9,
        label_filter={"pain"},
        source_filter={"ifpalvd"},
        all_snrs=True,
    )
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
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
