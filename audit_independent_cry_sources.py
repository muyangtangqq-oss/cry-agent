"""Audit newly found independent infant-audio sources without playback.

The only new audio audited by this program is the public GIVE example set.
The audit validates OSF hashes, inventories labels and speaker groups, checks
for internal byte/PCM duplicates, and compares the audio with the current
training cache using exact hashes and the existing 95-dimensional model
features. Waveforms are decoded only for fingerprinting; no output audio
device is opened.

The report also records other independent-source leads found during the
research pass. Those remote sources are not downloaded or promoted here.
"""

import argparse
import hashlib
import json
import os
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from train_combined_v2 import extract_features, segs


DATA_ROOT = Path(os.path.expanduser("~/cry-data"))
BASE_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))
GIVE_ROOT = DATA_ROOT / "audit" / "give"
GIVE_EXAMPLES = GIVE_ROOT / "examples"
GIVE_METADATA = GIVE_ROOT / "GIVE_subset_summary.csv"
GIVE_OSF_FOLDER = (
    "https://api.osf.io/v2/nodes/nd894/files/osfstorage/"
    "69c3bb04444774c4ab1d2528/"
)
OUTPUT_JSON = "reports/independent_cry_source_search.json"
OUTPUT_MD = "reports/independent_cry_source_search.md"


def threshold_counts(values, thresholds=(0.999, 0.995, 0.99, 0.98, 0.95)):
    return {
        str(threshold): int(np.count_nonzero(values >= threshold))
        for threshold in thresholds
    }


def file_and_pcm_hashes(path):
    path = Path(path)
    try:
        return {
            "path": str(path),
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
        }
    except Exception as error:
        return {"path": str(path), "error": repr(error)}


def standardize(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    mean = vectors.mean(axis=0, keepdims=True)
    scale = vectors.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    vectors = (vectors - mean) / scale
    vectors /= np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
    )
    return vectors.astype(np.float32)


def fetch_osf_listing():
    rows = []
    url = GIVE_OSF_FOLDER
    while url:
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    page = json.load(response)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        rows.extend(page["data"])
        url = page.get("links", {}).get("next")
    listing = []
    for item in rows:
        attributes = item["attributes"]
        listing.append({
            "name": attributes["name"],
            "size": attributes["size"],
            "sha256": attributes["extra"]["hashes"]["sha256"],
            "osf_id": item["id"],
            "download_url": item["links"]["download"],
        })
    return listing


def ensure_give_examples(download, offline=False):
    GIVE_EXAMPLES.mkdir(parents=True, exist_ok=True)
    listing_path = GIVE_EXAMPLES / "listing.json"
    if offline:
        if not listing_path.is_file():
            raise FileNotFoundError(
                f"{listing_path} is required with --offline"
            )
        listing = json.loads(listing_path.read_text(encoding="utf-8"))
    else:
        listing = fetch_osf_listing()
    listing_text = json.dumps(listing, indent=2)
    if listing_path.exists():
        saved = json.loads(listing_path.read_text(encoding="utf-8"))
        if saved != listing and not download:
            raise ValueError(
                f"{listing_path} differs from the current OSF listing; "
                "rerun with --download-examples to refresh"
            )
    if not listing_path.exists() or listing_path.read_text(
        encoding="utf-8"
    ) != listing_text:
        listing_path.write_text(
            listing_text,
            encoding="utf-8",
        )

    failures = []
    for item in listing:
        destination = GIVE_EXAMPLES / item["name"]
        needs_download = (
            not destination.exists()
            or destination.stat().st_size != item["size"]
        )
        if needs_download and not download:
            raise FileNotFoundError(
                f"{destination} is missing or incomplete; "
                "rerun with --download-examples"
            )
        if needs_download:
            print(f"downloading {item['name']}", flush=True)
            urllib.request.urlretrieve(
                item["download_url"], destination
            )
        digest = file_sha256(destination)
        if digest != item["sha256"]:
            failures.append({
                "file": item["name"],
                "expected": item["sha256"],
                "actual": digest,
            })
    if failures:
        raise ValueError(f"OSF checksum failures: {failures}")
    return listing


def duplicate_groups(rows):
    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for row in rows:
        if "error" in row:
            continue
        byte_groups[row["sha256"]].append(row["path"])
        pcm_groups[row["pcm_sha256"]].append(row["path"])
    byte_duplicates = [
        values for values in byte_groups.values() if len(values) > 1
    ]
    pcm_duplicates = [
        values for values in pcm_groups.values() if len(values) > 1
    ]
    return {
        "byte_duplicate_groups": len(byte_duplicates),
        "byte_duplicate_files": sum(map(len, byte_duplicates)),
        "pcm_duplicate_groups": len(pcm_duplicates),
        "pcm_duplicate_files": sum(map(len, pcm_duplicates)),
        "largest_byte_duplicate_group": max(
            (len(values) for values in byte_duplicates), default=1
        ),
        "largest_pcm_duplicate_group": max(
            (len(values) for values in pcm_duplicates), default=1
        ),
    }


def nearest_internal(features):
    normalized = standardize(features)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -1.0)
    nearest = similarity.argmax(axis=1)
    scores = similarity[np.arange(len(similarity)), nearest]
    return nearest, scores


def source_candidates():
    """Research findings that explain why no new cause training set qualified."""
    return [
        {
            "id": "enes_babycries",
            "name": "ENESBabyCries",
            "url": "https://doi.org/10.17605/OSF.IO/RU7NA",
            "labels": (
                "Parent and stopping-action causes; the primary everyday set "
                "has loneliness, hunger, and discomfort"
            ),
            "groups": (
                "44,605 cry events from 24 infants and 674 sessions; primary "
                "three-cause set has 39,201 events in 612 sessions"
            ),
            "license": (
                "OSF node license not declared; article CC BY 4.0 does not "
                "automatically license raw audio for redistribution"
            ),
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "New strongest independent three-cause validation candidate. "
                "A dedicated offline audit checks the audio hashes, duplicate "
                "structure, training overlap, and frozen-model metrics."
            ),
        },
        {
            "id": "babblecor",
            "name": "BabbleCor",
            "url": "https://doi.org/10.17605/osf.io/rz4tx",
            "labels": (
                "Canonical, non-canonical, junk, crying, and laughing "
                "vocalization categories; no cry cause or clinical-pain label"
            ),
            "groups": (
                "65,091 annotations for 14,982 clips, with 52 child/session "
                "identifiers and 48 distinct child IDs"
            ),
            "license": (
                "Public project currently exposes annotation CSVs, processing "
                "scripts, and rater survey data; no raw-audio license is stated"
            ),
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Not auditable as independent audio evidence. The original "
                "data endpoint currently returns 401, while the public project "
                "contains metadata and labels but no source recordings. Its "
                "8,106 disputed clips make the annotation distribution useful "
                "for protocol design, but no waveform, source hash, or frozen-"
                "model result can be produced from the public package alone."
            ),
        },
        {
            "id": "speech_maturity",
            "name": "SpeechMaturity",
            "url": "https://osf.io/tf3hq",
            "labels": (
                "Canonical, non-canonical, junk, crying, and laughing "
                "vocalization categories; no cry cause or clinical-pain label"
            ),
            "groups": (
                "Full release describes more than 1 million annotations and "
                "roughly 250,000 clips from over 400 children; the 2025 "
                "analysis uses 242,004 annotations for 64,636 balanced clips "
                "from 222 children and exposes a child_ID field"
            ),
            "license": (
                "OSF README and annotation schema are public; audio is held in "
                "private submodules that currently return 401, and no raw-audio "
                "license is stated"
            ),
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Strong pending independent sound-type pressure-set lead, but "
                "not yet auditable. Its child-disjunct protocol is appropriate "
                "for grouped evaluation, while the unpublished audio and "
                "possible child overlap with BabbleCor prevent a claim of "
                "source independence. Any future audit must access lawfully "
                "obtainable audio and exclude overlapping child IDs before "
                "computing hashes or frozen-model metrics."
            ),
        },
        {
            "id": "cryceleb",
            "name": "Ubenwa CryCeleb",
            "url": "https://huggingface.co/datasets/Ubenwa/CryCeleb2023",
            "labels": (
                "Manually segmented newborn cries for speaker verification; "
                "baby identity is available, but no cry cause or clinical-pain "
                "outcome"
            ),
            "groups": (
                "More than six hours from 786 newborns; metadata schema "
                "includes baby_id, period, chronological_index, file_name, "
                "and train/validation/test split"
            ),
            "license": (
                "Code repository is Apache-2.0, but that does not establish a "
                "license for the gated audio; dataset access requires a "
                "Hugging Face login"
            ),
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Strong speaker-grouped cry-domain stress candidate, but not "
                "yet auditable for cause or pain. Audio is gated and its "
                "reuse license was not verified. It is also an Ubenwa dataset, "
                "so child overlap with the separately described Ubenwa trigger "
                "cohort must be ruled out before claiming source independence."
            ),
        },
        {
            "id": "osf_melodic_interval_stimuli",
            "name": "OSF melodic-interval infant cry and babble examples",
            "url": "https://osf.io/vfzh9/",
            "labels": (
                "Five Freesound clips titled as crying and five titled as "
                "babble or cooing; the associated study measures melodic "
                "interval structure"
            ),
            "groups": (
                "10 public WAV files, one source recording per file; no child "
                "or session identifier"
            ),
            "license": (
                "Mixed per-file Freesound licenses: six CC0, one CC BY 3.0, "
                "one CC BY 4.0, and two CC BY-NC 4.0; no separate OSF project "
                "license"
            ),
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Offline audit verified 10 files and 350 two-second model "
                "segments. Internal and training exact byte/PCM overlap were "
                "zero, no segment reached 0.95 training similarity, and the "
                "highest training similarity was 0.841457. The balanced "
                "cry/babble sample is useful only for exploratory "
                "false-trigger stress because the labels are source titles, "
                "the recordings have no child key, and two files are "
                "non-commercial."
            ),
        },
        {
            "id": "osf_feedback_learning_cries",
            "name": "OSF feedback-learning infant cry clips",
            "url": "https://osf.io/kqzcm/",
            "labels": (
                "Thirty files supplied as infant-cry stimuli for a feedback-"
                "learning study; no event-level cause or clinical label"
            ),
            "groups": (
                "30 public WAV files numbered 01-30; no child, session, "
                "recording source, or upstream file identifier"
            ),
            "license": "No project-level or per-file raw-audio license stated",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Offline audit verified 30 files and found zero internal "
                "byte/PCM duplicates and zero exact training overlap. The "
                "highest training feature similarity was 0.841457 across the "
                "combined 40-file OSF audit. It remains exploratory only: the "
                "package has no child grouping, no non-cry controls, no "
                "causes, and no reusable audio license."
            ),
        },
        {
            "id": "give_public_examples",
            "name": "GIVE infant emotion vocalization examples",
            "url": "https://osf.io/nd894/",
            "labels": (
                "Positive, Neutral, or Negative audio-context valence plus "
                "babble, cry, growl, laugh, squeal, or vocalization type; no "
                "cry cause or clinical-pain outcome"
            ),
            "groups": (
                "36 public examples from 16 speaker IDs and 26 source "
                "recordings; the validated metadata describes 120 core items "
                "from 30 speakers, and the complete database requires a CISA "
                "academic request"
            ),
            "license": (
                "No OSF project-level raw-audio reuse license is declared; the "
                "article's CC BY 4.0 license does not by itself license audio"
            ),
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Exploratory speaker-aware vocal-type pressure set only. The "
                "36 selected examples have zero exact training overlap and no "
                "training feature match at 0.95 or above; the highest training "
                "similarity is 0.801835. The frozen primary/secondary gate "
                "accepts 10/11 cry files but also 13/25 non-cry vocalizations, "
                "including all four squeals. The public examples are not a "
                "population sample, the valence labels are context-derived "
                "rather than cry causes, and audio reuse terms remain "
                "unresolved. They cannot support formal cause, pain, or "
                "non-cry evaluation."
            ),
        },
        {
            "id": "cried_challenge",
            "name": "CRIED infant vocalization challenge corpus",
            "url": "https://doi.org/10.21437/Interspeech.2018-51",
            "labels": (
                "Neutral/positive mood vocalization, fussing, and crying; no "
                "cry cause or clinical-pain outcome"
            ),
            "groups": (
                "5,587 vocalizations from 20 healthy infants recorded at seven "
                "bi-weekly sessions from 4 to 16 weeks; official leave-one-"
                "subject-out training and subject-independent test split"
            ),
            "license": (
                "Challenge participants received an End User License "
                "Agreement. The official ComParE data page states that use "
                "outside the challenge must be negotiated with the data owner; "
                "no public raw-audio download or reuse grant is exposed."
            ),
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Strong closed lead for cry/fuss/non-positive-vocalization "
                "pressure testing and speaker/session generalization. The "
                "audio cannot be audited from a public artifact under the "
                "current access terms. It has no cry-cause or clinical-pain "
                "label, so even lawful access would support only a vocalization-"
                "state stress set."
            ),
        },
        {
            "id": "splan_hospital",
            "name": "SPLAN hospital infant cry database",
            "url": "https://doi.org/10.1109/SPed.2015.7343077",
            "labels": (
                "Hungry, pain, colic, and eructation; a hospital-collected "
                "everyday-cause and pain classification set"
            ),
            "groups": (
                "13,373 recordings reported from Sf. Pantelimon Hospital, "
                "Romania, for infants aged 0-3 months; no public file manifest "
                "or verified infant/session key was located"
            ),
            "license": (
                "No public raw-audio download, reuse grant, or repository DOI "
                "was located for the database"
            ),
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Strong closed three-cause plus pain-validation lead: the 2026 "
                "survey reports 5,536 hungry, 4,404 pain, 505 eructation, and "
                "225 colic recordings. It is not auditable until a lawfully "
                "obtained local package exposes source hashing, infant/session "
                "grouping, and reuse terms."
            ),
        },
        {
            "id": "osf_father_anger_stimuli",
            "name": "OSF father-anger cry and babble stimuli",
            "url": "https://osf.io/x24az/",
            "labels": (
                "One cry-condition and one babble-condition audio file sourced "
                "from Barr et al. (2014); no event-level cause or pain label"
            ),
            "groups": (
                "Two long composite WAV stimuli; no child, session, or "
                "source-recording manifest"
            ),
            "license": "No OSF project-level raw-audio license stated",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Useful as a false-trigger lead because both cry and babble "
                "conditions are downloadable, but not audited or promoted: "
                "the two files are long composites with no child or upstream "
                "source mapping, and the OSF project states no raw-audio reuse "
                "license."
            ),
        },
        {
            "id": "debarbaro_fuss_cry",
            "name": "deBarbaroFussCry naturalistic distress corpus",
            "url": "https://doi.org/10.21415/e2cw-me19",
            "labels": (
                "Binary cry/no-cry in the 44,129-clip predecessor and "
                "cry/fuss/non-distress in the newer daylong corpus"
            ),
            "groups": (
                "21 participants; 44,129 five-second binary clips and 174 "
                "recordings with the newer ternary annotations"
            ),
            "license": (
                "TalkBank membership, citation, deletion, and publication "
                "notification conditions apply"
            ),
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Strong new independent fuss/cry/non-distress candidate for "
                "testing false-trigger behavior and graded distress. The "
                "predecessor also provides 44,129 binary five-second clips. "
                "Neither has cry-cause labels, and downloading requires the "
                "site's authenticated member flow and data-use conditions. "
                "The related HomeBank DOIs are the 2021 cry corpus "
                "`10.21415/y4j3-qg85` and the 2026 fuss/cry corpus "
                "`10.21415/e2cw-me19`; they are not an additional independent "
                "source."
            ),
        },
        {
            "id": "notunkuribd",
            "name": "NotunKuriBD",
            "url": "https://doi.org/10.7910/DVN/A24KZU",
            "labels": "Binary uploader-provided birth asphyxia positive/negative",
            "groups": (
                "28,104 WAV files in 18 folds; no infant, session, or upstream "
                "source key"
            ),
            "license": (
                "CC0 distribution metadata; upstream rights are not "
                "documented for every constituent recording"
            ),
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Rejected. A full offline audit found 763 exact byte/PCM files "
                "already represented in training, including all 457 "
                "Donate-a-Cry-pattern filenames and 306 other files. V1 is "
                "content-contained in the full archive, and mixed filename "
                "families show that this is a repackage. Asphyxia negative is "
                "an undefined mixture rather than a validated non-cry set."
            ),
        },
        {
            "id": "baidu_hf_baby_cry",
            "name": "Baidu baby-cry Hugging Face repackage",
            "url": (
                "https://huggingface.co/datasets/"
                "p-j-r-1-2-3/Baby-Cry-Classification-Baidu"
            ),
            "labels": (
                "Folder labels for awake, diaper, hug, hungry, sleepy, and "
                "uncomfortable; the 228 test files are unlabeled"
            ),
            "groups": (
                "1,146 WAV files; no infant, session, source-recording, "
                "device, or upstream URL field"
            ),
            "license": (
                "Apache-2.0 uploader card; upstream audio rights and "
                "provenance are unspecified"
            ),
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Rejected for independent evaluation and training. A full "
                "offline audit found 468 exact byte-and-PCM training overlaps "
                "among 918 labeled files, covering all 160 hungry, all 160 "
                "uncomfortable, and all 144 sleepy files. Four unlabeled test "
                "files also match training. The archive has no grouping key or "
                "documented event protocol, and twelve files use an "
                "implausible 1.6 kHz sample rate."
            ),
        },
        {
            "id": "autism_cry_2020",
            "name": "Early autism screening infant cry corpus",
            "url": "https://doi.org/10.7910/DVN/LSTBQW",
            "labels": (
                "Clinician-confirmed ASD versus typically developing; no "
                "cry-cause or pain-event labels"
            ),
            "groups": (
                "62 children aged 18-53 months, 31 ASD and 31 TD, with "
                "originally reported subject-level train/test splits"
            ),
            "license": "CC0 1.0",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Accepted only as an independent subject-grouped domain stress "
                "set. The archive has 62 children and 550 files with zero exact "
                "training overlap; all 15 exact internal duplicate groups stay "
                "within one subject. It has no cause, non-cry, or pain-event "
                "labels, and its 18-53 month age range is far above the newborn "
                "target, so it cannot measure cause or clinical-pain accuracy."
            ),
        },
        {
            "id": "warlaumont_home_vocalizations",
            "name": "Warlaumont home vocalization public slice",
            "url": "https://doi.org/10.6084/m9.figshare.6108392",
            "labels": (
                "Event-level canonical, non-canonical non-reflexive, reflexive, "
                "and vegetative infant vocalizations plus adult utterance "
                "direction; no cry cause or clinical-pain label"
            ),
            "groups": (
                "10 detached five-minute sections from 4 anonymized children; "
                "476 infant and 783 adult annotated events"
            ),
            "license": "CC BY 4.0",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Accepted only as an independent subject-grouped domain stress "
                "set. The verified archive has zero exact training overlap and "
                "no candidate segment reaches 0.95 feature similarity to "
                "training. It labels vocalization classes, not cry events or "
                "causes; 16 malformed ELAN ranges are excluded from duration "
                "summaries."
            ),
        },
        {
            "id": "bouchet_dryad",
            "name": "Bouchet et al. newborn cry recognition",
            "url": "https://doi.org/10.5061/dryad.83bk3j9n2",
            "labels": (
                "Participant responses about own, assigned, or stranger baby; "
                "not event-level cry-cause labels"
            ),
            "groups": "Three experiments with participant and baby IDs",
            "license": "CC0 1.0",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Rejected for audio work. The 182 KB Dryad package contains "
                "only three Excel response files and no recordings or "
                "source-to-file audio manifest."
            ),
        },
        {
            "id": "nonlinear_acoustic_2025",
            "name": "Nonlinear acoustic baby-cry thermal-response stimuli",
            "url": "https://doi.org/10.5281/zenodo.15340602",
            "labels": "Adult facial thermal response to cry acoustic properties",
            "groups": (
                "23 cry sequences and 41 adult participants; source is stated "
                "as the ENES recording database"
            ),
            "license": "CC BY 4.0",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Not independent. The raw stimuli are derived from the ENES "
                "recording database, duplicate the same research source, and "
                "have no new event-level cause label."
            ),
        },
        {
            "id": "ifpalvd",
            "name": "IFPaLVD infant pain vocalization data",
            "url": "https://doi.org/10.6084/m9.figshare.21422054",
            "labels": "Clinical pre/post-procedure pain and cry labels",
            "groups": "21 pain-and-cry recordings with audio in the archive",
            "license": "raw-audio reuse rights unresolved",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Not independent: the current training cache already contains "
                "all 21 pain-and-cry recordings as 189 labeled segments. Keep "
                "it in grouped source-held-out training experiments only."
            ),
        },
        {
            "id": "infantcry_dbl",
            "name": "InfantCry-DBL",
            "url": "https://doi.org/10.17632/x493z8nmwc.2",
            "labels": (
                "Dunstan Baby Language `eairh`, `eh`, `heh`, `neh`, and "
                "`owh` categories"
            ),
            "groups": (
                "1,551 WAV clips: 337 canonical instructional clips and 1,214 "
                "in-the-wild clips; no published infant identity"
            ),
            "license": "CC BY 4.0",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Not independent. The current training cache already uses "
                "this exact corpus under sources `dbl` and `dbl_tier2`: 337 "
                "Tier-1 recordings (482 segments) and 1,002 Tier-2 recordings "
                "(1,235 segments). The five Dunstan categories are "
                "parent/annotator state descriptions rather than validated "
                "clinical outcomes, and the public manifest does not expose an "
                "infant ID."
            ),
        },
        {
            "id": "usf_mnpad_i",
            "name": "USF-MNPAD-I neonatal procedural/postoperative pain dataset",
            "url": "https://doi.org/10.1016/j.dib.2021.106796",
            "labels": "NIPS and N-PASS clinical pain scores",
            "groups": "58 neonates; behavioral/video-audio subset covers 45",
            "license": "signed research agreement; no public redistribution",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Strongest clinical lead. Eligible only if the user already "
                "has a legally obtained local copy under the data agreement."
            ),
        },
        {
            "id": "ubenwa",
            "name": "Ubenwa five-hospital newborn cry cohort",
            "url": "https://doi.org/10.1109/icasspw59220.2023.10193421",
            "labels": (
                "Staff-assigned pain, hunger, and discomfort triggers in a "
                "cause subset; neurological outcomes in a separate subset"
            ),
            "groups": (
                "4,312 recordings from 2,631 patients; cause subset reports "
                "267 discomfort, 200 hunger, and 682 pain recordings"
            ),
            "license": "labeled set used under license and not publicly available",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Excellent future external-validation cohort, but no public "
                "download or reuse grant. Do not request access without "
                "explicit user authorization."
            ),
        },
        {
            "id": "babycry_ujm_axa",
            "name": "BABYCRY-UJM-AXA",
            "url": "https://doi.org/10.5281/zenodo.19205929",
            "labels": (
                "Automatically detected cry sequences plus anthropometric, "
                "pregnancy, and delivery metadata"
            ),
            "groups": "107,312 cry sequences from 1,000 newborns with baby IDs",
            "license": "CC BY 4.0",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Independent grouped cry-domain stress candidate for adaptive "
                "pretraining or robustness tests. It has no pain-event or "
                "cry-cause labels. A remote content audit found 260 exact CRC "
                "duplicate groups: 151 same-baby pairs separated by exactly "
                "151 sequence numbers and 109 cross-baby pairs. It had zero "
                "exact filename overlap with the current training cache."
            ),
        },
        {
            "id": "lindova_dryad",
            "name": "Lindova et al. infant eliciting-situation recordings",
            "url": "https://doi.org/10.5061/dryad.qc431",
            "labels": (
                "Pain, isolation, demand for food, play, reunion, and after "
                "feeding"
            ),
            "groups": "19 infants aged 5-10 months",
            "license": "CC0 metadata archive",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "The Dryad archive contains only two Excel metadata/rating "
                "files and no recordings, so it cannot enter audio training "
                "or evaluation."
            ),
        },
        {
            "id": "chatterbaby",
            "name": "ChatterBaby pain/hunger/fussy corpus",
            "url": "https://doi.org/10.1038/s41390-019-0592-4",
            "labels": "Pain, hunger, and fussy states; parent-reported colic",
            "groups": "691 infants in the primary pain/hunger/fussy cohort",
            "license": "no public dataset artifact or reuse grant located",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "App-collected recordings are described in the paper but no "
                "public audio package, source-to-file manifest, or license "
                "was found."
            ),
        },
        {
            "id": "owlgebra_babycry",
            "name": "owlgebra-ai/babycry",
            "url": "https://huggingface.co/datasets/owlgebra-ai/babycry",
            "labels": "Positive versus distress valence",
            "groups": (
                "Per-clip Donate-a-Cry speaker IDs; ReCANVo speakers are ages "
                "6-23 rather than infants"
            ),
            "license": "dataset card license; source corpus terms still apply",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Merges ReCANVo, existing Donate-a-Cry, and ESC-50. It has no "
                "cry-cause labels, includes non-infant speakers, and its "
                "Donate-a-Cry IDs do not establish true infant grouping."
            ),
        },
        {
            "id": "axondata_infant_cry",
            "name": "AxonData infant cry detection dataset",
            "url": (
                "https://huggingface.co/datasets/"
                "AxonData/infant-cry-detection-dataset"
            ),
            "labels": "Cry versus non-cry detection",
            "groups": "No verified infant/session mapping in the public sample",
            "license": "CC BY public sample; paid full version",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "The public sample supports cry detection only. It has no "
                "cause labels or visible infant grouping, so it cannot support "
                "an independent cause or pain evaluation."
            ),
        },
        {
            "id": "kaggle_tinytalks",
            "name": "Kaggle TinyTalks infant cry reasons",
            "url": (
                "https://www.kaggle.com/datasets/nimrahhhhhhhh/"
                "tinytalks-infant-cry-reasons-3-classes"
            ),
            "labels": "Three advertised cry-reason classes",
            "groups": "No reliable infant/session mapping",
            "license": "Kaggle-derived dataset terms; upstream provenance mixed",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "The file listing contains existing donateacry__ recordings "
                "and train/test folders with likely leakage. It is not new "
                "independent data."
            ),
        },
        {
            "id": "kaggle_karim_four_class",
            "name": "Kaggle four-class infant cry dataset",
            "url": (
                "https://www.kaggle.com/datasets/karimeletriby/"
                "infant-cry-classification-4-classes"
            ),
            "labels": "Four advertised cry/classification classes",
            "groups": "No reliable infant/session mapping",
            "license": "CC BY-NC-SA-like terms; upstream provenance mixed",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Derived from Donate-a-Cry and other Kaggle data. The "
                "noncommercial license and lack of reliable speaker grouping "
                "rule it out for this production research path."
            ),
        },
        {
            "id": "kaggle_uac_butembo",
            "name": "Kaggle UAC Butembo infant cry dataset",
            "url": (
                "https://www.kaggle.com/datasets/"
                "staniherstaniher/uac-butembo-infant-cry"
            ),
            "labels": "Cry versus non-cry detection",
            "groups": "No reliable independent infant/session mapping",
            "license": "Kaggle-derived dataset terms; upstream provenance mixed",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Explicitly mixes Donate-a-Cry, ICSD, Sanmitha, and other "
                "Kaggle sources. It overlaps known training data and is "
                "detection-only."
            ),
        },
        {
            "id": "listener_classification_stimuli",
            "name": "Listener Classification Stimuli",
            "url": "https://doi.org/10.6084/m9.figshare.7461989",
            "labels": (
                "Vocal type labels including vowel, growl, squeal, raspberry, "
                "whisper, laugh, and cry"
            ),
            "groups": "10 infants aged 4-12 months",
            "license": "CC BY 4.0",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": True,
            "decision": (
                "Potential independent non-cause or vocal-type stress set. "
                "The OpenAlex/OAI record exposes 237 WAV links even though the "
                "Figshare download endpoint returns WAF/403. Labels are vocal "
                "types and the file-to-infant grouping remains unclear, so "
                "deduplication cannot yet qualify it for evaluation."
            ),
        },
        {
            "id": "dynamic_superb_parquet",
            "name": "Hugging Face DynamicSuperb infant-cry parquet",
            "url": (
                "https://huggingface.co/datasets/"
                "DynamicSuperb/Infant_Crying_Classification_Dataset"
            ),
            "labels": (
                "Hungry, needs burping, belly pain, discomfort, tired, lonely, "
                "cold/hot, scared, and don't know"
            ),
            "groups": (
                "414 embedded CAF files; no infant, session, upstream-source, "
                "or clinical outcome field"
            ),
            "license": "no license in the dataset card or mirror metadata",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Rejected as independent evidence. The current training cache "
                "already has 354 DynamicSuperb recordings with 2,079 segments "
                "under source `dynamic`. The parquet has exactly 354 labeled "
                "rows after removing 60 `don't know` rows. All 2,079 labeled "
                "segments reach >=0.999 feature similarity to those cached "
                "recordings, and 353 unique labeled files have exact decoded-"
                "PCM matches (one additional row is an internal duplicate)."
            ),
        },
        {
            "id": "fusscry_github_sample",
            "name": "Public fuss/cry event-label sample",
            "url": "https://github.com/longhornyash/fusscry-sample-dataset",
            "labels": (
                "Event intervals for fuss, cry, scream, and laugh; the README "
                "describes a separate non-distress class"
            ),
            "groups": (
                "Label archive exposes nine participant directories; no age, "
                "recording protocol, upstream source, or license"
            ),
            "license": "none stated",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Not auditable. The repository publishes small event-label CSVs, "
                "but its only linked sample-audio Drive file returns `the owner "
                "hasn't given you permission to download this file`. Raw audio "
                "rights, infant ages, and source provenance are also unstated."
            ),
        },
        {
            "id": "ntu_neonate_three_cause",
            "name": "NTU neonatal sleep/hunger/discomfort corpus",
            "url": "https://doi.org/10.1155/2021/7517313",
            "labels": (
                "Sleepy, hunger, and discomfort cries; the paper describes the "
                "third group as pain-induced in the acquisition section"
            ),
            "groups": (
                "29 neonates aged 1-10 days and 1,002 cries from a National "
                "Taiwan University Hospital Yunlin Branch study"
            ),
            "license": "no public audio artifact or reuse grant located",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "A meaningful independent cause-labelled clinical lead, but only "
                "the article and aggregate tables are public. No dataset DOI, "
                "download, infant-to-file manifest, or audio license was found, "
                "so it cannot be downloaded or audited."
            ),
        },
        {
            "id": "brown_pain_poster",
            "name": "Brown pain versus non-pain infant-cry poster",
            "url": "https://doi.org/10.7301/Z0J67DWC",
            "labels": "Poster reports pain-induced versus non-pain-induced cry work",
            "groups": "No public recordings or file manifest",
            "license": "poster record only",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Rejected for audio evaluation. The Brown repository item is a "
                "single PDF poster and exposes no audio datastream."
            ),
        },
        {
            "id": "baby2020",
            "name": "Baby2020 infant-cry database",
            "url": "https://doi.org/10.1109/ICCCS52626.2021.9449246",
            "labels": (
                "Hungry, sleepy, and wakeup cries, with parent or clinical "
                "staff labels"
            ),
            "groups": (
                "5,540 clips from over 100 healthy infants aged 0-3 months; "
                "structured filenames retain infant and segment information"
            ),
            "license": "no public audio artifact or reuse grant located",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "A strong independent everyday-cause lead, but the authors "
                "describe it as a developing private database. No public "
                "download, file manifest, or audio license was located. The "
                "later 2,190-clip 0-3 month subset is a source-selection "
                "question, not a new independent corpus."
            ),
        },
        {
            "id": "baby_chillanto",
            "name": "Baby Chillanto clinical cry database",
            "url": "https://doi.org/10.1109/MICAI.2008.73",
            "labels": (
                "Medical-doctor labels for asphyxia, deafness, hunger, normal, "
                "and pain cries"
            ),
            "groups": (
                "2,267 one-second cries from newborn to nine-month-old "
                "infants in the published experimental subset"
            ),
            "license": "access provided by the originating researchers",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "A clinically important pain-validation lead if a legally "
                "obtained local copy appears. Mirrors and pipeline repositories "
                "do not provide a public license or an infant/session manifest, "
                "so no download was attempted."
            ),
        },
        {
            "id": "jbpe_512_repackage",
            "name": "J-BPE 512-recording infant-cry benchmark",
            "url": "https://doi.org/10.18287/JBPE26.12.030305",
            "labels": (
                "Hungry, needs burping, belly pain, discomfort, tired, lonely, "
                "cold/hot, and scared"
            ),
            "groups": (
                "512 recordings attributed to the Baby Cry Sense mirror; no "
                "infant, session, upstream-recording, or clinical field"
            ),
            "license": "paper does not establish raw-audio reuse rights",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Rejected as independent evidence. Its eight labels and files "
                "trace to the already audited Kaggle `mennaahmed23/"
                "baby-cry-dataset` mirror, which is a repackage with no "
                "upstream grouping or clinical validation."
            ),
        },
        {
            "id": "crystal_reanalysis",
            "name": "CRYSTAL infant-grouped Donate-a-Cry reanalysis",
            "url": "https://doi.org/10.5281/zenodo.24523535",
            "labels": (
                "Five parent-tagged Donate-a-Cry reasons with grouped folds, "
                "calibration, and abstention outputs"
            ),
            "groups": (
                "Existing Donate-a-Cry recordings grouped by its app-instance "
                "identifier; no new independent audio"
            ),
            "license": (
                "code, folds, and outputs CC BY 4.0; Donate-a-Cry source terms "
                "continue to apply"
            ),
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Not a new data source. It is a useful grouped-evaluation "
                "reference on Donate-a-Cry, which already contributes 2,492 "
                "training segments under source `donate`. Its reported weak "
                "macro-F1 does not establish external performance for this "
                "system."
            ),
        },
        {
            "id": "dryad_caregiver_infant",
            "name": "Dryad caregiver-infant naturalistic recordings",
            "url": "https://doi.org/10.5061/dryad.612jm6473",
            "labels": (
                "Event-level cry, laugh, squeal, growl, vowel, and syllable "
                "annotations plus caregiver vocal type; no cry-cause label"
            ),
            "groups": (
                "91 recruited infant-caregiver dyads, 74 with paired autonomic "
                "data; event and arousal tables only"
            ),
            "license": "CC0 1.0",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Not auditable as an independent audio corpus. The verified "
                "CC0 package contains arousal, GPS, accelerometer, and vocal "
                "event tables but no microphone recordings. Its event timings "
                "could support future stress analysis only if raw audio is "
                "lawfully obtained separately."
            ),
        },
        {
            "id": "pandia",
            "name": "PANDIA public subset",
            "url": "https://doi.org/10.5281/zenodo.19727881",
            "labels": "Face-derived features and model split labels",
            "groups": "No verified infant/session IDs in the public subset",
            "license": "public record; does not supply raw audio",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "The public subset has 3,360 adult or synthetic/processed "
                "samples, no audio, and no usable event grouping."
            ),
        },
        {
            "id": "icsd_mmsp",
            "name": "ICSD / MMSP infant cry detection dataset",
            "url": "https://huggingface.co/datasets/hoyyu1/infant-cry-detection",
            "labels": "Cry versus non-cry detection",
            "groups": "No reliable infant/session mapping",
            "license": "mixed upstream sources; provenance unresolved",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Mixed CryCeleb, iFLYTEK, VoxCeleb, ESC-50, Cat Meowing, and "
                "DASEE sources; detection only and unusable for independent "
                "cause or pain labels."
            ),
        },
        {
            "id": "siccd",
            "name": "SICCD three-class infant-cry archive",
            "url": "https://doi.org/10.5281/zenodo.24964265",
            "labels": (
                "Uploader-provided Need Attention, Physical Pains, and Scared"
            ),
            "groups": (
                "2,248 recordings with train/validation/test split but no "
                "infant, session, upstream-source, or source-hash field"
            ),
            "license": "CC BY 4.0",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Rejected for independent evidence. There is no grouping key "
                "and no upstream mapping. Acoustic fingerprinting found 352 "
                "files at similarity >=0.95 against training and six at "
                ">=0.999."
            ),
        },
        {
            "id": "fauchon",
            "name": "Fauchon pain-expression stimuli",
            "url": "https://doi.org/10.5281/zenodo.12517397",
            "labels": "Adult-perceived pain expression, not clinical diagnosis",
            "groups": "80 resynthesized stimuli from 40 infant-context groups",
            "license": "public research package with reported reuse terms",
            "audio_public": True,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Keep as exploratory external evidence only. Resynthesized "
                "adult-rated cues do not equal event-level clinical pain."
            ),
        },
        {
            "id": "web_typology",
            "name": "Web-video cry typology corpus",
            "url": "https://doi.org/10.18653/2026.wac-1.29",
            "labels": (
                "Vaccination, discomfort, fussiness, colic, hunger, birth, "
                "sleepiness, overstimulation, other pain"
            ),
            "groups": "256 public web videos; 226 validated cases",
            "license": "paper CC BY; source media not redistributed",
            "audio_public": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "decision": (
                "Public URLs do not establish reusable audio rights or stable "
                "source-to-file provenance."
            ),
        },
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-examples", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--output-md", default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()

    if args.jobs != 1:
        print(
            "note: hashing and 36-file feature extraction run sequentially; "
            "--jobs is accepted for command compatibility",
            flush=True,
        )
    listing = ensure_give_examples(
        args.download_examples,
        offline=args.offline,
    )
    if len(listing) != 36:
        raise ValueError(f"expected 36 public GIVE examples, got {len(listing)}")
    if not GIVE_METADATA.exists():
        raise FileNotFoundError(GIVE_METADATA)
    if not BASE_CACHE.exists():
        raise FileNotFoundError(BASE_CACHE)

    metadata = pd.read_csv(GIVE_METADATA).set_index("File")
    names = [item["name"] for item in listing]
    missing_metadata = sorted(set(names) - set(metadata.index))
    if missing_metadata:
        raise ValueError(
            f"GIVE files missing from core metadata: {missing_metadata}"
        )
    sample_metadata = metadata.loc[names]
    candidate_paths = [GIVE_EXAMPLES / name for name in names]

    print("hashing GIVE examples and training-cache recordings", flush=True)
    candidate_hashes = [
        file_and_pcm_hashes(path) for path in candidate_paths
    ]
    with np.load(BASE_CACHE, allow_pickle=True) as cache:
        cache_features = cache["X"].astype(np.float64)
        cache_files = cache["files"].astype(str)
        cache_labels = cache["y"].astype(str)
        cache_sources = cache["sources"].astype(str)
    reference_paths = sorted(set(cache_files))
    reference_hashes = [
        file_and_pcm_hashes(path) for path in reference_paths
    ]

    path_labels = defaultdict(set)
    path_sources = defaultdict(set)
    for path, label, source in zip(
        cache_files, cache_labels, cache_sources
    ):
        path_labels[path].add(label)
        path_sources[path].add(source)

    candidate_bytes = {
        row["sha256"] for row in candidate_hashes if "error" not in row
    }
    candidate_pcm = {
        row["pcm_sha256"] for row in candidate_hashes if "error" not in row
    }
    reference_bytes = {
        row["sha256"] for row in reference_hashes if "error" not in row
    }
    reference_pcm = {
        row["pcm_sha256"] for row in reference_hashes if "error" not in row
    }

    print("extracting GIVE model features", flush=True)
    candidate_features = []
    candidate_rows = []
    for path in candidate_paths:
        audio, sample_rate = librosa.load(str(path), sr=16_000)
        for segment_index, segment in enumerate(segs(audio, sample_rate)):
            feature = extract_features(segment, sample_rate, loudness="peak")
            if feature is None:
                continue
            candidate_features.append(feature)
            row = sample_metadata.loc[path.name]
            candidate_rows.append({
                "file": path.name,
                "segment_index": segment_index,
                "valence": str(row["Valence"]),
                "type": str(row["Type"]),
                "speaker": str(row["Speaker"]),
                "age_range": str(row["Age_Range"]),
                "corpus": str(row["Corpus"]),
                "duration": round(float(row["Duration"]), 6),
            })
    candidate_features = np.asarray(candidate_features, dtype=np.float64)

    internal_nearest, internal_scores = nearest_internal(
        candidate_features
    )
    internal_matches = []
    seen_pairs = set()
    for index in np.argsort(-internal_scores):
        neighbor = int(internal_nearest[index])
        pair = tuple(sorted((int(index), neighbor)))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        internal_matches.append({
            "left": candidate_rows[pair[0]]["file"],
            "right": candidate_rows[pair[1]]["file"],
            "similarity": round(float(internal_scores[index]), 6),
        })
        if len(internal_matches) == 10:
            break

    combined = standardize(np.vstack([
        candidate_features,
        cache_features,
    ]))
    candidate_vectors = combined[: len(candidate_features)]
    reference_vectors = combined[len(candidate_features):]
    cross_similarity = candidate_vectors @ reference_vectors.T
    cross_nearest = cross_similarity.argmax(axis=1)
    cross_scores = cross_similarity[
        np.arange(len(cross_similarity)), cross_nearest
    ]
    cross_matches = []
    for index in np.argsort(-cross_scores)[:10]:
        reference = cache_files[int(cross_nearest[index])]
        cross_matches.append({
            **candidate_rows[int(index)],
            "reference": reference,
            "reference_labels": sorted(path_labels[reference]),
            "reference_sources": sorted(path_sources[reference]),
            "similarity": round(float(cross_scores[index]), 6),
        })

    sample_hashes = {
        row["path"]: row for row in candidate_hashes
    }
    audit = {
        "inventory": {
            "files": len(names),
            "segments": len(candidate_features),
            "speakers": int(sample_metadata["Speaker"].nunique()),
            "age_ranges": dict(sorted(Counter(
                sample_metadata["Age_Range"]
            ).items())),
            "valences": dict(sorted(Counter(
                sample_metadata["Valence"]
            ).items())),
            "source_types": dict(sorted(Counter(
                sample_metadata["Type"]
            ).items())),
            "corpora": dict(sorted(Counter(
                sample_metadata["Corpus"]
            ).items())),
        },
        "metadata_conflict": (
            "The paper says duration filtering restricted stimuli to non-cry "
            "and non-laughter vocalizations, while the public sample metadata "
            "marks 11/36 as cry and 2/36 as laugh."
        ),
        "duplicate_checks": {
            **duplicate_groups(candidate_hashes),
            "failed_candidate_hashes": sum(
                "error" in row for row in candidate_hashes
            ),
            "failed_training_hashes": sum(
                "error" in row for row in reference_hashes
            ),
            "exact_training_byte_matches": len(candidate_bytes & reference_bytes),
            "exact_training_pcm_matches": len(candidate_pcm & reference_pcm),
            "candidate_segments_at_feature_threshold": threshold_counts(
                cross_scores
            ),
            "internal_segments_at_feature_threshold": threshold_counts(
                internal_scores
            ),
            "top_training_matches": cross_matches,
            "top_internal_matches": internal_matches,
        },
        "sample_hashes": [
            sample_hashes[str(path)] for path in candidate_paths
        ],
        "source": {
            "name": "GIVE database public examples",
            "osf": "https://osf.io/nd894",
            "doi": "https://doi.org/10.1111/desc.70304",
            "sample_folder": GIVE_OSF_FOLDER,
            "license": (
                "No raw-audio license is stated on the OSF project. The "
                "article is CC BY, but the full database is academic-access "
                "by request from CISA."
            ),
            "label_semantics": (
                "Positive, Neutral, or Negative valence from perceptual "
                "validation. The metadata also carries a six-way source Type, "
                "but neither field is an event-level cry-cause or clinical "
                "pain diagnosis."
            ),
            "grouping": (
                "The validated core set has 120 vocalizations from 30 infants; "
                "the public folder contains 36 stratified examples from 16 "
                "speaker codes."
            ),
        },
        "decision": {
            "cause_training_candidate": False,
            "pain_training_candidate": False,
            "independent_noncause_candidate": False,
            "reason": (
                "No event-level cause/pain labels or clear audio reuse license, "
                "and the public subset is too small for model fitting. The "
                "metadata/paper type conflict also prevents treating it as a "
                "clean non-cry gate set."
            ),
        },
    }

    report = {
        "schema": "cry-agent-independent-source-search-v1",
        "playback": "none",
        "scope": (
            "Metadata, file hashes, decoded-PCM hashes, and model acoustic "
            "features only. No output audio device was opened."
        ),
        "reference": {
            "cache": str(BASE_CACHE),
            "segments": int(len(cache_features)),
            "unique_recordings": len(reference_paths),
        },
        "give_public_examples": audit,
        "source_candidates": source_candidates(),
        "conclusion": (
            "ENESBabyCries is the strongest newly found independent "
            "three-cause validation source, subject to its raw-audio license. "
            "Its dedicated audit found zero exact overlap with training but "
            "also exposed a major generalization gap: candidate v2 scored "
            "7.59%, the existing production SVC 25.57%, and the majority "
            "baseline 39.82%. IFPaLVD is not "
            "independent because it is already represented in the training "
            "cache. USF-MNPAD-I and the Ubenwa trigger subset remain stronger "
            "clinical validation leads but are access-controlled. "
            "deBarbaroFussCry is the strongest new independent "
            "fuss/cry/non-distress candidate for false-trigger testing, "
            "pending authenticated access. "
            "BABYCRY-UJM-AXA has substantial duplicate structure and is only "
            "a detection/domain-stress source. NotunKuriBD is rejected as a "
            "repackaged collection with 763 exact training overlaps, no "
            "infant/session grouping, and an undefined negative class. The "
            "Hugging Face Baidu repackage is also rejected: 468 of its 918 "
            "labeled files are exact training-cache copies, including all "
            "hungry, uncomfortable, and sleepy samples, and it has no "
            "infant/session key. The early-autism corpus is accepted only as "
            "a subject-grouped domain stress set: it has zero exact training "
            "overlap and its internal duplicates remain within subjects, but "
            "it has no cause or clinical-pain event labels."
            " The public Warlaumont home-vocalization slice is accepted only "
            "as another subject-grouped non-cause stress set: its labels cover "
            "vocalization types and adult utterance direction, not cry cause "
            "or pain. Baby2020 and Baby Chillanto remain potentially useful "
            "cause and clinical-pain leads, but neither now exposes an "
            "auditable public audio package with grouping and reuse terms. "
            "The J-BPE benchmark is another repackage of a previously audited "
            "Kaggle mirror, while CRYSTAL adds grouped methods and outputs on "
            "the existing Donate-a-Cry source rather than new independent "
            "audio. InfantCry-DBL is also source-contained: the active cache "
            "already holds 1,339 recordings and 1,717 segments from its Tier-1 "
            "and Tier-2 directories. The public Dryad caregiver-infant package "
            "contains arousal, sensor, and vocal-event tables but no microphone "
            "recordings, so it cannot support audio evaluation by itself. "
            "BabbleCor currently exposes labels but no source audio, while "
            "SpeechMaturity is a larger child-disjunct sound-type lead whose "
            "audio submodules remain private and whose child overlap with "
            "BabbleCor may have to be excluded. A separate offline audit of "
            "two public OSF stimulus projects verified 40 WAV files with zero "
            "exact training overlap, but neither exposes child/session IDs or "
            "cause/pain labels and one project states no audio license. "
            "CryCeleb is another strong speaker-grouped stress lead, pending "
            "gated access, license verification, and an overlap check against "
            "the Ubenwa trigger cohort. GIVE adds the first newly found public "
            "infant set in this pass with speaker and source-recording IDs: 36 "
            "selected public examples have zero exact training overlap and no "
            "training feature match at 0.95 or above, but the frozen cry gate "
            "accepts 13/25 non-cry vocalizations, including all four squeals. "
            "That pressure result is exploratory because the examples are "
            "selected, the full audio remains gated, and reuse terms are "
            "unresolved. CRIED is now the strongest closed pressure-set lead "
            "for cry/fuss/non-positive vocalizations, with 20 infants and seven "
            "longitudinal sessions under leave-one-subject-out evaluation, "
            "while SPLAN is the strongest newly identified closed cause-and-"
            "pain lead at a reported 13,373 recordings. Neither currently "
            "exposes original audio under a public reuse grant, so neither can "
            "be treated as audited data."
        ),
        "elapsed_seconds": None,
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    inventory = audit["inventory"]
    duplicate = audit["duplicate_checks"]
    lines = [
        "# Independent infant-audio source search",
        "",
        "No audio was played. This audit read waveform samples and computed",
        "metadata, hashes, and acoustic features only.",
        "",
        "## Public GIVE examples",
        "",
        "Source: https://osf.io/nd894",
        "Paper: https://doi.org/10.1111/desc.70304",
        "Raw-audio license: not stated for the OSF samples",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Public example files | {inventory['files']:,} |",
        f"| Unique speaker codes | {inventory['speakers']:,} |",
        f"| Internal byte duplicate files | "
        f"{duplicate['byte_duplicate_files']:,} |",
        f"| Internal PCM duplicate files | "
        f"{duplicate['pcm_duplicate_files']:,} |",
        f"| Exact training-cache byte matches | "
        f"{duplicate['exact_training_byte_matches']:,} |",
        f"| Exact training-cache PCM matches | "
        f"{duplicate['exact_training_pcm_matches']:,} |",
        f"| Highest training-cache feature similarity | "
        f"{cross_matches[0]['similarity']:.6f} |",
        "",
        "The 36 files are a balanced public slice of the validated 120-file",
        "core set: 12 Positive, 12 Neutral, and 12 Negative clips; nine",
        "clips from each age band; and 16 distinct speaker codes. Their",
        "metadata contains 13 `vls`, 11 `cry`, 4 `squeal`, 3 `growl`, 3",
        "`babble`, and 2 `laugh` source types.",
        "",
        audit["metadata_conflict"],
        "",
        "The source labels represent adult-perceived emotional valence.",
        "They are not event-level cry causes or clinical pain diagnoses.",
        "The article is CC BY, but that does not grant redistribution rights",
        "for the separately requested raw database; the OSF project itself",
        "does not state a raw-audio license.",
        "",
        "Decision: **not eligible for cause/pain training or independent",
        "evaluation, and not clean enough to serve as an independent non-cry",
        "gate set.**",
        "",
        "## Source board",
        "",
        "| Source | Labels | Grouping | Public audio / license | Status |",
        "|---|---|---|---|---|",
    ]
    for source in report["source_candidates"]:
        public = "yes" if source["audio_public"] else "no"
        lines.append(
            f"| {source['name']} | {source['labels']} | "
            f"{source['groups']} | {public}; {source['license']} | "
            f"{source['decision']} |"
        )
    lines.extend([
        "",
        "## Conclusion",
        "",
        report["conclusion"],
        "",
        "Production models and false-pain operating thresholds were not",
        "changed. No raw audio was written to this repository.",
        "",
    ])
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"report={args.output_md}", flush=True)


if __name__ == "__main__":
    main()
