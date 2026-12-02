"""Prepare the limited, balanced chest X-ray subset for the lab.

Source: Chest X-Ray Images (Pneumonia), Kermany et al. 2018 (CC BY 4.0),
the same data as the Kaggle dataset paultimothymooney/chest-xray-pneumonia,
read from the Hugging Face mirror hf-vision/chest-xray-pneumonia.

What this script does
1. Reads the original images and their file names from the parquet file.
2. Extracts a patient ID from each file name:
     NORMAL     IM-0001-0001.jpeg          -> IM-0001
                NORMAL2-IM-0123-0001.jpeg  -> NORMAL2-IM-0123
     PNEUMONIA  person23_bacteria_102.jpeg -> person23
3. Samples a balanced subset (200 NORMAL + 200 PNEUMONIA = 400 images).
4. Splits it 70 / 15 / 15 into train / val / test at PATIENT level, separately
   for each class, so that no patient appears in more than one split
   (prevents patient-level data leakage).
5. Writes the original JPEG files to data/subset/<split>/<CLASS>/ and a
   data/subset/split.csv manifest.

No augmentation or resizing happens here: preprocessing and augmentation are
done in the notebook, and augmentation is applied to the training set only.

Usage:  python prepare_data.py
"""
from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEED = 42
PER_CLASS = 200
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
CLASS_NAMES = {0: "NORMAL", 1: "PNEUMONIA"}

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw_parquet" / "test-00000-of-00001.parquet"
URL = ("https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/"
       "resolve/main/data/test-00000-of-00001.parquet")
OUT = ROOT / "data" / "subset"


def patient_id(filename: str) -> str:
    stem = Path(filename).stem
    m = re.match(r"(person\d+)_", stem)
    if m:
        return m.group(1)
    m = re.match(r"((?:NORMAL2-)?IM-\d+)-\d+", stem)
    if m:
        return m.group(1)
    raise ValueError(f"Cannot parse patient id from {filename!r}")


def group_split(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Assign whole patients to splits until each split reaches its target size."""
    patients = np.array(sorted(df["patient"].unique()))
    rng.shuffle(patients)
    sizes = df.groupby("patient").size()
    n = len(df)
    targets = {"train": round(n * SPLITS["train"]), "val": round(n * SPLITS["val"])}
    assign, counts = {}, {"train": 0, "val": 0, "test": 0}
    for p in patients:
        if counts["train"] + sizes[p] <= targets["train"]:
            s = "train"
        elif counts["val"] + sizes[p] <= targets["val"]:
            s = "val"
        else:
            s = "test"
        assign[p] = s
        counts[s] += sizes[p]
    return df["patient"].map(assign)


def main() -> None:
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, RAW)

    table = pq.read_table(RAW).to_pandas()
    df = pd.DataFrame({
        "filename": table["image"].map(lambda d: d["path"]),
        "bytes": table["image"].map(lambda d: d["bytes"]),
        "label": table["label"].astype(int),
    })
    df["class"] = df["label"].map(CLASS_NAMES)
    df["patient"] = df["filename"].map(patient_id)
    print("Source pool:", df["class"].value_counts().to_dict())

    rng = np.random.default_rng(SEED)
    parts = []
    for label, cls in CLASS_NAMES.items():
        pool = df[df["label"] == label]
        # sample whole patients until PER_CLASS images are collected
        patients = np.array(sorted(pool["patient"].unique()))
        rng.shuffle(patients)
        chosen, total = [], 0
        sizes = pool.groupby("patient").size()
        for p in patients:
            if total + sizes[p] > PER_CLASS:
                continue
            chosen.append(p)
            total += sizes[p]
            if total == PER_CLASS:
                break
        sub = pool[pool["patient"].isin(chosen)].copy()
        sub["split"] = group_split(sub, rng)
        parts.append(sub)
    subset = pd.concat(parts, ignore_index=True)

    # leakage check: every patient belongs to exactly one split
    per_patient = subset.groupby("patient")["split"].nunique()
    assert (per_patient == 1).all(), "patient-level leakage detected"

    if OUT.exists():
        shutil.rmtree(OUT)
    for split, cls, name, data in zip(subset["split"], subset["class"],
                                      subset["filename"], subset["bytes"]):
        dest = OUT / split / cls / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    manifest = subset[["filename", "class", "label", "patient", "split"]]
    manifest.to_csv(OUT / "split.csv", index=False)

    print("\nImages per split and class:")
    print(pd.crosstab(manifest["split"], manifest["class"], margins=True))
    print("\nPatients per split:", manifest.groupby("split")["patient"].nunique().to_dict())
    print("Leakage check passed: no patient appears in more than one split.")
    print(f"Subset written to {OUT}")


if __name__ == "__main__":
    main()
