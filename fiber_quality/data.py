"""Checksummed source acquisition, derived dataset preparation, split validation."""
from __future__ import annotations
import csv
import hashlib
import json
import re
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://www.mvtec.com/research-teaching/datasets/mvtec-ad"
MIRROR = "https://huggingface.co/datasets/XavierZXY/MvT-tar/resolve/dc1c313de9de1be8e41fe6818dc43caac8601efa"
ARCHIVES = {
    "wood": {"sha256": "3757297ac2a266072eb4f25a97f805f5b37fd583492b20bd709f310736c1ea47", "bytes": 498057680},
    "carpet": {"sha256": "d9dd5064515a20bd75cf24d223c570579141abd72388beef892780b74dbaa85d", "bytes": 740285760},
}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()


def download(category):
    if category not in ARCHIVES:
        raise ValueError("Supported datasets: wood, carpet")
    p = ROOT / "data/raw" / (category + ".tar.xz")
    p.parent.mkdir(parents=True, exist_ok=True)
    expected = ARCHIVES[category]["sha256"]
    if p.exists() and sha256(p) == expected:
        return p
    temp = p.with_suffix(".part")
    req = urllib.request.Request(f"{MIRROR}/{category}.tar.xz?download=true", headers={"User-Agent": "FiberQualityLab/1.0 research"})
    with urllib.request.urlopen(req, timeout=90) as response, temp.open("wb") as out:
        while block := response.read(4 * 1024 * 1024):
            out.write(block)
    if sha256(temp) != expected:
        temp.unlink(missing_ok=True)
        raise ValueError("Dataset checksum mismatch; no data used")
    temp.replace(p)
    return p


def safe_extract(archive, target):
    target = Path(target).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            if not (m.isfile() or m.isdir()) or not (target / m.name).resolve().is_relative_to(target):
                raise ValueError("Unsafe archive member")
        tar.extractall(target, filter="data")


def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(category, seed=42):
    archive = download(category)
    raw = ROOT / "data/raw/extracted"
    safe_extract(archive, raw)
    source = raw / category
    normal = sorted((source / "train/good").glob("*.png"))
    if not normal:
        raise ValueError(f"Unexpected archive structure: {source}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(normal))
    calibration = set(order[:max(19, int(np.ceil(len(normal) * .2)))].tolist())
    rows = []
    dest = ROOT / "data/processed" / category
    for split_dir in ["train", "test"]:
        for path in sorted((source / split_dir).glob("*/*.png")):
            defect = path.parent.name
            split = "test" if split_dir == "test" else ("calibration" if normal.index(path) in calibration else "train")
            relative = path.relative_to(source)
            out = dest / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as im:
                im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR).save(out)
            mask_rel = ""
            if split == "test" and defect != "good":
                mask_src = source / "ground_truth" / defect / (path.stem + "_mask.png")
                mask_dest = dest / "ground_truth" / defect / mask_src.name
                mask_dest.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(mask_src) as im:
                    im.convert("L").resize((224, 224), Image.Resampling.NEAREST).save(mask_dest)
                mask_rel = mask_dest.relative_to(ROOT).as_posix()
            rows.append(dict(path=out.relative_to(ROOT).as_posix(), domain=category, split=split,
                             label=int(defect != "good"), defect=defect,
                             group_id=f"mvtec:{category}:{relative.as_posix()}",
                             source_sha256=sha256(path), sha256=sha256(out), mask_path=mask_rel))
    manifest = ROOT / "data" / f"{category}_manifest.csv"
    write_manifest(manifest, rows)
    validate_manifest(manifest)
    (dest / "PROVENANCE.json").write_text(json.dumps(dict(dataset="MVTec AD", category=category,
        publisher=SOURCE, download_mirror=MIRROR, archive_sha256=ARCHIVES[category]["sha256"],
        license="CC-BY-NC-SA-4.0", modifications="RGB bilinear resize to 224x224; masks nearest-neighbor; seeded train/calibration split",
        seed=seed, note="Derived demonstration dataset, not banana fiber or lotus fiber."), indent=2))
    print(f"Prepared {category}: {len(rows)} images. Manifest: {manifest}", flush=True)
    return manifest


def read_manifest(path):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
    return rows


def validate_manifest(path, verify_hashes=True):
    rows = read_manifest(path)
    if not rows:
        raise ValueError("Empty manifest")
    seen_groups, seen_hashes, seen_paths = {}, {}, set()
    for r in rows:
        if r["split"] not in {"train", "calibration", "test"}:
            raise ValueError("Invalid split")
        if r["split"] != "test" and r["label"] != 0:
            raise ValueError("Only normal samples may enter training or calibration")
        if r["label"] not in {0, 1}:
            raise ValueError("Labels must be 0 or 1")
        if r["path"] in seen_paths:
            raise ValueError("Duplicate manifest path")
        seen_paths.add(r["path"])
        for value, seen in [(r["group_id"], seen_groups), (r["sha256"], seen_hashes), (r.get("source_sha256", r["sha256"]), seen_hashes)]:
            if not value:
                raise ValueError("Missing group/hash")
            if value in seen and seen[value] != r["split"]:
                raise ValueError("Group or exact image duplicate leaked across splits")
            seen[value] = r["split"]
        p = (ROOT / r["path"]).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file():
            raise ValueError("Image must be inside repository")
        if verify_hashes and sha256(p) != r["sha256"]:
            raise ValueError(f"Image checksum mismatch: {r['path']}")
    if len({r['domain'] for r in rows}) != 1:
        raise ValueError("One domain per model required")
    if not any(r["split"] == "train" for r in rows) or not any(r["split"] == "calibration" for r in rows):
        raise ValueError("Training and calibration splits required")
    return rows


def import_custom(input_csv, domain, output, seed=42):
    """Import expert-labeled local images. Split physical specimen groups first.

    Input columns: path,group_id,label. Optional split=train|calibration|test.
    Labels: 0=expert accepted normal, 1=expert visible anomaly.
    Every frame/crop from a physical specimen must share its group_id.
    """
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", domain):
        raise ValueError("Domain must start with a lowercase letter and contain only lowercase letters, digits, underscore or hyphen")
    with Path(input_csv).open(newline="") as f:
        source = list(csv.DictReader(f))
    if not source or any(not r.get("group_id") for r in source):
        raise ValueError("Non-empty physical specimen group_id required")
    if not all(r.get("split") for r in source):
        if any(r.get("split") for r in source):
            raise ValueError("Provide all splits or none")
        # Reserve test specimens before any feature fitting. Test includes all
        # defective groups; normal groups alone are split train/calibration/test.
        bad = {r['group_id'] for r in source if int(r['label']) == 1}
        good = sorted({r['group_id'] for r in source} - bad)
        if len(good) < 30:
            raise ValueError("At least 30 normal specimen groups required for automatic split; provide explicit splits otherwise")
        rng = np.random.default_rng(seed)
        good = np.array(good)[rng.permutation(len(good))]
        n = len(good)
        test = set(good[:max(1, int(.2*n))]) | bad
        calibration = set(good[max(1, int(.2*n)):max(1, int(.2*n)) + max(19, int(.2*n))])
        for r in source:
            r['split'] = 'test' if r['group_id'] in test else ('calibration' if r['group_id'] in calibration else 'train')
    rows = []
    for i, r in enumerate(source):
        p = Path(r['path']).expanduser()
        if not p.is_absolute():
            p = Path(input_csv).resolve().parent / p
        out = ROOT / 'data/processed' / domain / r['split'] / f'{i:06d}.png'
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(p) as im:
            im.convert('RGB').resize((224,224), Image.Resampling.BILINEAR).save(out)
        rows.append(dict(path=out.relative_to(ROOT).as_posix(), domain=domain, split=r['split'], label=int(r['label']),
                         defect='expert_label', group_id=r['group_id'], source_sha256=sha256(p), sha256=sha256(out), mask_path=''))
    write_manifest(output, rows)
    return validate_manifest(output)
