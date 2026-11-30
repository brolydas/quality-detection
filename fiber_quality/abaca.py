"""Abaca grade detection. Import/audit need PyYAML and Pillow; YOLO is lazy-loaded."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import hashlib
import json
import math
import os
import re
import time

import yaml
from PIL import Image, ImageOps

GRADES = tuple('Abaca Grade - ' + s for s in ('EF', 'G', 'H', 'I', 'JK', 'M1', 'S2', 'S3'))
SOURCE = 'https://universe.roboflow.com/team-12-design-project-abaca/abacafinalvlatest'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def canonical(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def load_dataset(data):
    """Resolve an exported YAML without executing its optional download field."""
    data = Path(data).resolve()
    cfg = yaml.safe_load(data.read_text(encoding='utf-8'))
    names = cfg['names']
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if len(names) != 8 or {canonical(n) for n in names} != {canonical(n) for n in GRADES}:
        raise ValueError('Expected exactly the eight Abaca Grade labels; found ' + repr(names))
    root = Path(cfg.get('path', '.'))
    root = root if root.is_absolute() else (data.parent / root).resolve()
    splits = {}
    for split in ('train', 'val', 'test'):
        value = cfg.get(split)
        if not isinstance(value, str) or not value:
            raise ValueError(f'{split}: expected an image directory')
        p = Path(value)
        candidates = [p] if p.is_absolute() else [root / p, data.parent / p, data.parent / p.name]
        # Roboflow exports often use ../train/images relative to data.yaml.
        if not p.is_absolute():
            candidates.append(data.parent / ('valid' if split == 'val' else split) / 'images')
        found = next((q.resolve() for q in candidates if q.is_dir()), None)
        if found is None:
            raise ValueError(f'{split}: cannot locate image directory {value!r}')
        splits[split] = found
    if len(set(splits.values())) != 3:
        raise ValueError('Train, validation and test must be distinct directories')
    return names, splits


def audit_dataset(data, output):
    """Validate boxes/images and reject exact or filename-family split leakage.

    Filename families and decoded-pixel hashes are conservative screens, not
    evidence of independent physical specimens. Audit near duplicates manually.
    """
    names, splits = load_dataset(data)
    issues, rows, counts = [], [], {}
    hashes, families = defaultdict(set), defaultdict(set)
    for split, folder in splits.items():
        images = sorted(p for p in folder.rglob('*') if p.suffix.lower() in EXTENSIONS)
        if not images:
            issues.append(f'{split}: no images')
        labels = folder.parent / 'labels'
        classes = Counter()
        for image in images:
            relative = image.relative_to(folder)
            label = (labels / relative).with_suffix('.txt')
            with Image.open(image) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                rgb.load()
                digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            family = re.split(r'\.rf\.', image.stem)[0]
            hashes[digest].add(split)
            families[family].add(split)
            if not label.is_file():
                issues.append(f'Missing annotation: {label}')
                continue
            boxes = 0
            for line in label.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue  # An empty file explicitly denotes a background image.
                try:
                    values = list(map(float, line.split()))
                    if len(values) != 5 or not all(math.isfinite(x) for x in values):
                        raise ValueError()
                    cls, x, y, w, h = values
                    if cls != int(cls) or not 0 <= cls < len(names):
                        raise ValueError()
                    if not (w > 0 and h > 0 and -0.00001 <= x-w/2 <= x+w/2 <= 1.00001
                            and -0.00001 <= y-h/2 <= y+h/2 <= 1.00001):
                        raise ValueError()
                except ValueError:
                    issues.append(f'Invalid YOLO detection row in {label}: {line}')
                    continue
                classes[names[int(cls)]] += 1
                boxes += 1
            rows.append(dict(split=split, path=str(image), pixel_sha256=digest,
                             file_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                             label_sha256=hashlib.sha256(label.read_bytes()).hexdigest(),
                             filename_family=family, boxes=boxes))
        counts[split] = dict(images=len(images), boxes_by_class=dict(classes))
        absent = [n for n in names if classes[n] == 0]
        if absent:
            issues.append(f'{split}: classes without annotations: {absent}')
    for kind, mapping in [('decoded image', hashes), ('filename family', families)]:
        for key, memberships in mapping.items():
            if len(memberships) > 1:
                issues.append(f'Cross-split {kind}: {key}: {sorted(memberships)}')
    out = Path(output)
    manifest = dict(source=SOURCE, audit_passed=not issues, splits=counts,
                    issues=issues, images=rows,
                    limitation='Specimen IDs unavailable; no guarantee of batch independence or absence of near duplicates.')
    write_json(out / 'audit.json', manifest)
    if issues:
        raise ValueError(f'Dataset audit failed ({len(issues)} issues); see {out / "audit.json"}')
    normalized = dict(path=str(Path(data).resolve().parent), names=names,
                      **{k: str(v) for k, v in splits.items()})
    target = out / 'data.yaml'
    target.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding='utf-8')
    return target.resolve()


def train(data, output, epochs=100, device='cpu', model='yolo11n.pt', batch=16):
    normalized = audit_dataset(data, Path(output) / 'dataset')
    from ultralytics import YOLO
    detector = YOLO(model)
    detector.train(data=str(normalized), epochs=epochs, imgsz=320, batch=batch,
                   device=device, workers=0, seed=42, deterministic=True,
                   patience=20, project=str(Path(output).resolve()), name='train',
                   exist_ok=False, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                   mosaic=0.0, mixup=0.0, fliplr=0.0, flipud=0.0)
    # v28 already augments training images. Preserve its held-out test split.
    weights = Path(detector.trainer.best).resolve()
    return evaluate(normalized, weights, Path(output) / 'test', device)


def evaluate(data, weights, output, device='cpu'):
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError('Trained abaca weights are required')
    normalized = audit_dataset(data, Path(output) / 'dataset')
    from ultralytics import YOLO, __version__
    detector = YOLO(str(weights))
    m = detector.val(data=str(normalized), split='test', imgsz=320, device=device,
                     workers=0, plots=True, save_json=True,
                     project=str(Path(output).resolve()), name='evaluation', exist_ok=False)
    # Do not report absent-class entries that Ultralytics fills with aggregate AP.
    per_class = {detector.names[int(i)]: float(m.box.maps[int(i)]) for i in m.box.ap_class_index}
    result = dict(status='measured_on_held_out_test', source=SOURCE,
                  weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  ultralytics_version=__version__, split='test',
                  map50=float(m.box.map50), map50_95=float(m.box.map),
                  precision=float(m.box.mp), recall=float(m.box.mr),
                  per_class_map50_95=per_class, speed_ms=m.speed,
                  evaluation_directory=str(m.save_dir),
                  scope='Abaca image labels only. Independent specimens and banana transfer unvalidated.')
    write_json(Path(output) / 'metrics.json', result)
    return result


class AbacaDetector:
    def __init__(self, weights=None):
        weights = Path(weights or os.environ.get('ABACA_WEIGHTS', 'models/abaca/best.pt'))
        if not weights.is_file():
            raise FileNotFoundError('Abaca weights missing. Train with python -m fiber_quality.abaca train first.')
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        if {canonical(n) for n in self.model.names.values()} != {canonical(n) for n in GRADES}:
            raise ValueError('Checkpoint does not contain the eight abaca grades')

    def predict(self, image, confidence=0.5):
        if not 0 <= confidence <= 1:
            raise ValueError('Confidence must be between zero and one')
        started = time.perf_counter()
        pred = self.model.predict(image, imgsz=320, conf=confidence, verbose=False)[0]
        boxes = []
        for b in pred.boxes:
            boxes.append(dict(grade=self.model.names[int(b.cls.item())],
                              confidence=float(b.conf.item()),
                              xyxy_px=[float(x) for x in b.xyxy[0].tolist()]))
        result = dict(material='abaca', detections=boxes,
                      decision='detected' if boxes else 'no_detection',
                      confidence_threshold=confidence,
                      latency_ms=1000*(time.perf_counter()-started),
                      physical_properties=None, banana_validated=False,
                      warning='Grade labels are model predictions. Confidence is not a calibrated probability of quality.')
        return result, Image.fromarray(pred.plot()[..., ::-1])


def predict_source(weights, source, output, confidence=0.5, frames=300):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    detector = AbacaDetector(weights)
    if Path(source).suffix.lower() in EXTENSIONS:
        with Image.open(source) as im:
            result, overlay = detector.predict(ImageOps.exif_transpose(im).convert('RGB'), confidence)
        write_json(out / 'prediction.json', result)
        overlay.save(out / 'prediction.jpg')
        return result
    import cv2
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise ValueError('Cannot open camera/video source')
    try:
        with (out / 'frames.jsonl').open('w', encoding='utf-8') as log:
            for frame in range(frames):
                ok, bgr = cap.read()
                if not ok:
                    break
                result, overlay = detector.predict(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), confidence)
                result.update(frame=frame, source_time_ms=cap.get(cv2.CAP_PROP_POS_MSEC))
                log.write(json.dumps(result, allow_nan=False) + '\n')
                overlay.save(out / 'latest.jpg')
    finally:
        cap.release()
    return {'output': str(out), 'status': 'finished'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('audit', 'train', 'evaluate', 'predict', 'download'):
        p = sub.add_parser(action)
        p.add_argument('--output', default='outputs/abaca/' + action)
        if action in ('audit', 'train', 'evaluate'):
            p.add_argument('--data', required=True)
        if action in ('train', 'evaluate'):
            p.add_argument('--device', default='cpu')
        if action in ('evaluate', 'predict'):
            p.add_argument('--weights', required=True)
        if action == 'train':
            p.add_argument('--epochs', type=int, default=100)
            p.add_argument('--batch', type=int, default=16)
            p.add_argument('--model', default='yolo11n.pt')
        if action == 'predict':
            p.add_argument('--source', required=True)
            p.add_argument('--confidence', type=float, default=0.5)
            p.add_argument('--frames', type=int, default=300)
        if action == 'download':
            p.add_argument('--version', type=int, default=28)
    a = parser.parse_args()
    if a.action == 'audit':
        result = str(audit_dataset(a.data, a.output))
    elif a.action == 'train':
        result = train(a.data, a.output, a.epochs, a.device, a.model, a.batch)
    elif a.action == 'evaluate':
        result = evaluate(a.data, a.weights, a.output, a.device)
    elif a.action == 'predict':
        result = predict_source(a.weights, a.source, a.output, a.confidence, a.frames)
    else:
        key = os.environ.get('ROBOFLOW_API_KEY')
        if not key:
            parser.error('Set ROBOFLOW_API_KEY locally; never commit it or put it in notebook output.')
        from roboflow import Roboflow
        dataset = Roboflow(api_key=key).workspace('team-12-design-project-abaca').project('abacafinalvlatest').version(a.version).download('yolov8', location=a.output)
        result = {'dataset': dataset.location}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
