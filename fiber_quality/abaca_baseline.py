"""Offline, whole-image abaca grade classification with colour/HOG features.

This is a classification baseline, not an object detector. No pretrained
weights or network access are required. Use only images with one unique grade.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np
import cv2
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from skimage.feature import hog
from .abaca import audit_dataset, load_dataset, write_json

FEATURE_VERSION = 'lab-hsv-spatial-hist16-hog128-v1'


def features(image):
    rgb = np.asarray(image.convert('RGB')) if hasattr(image, 'convert') else image
    rgb = cv2.resize(rgb, (128,128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    parts = []
    for space in (lab,hsv):
        for y0,x0,y1,x1 in [(0,0,128,128),(0,0,64,64),(0,64,64,128),(64,0,128,64),(64,64,128,128)]:
            for c in range(3):
                hist = cv2.calcHist([space[y0:y1,x0:x1]], [c], None, [16], [0,180 if space is hsv and c==0 else 256]).ravel()
                parts.append(hist / max(float(hist.sum()),1))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    descriptor = hog(gray, orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2), block_norm='L2-Hys')
    return np.concatenate(parts+[descriptor]).astype(np.float32)


def read_split(folder):
    images = sorted(p for p in folder.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    records=[]
    for image in images:
        annotation=(folder.parent/'labels'/image.relative_to(folder)).with_suffix('.txt')
        labels={int(row.split()[0]) for row in annotation.read_text().splitlines() if row.strip()}
        if len(labels)!=1:
            raise ValueError(f'Baseline needs exactly one unique grade per image: {image}: {labels}')
        records.append((image,labels.pop()))
    return records


def run(data, output, c_values=(0.001,0.01,0.1), cached_audit=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    normalized=(out/'dataset/data.yaml') if cached_audit else audit_dataset(data,out/'dataset')
    if cached_audit and not json.loads((out/'dataset/audit.json').read_text())['audit_passed']:
        raise ValueError('Cached source audit did not pass')
    names,splits=load_dataset(normalized)
    records={s:read_split(p) for s,p in splits.items()}
    matrices={};targets={}
    for split,rows in records.items():
        cache=out/f'{split}_features.npz'
        # Cache bound to the audited image/label manifest to prevent stale reuse.
        audit_sha=hashlib.sha256((out/'dataset/audit.json').read_bytes()).hexdigest()
        if cache.exists():
            saved=np.load(cache,allow_pickle=False)
            if str(saved['audit_sha'])!=audit_sha or str(saved['feature_version'])!=FEATURE_VERSION:
                raise ValueError('Feature cache does not match this dataset/version')
            matrices[split]=saved['x'];targets[split]=saved['y'];continue
        xs=[];ys=[]
        for i,(image,label) in enumerate(rows):
            rgb=cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)
            xs.append(features(rgb));ys.append(label)
            if (i+1)%1000==0:print(f'{split}: extracted {i+1}/{len(rows)}',flush=True)
        matrices[split]=np.stack(xs);targets[split]=np.array(ys)
        np.savez_compressed(cache,x=matrices[split],y=targets[split],audit_sha=audit_sha,feature_version=FEATURE_VERSION)
    scaler=StandardScaler().fit(matrices['train'])
    xtrain=scaler.transform(matrices['train']);xval=scaler.transform(matrices['val'])
    candidates=[];best=None;best_score=-1
    for c in c_values:
        model=LinearSVC(C=c,class_weight='balanced',dual=False,max_iter=10000,random_state=42)
        start=time.perf_counter();model.fit(xtrain,targets['train'])
        pred=model.predict(xval)
        score=f1_score(targets['val'],pred,average='macro')
        candidates.append(dict(C=c,validation_accuracy=accuracy_score(targets['val'],pred),validation_macro_f1=score,fit_seconds=time.perf_counter()-start))
        print(candidates[-1],flush=True)
        if score>best_score:best_score=score;best=model
    # Do not refit on validation or tune after inspecting test results.
    start=time.perf_counter();scores=best.decision_function(scaler.transform(matrices['test']))
    pred=best.classes_[scores.argmax(axis=1)];elapsed=time.perf_counter()-start
    metrics=dict(status='measured_test_classification',task='whole_image_grade_classification',
        detector_map=None,feature_version=FEATURE_VERSION,classes=names,
        split_counts={s:len(r) for s,r in records.items()},validation_candidates=candidates,
        selected_C=best.C,selection='highest validation macro-F1; ties choose smaller C',
        test_accuracy=accuracy_score(targets['test'],pred),test_macro_f1=f1_score(targets['test'],pred,average='macro'),
        per_class=classification_report(targets['test'],pred,labels=list(range(8)),target_names=names,output_dict=True,zero_division=0),
        confusion_matrix=confusion_matrix(targets['test'],pred,labels=list(range(8))).tolist(),
        cached_feature_scoring_ms_per_image=1000*elapsed/len(pred),
        limitations=['Not an object detector; no predicted boxes or mAP.',
        'Existing export splits; specimen/batch independence is unverified.',
        'Colour/background shortcuts and near duplicates remain possible.',
        'No banana-fibre transfer, physical property or live camera validation.'])
    weights=out/'model.npz'
    np.savez_compressed(weights,mean=scaler.mean_,scale=scaler.scale_,coef=best.coef_,intercept=best.intercept_,classes=best.classes_,names=np.array(names),feature_version=FEATURE_VERSION)
    metrics['model_sha256']=hashlib.sha256(weights.read_bytes()).hexdigest()
    write_json(out/'metrics.json',metrics)
    with (out/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['filename','true_grade','predicted_grade','correct','decision_margin'])
        for (image,label),p,s in zip(records['test'],pred,scores):
            ordered=np.sort(s);w.writerow([image.name,names[label],names[int(p)],int(label==p),float(ordered[-1]-ordered[-2])])
    print(json.dumps(metrics,indent=2),flush=True)
    return metrics


class Baseline:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as d:
            self.data={k:d[k] for k in d.files}
        if str(self.data['feature_version'])!=FEATURE_VERSION:raise ValueError('Feature version mismatch')

    def predict(self,image):
        start=time.perf_counter();x=features(image)
        # Preserve StandardScaler's float32 in-place rounding from training.
        x-=self.data['mean'];x/=self.data['scale']
        scores=x@self.data['coef'].T+self.data['intercept']
        i=int(scores.argmax());order=np.sort(scores)
        return dict(task='whole_image_grade_classification',grade=str(self.data['names'][self.data['classes'][i]]),
                    decision_margin=float(order[-1]-order[-2]),confidence_probability=None,
                    latency_ms=1000*(time.perf_counter()-start),bounding_boxes=None,
                    banana_validated=False,physical_properties=None)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('train');t.add_argument('--data',required=True);t.add_argument('--output',default='outputs/abaca/baseline-v28')
    t=sub.add_parser('predict');t.add_argument('--weights',required=True);t.add_argument('--image',required=True)
    a=p.parse_args()
    if a.action=='train':run(a.data,a.output)
    else:
        from PIL import Image
        with Image.open(a.image) as im:print(json.dumps(Baseline(a.weights).predict(im),indent=2))


if __name__=='__main__':main()
