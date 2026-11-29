"""Training and evaluation with persisted test predictions and timing evidence."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve, accuracy_score)
import torch
import torchvision

from .data import ROOT, validate_manifest, sha256, write_manifest
from .model import AnomalyModel, Embedder


def features_for(rows, embedder, batch_size=12):
    result = []
    for start in range(0, len(rows), batch_size):
        batch = []
        for r in rows[start:start+batch_size]:
            with Image.open(ROOT / r['path']) as im:
                batch.append(im.convert('RGB'))
        result.append(embedder.images(batch))
    return np.concatenate(result)


def train(manifest, output, seed=42, memory_size=4096):
    rows = validate_manifest(manifest)
    train_rows = [r for r in rows if r['split'] == 'train']
    calibration_rows = [r for r in rows if r['split'] == 'calibration']
    embedder = Embedder()
    start = time.perf_counter()
    train_features = features_for(train_rows, embedder)
    calibration_features = features_for(calibration_rows, embedder)
    model = AnomalyModel(embedder).fit_embeddings(train_features, calibration_features,
        domain=rows[0]['domain'], seed=seed, memory_size=memory_size,
        calibration_groups=[r['group_id'] for r in calibration_rows])
    model.meta.update(manifest_sha256=sha256(manifest), fit_seconds=round(time.perf_counter()-start, 3),
                      python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                      hardware=platform.processor() or platform.machine(), device='cpu', threads=torch.get_num_threads(),
                      train_paths=[r['path'] for r in train_rows], calibration_paths=[r['path'] for r in calibration_rows])
    model.save(output)
    print(f"Fitted {rows[0]['domain']} in {model.meta['fit_seconds']}s; threshold={model.meta['image_threshold']:.4f}", flush=True)
    return model


def overlay(image, heatmap, pixel_threshold):
    base = np.asarray(ImageOps.exif_transpose(image).convert('RGB').resize((224,224)), dtype=np.float32) / 255
    # Shared, calibration-referenced display scale; no per-image min-max scaling.
    relative = np.clip(heatmap / max(pixel_threshold*1.8,1e-12),0,1)
    colors = plt.get_cmap('inferno')(relative)[...,:3]
    return Image.fromarray(np.uint8(np.clip(.62*base+.38*colors,0,1)*255))


def evaluate(manifest, model_dir, output):
    rows = validate_manifest(manifest)
    test = [r for r in rows if r['split']=='test']
    if not test or len({r['label'] for r in test}) != 2:
        raise ValueError('Evaluation needs normal and anomalous test images')
    model = AnomalyModel.load(model_dir)
    if model.meta['manifest_sha256'] != sha256(manifest):
        raise ValueError('Manifest differs from fitted model; audit before evaluating')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    predicted, pixel_true, pixel_score = [], [], []
    maps, images = [], []
    model.predict(Image.open(ROOT / test[0]['path']), model.meta['domain'])  # warm-up, not timed
    for r in test:
        with Image.open(ROOT/r['path']) as im:
            image = im.convert('RGB')
        result, heatmap = model.predict(image, model.meta['domain'])
        predicted.append(dict(path=r['path'], label=r['label'], defect=r['defect'],
                              anomaly_score=result['anomaly_score'], prediction=int(result['anomaly_score']>model.meta['image_threshold']),
                              latency_ms=result['latency_ms']))
        mask = np.zeros((224,224),dtype=np.uint8)
        if r['mask_path']:
            with Image.open(ROOT/r['mask_path']) as m:
                mask=np.asarray(m.resize((224,224),Image.Resampling.NEAREST))>0
        if r['mask_path'] or r['label']==0:
            pixel_true.append(mask.reshape(-1)); pixel_score.append(heatmap.reshape(-1))
        maps.append(heatmap); images.append(image)
    y=np.array([r['label'] for r in predicted]); scores=np.array([r['anomaly_score'] for r in predicted]); yp=np.array([r['prediction'] for r in predicted])
    precision,recall,f1,_=precision_recall_fscore_support(y,yp,average='binary',zero_division=0)
    cm=confusion_matrix(y,yp,labels=[0,1])
    rng=np.random.default_rng(42); boot=[]
    # Stratified image bootstrap; physical sample identities are unavailable in MVTec.
    normal=np.flatnonzero(y==0); anomalous=np.flatnonzero(y==1)
    for _ in range(1000):
        idx=np.concatenate((rng.choice(normal,len(normal),replace=True),rng.choice(anomalous,len(anomalous),replace=True)))
        boot.append(roc_auc_score(y[idx],scores[idx]))
    metrics=dict(domain=model.meta['domain'], dataset='MVTec AD derived 224px' if model.meta['domain'] in ['wood','carpet'] else 'custom expert-labeled',
                 test_images=len(y),normal_images=int((y==0).sum()),anomalous_images=int((y==1).sum()),
                 image_auroc=float(roc_auc_score(y,scores)),image_auroc_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(),
                 average_precision=float(average_precision_score(y,scores)),accuracy=float(accuracy_score(y,yp)),
                 precision=float(precision),recall=float(recall),f1=float(f1),confusion_matrix=cm.tolist(),
                 confusion_matrix_order=['normal','anomaly'],normal_false_positive_rate=float(cm[0,1]/cm[0].sum()),
                 image_threshold=model.meta['image_threshold'],pixel_threshold=model.meta['pixel_threshold'],
                 threshold_selection='95% conformal normal calibration; no test-label tuning',
                 latency_ms_median=float(np.median([r['latency_ms'] for r in predicted])),
                 latency_ms_p95=float(np.percentile([r['latency_ms'] for r in predicted],95)),
                 banana_evaluation=False,grade_evaluation=False,manifest_sha256=sha256(manifest),model_sha256=model.meta['artifact_sha256'])
    if pixel_true and np.unique(np.concatenate(pixel_true)).size==2:
        pt=np.concatenate(pixel_true); ps=np.concatenate(pixel_score)
        metrics['pixel_auroc']=float(roc_auc_score(pt,ps))
        metrics['pixel_average_precision']=float(average_precision_score(pt,ps))
        pm=ps>model.meta['pixel_threshold']
        metrics['pixel_iou']=float(np.sum(pm & pt.astype(bool))/max(1,np.sum(pm | pt.astype(bool))))
        metrics['pixel_metric_note']='All 224x224 test pixels with ground-truth masks, plus normal images; coarse patch heatmaps, not precise fiber boundaries.'
    per_defect={}
    for d in sorted({r['defect'] for r in predicted}):
        subset=[r for r in predicted if r['defect']==d]
        per_defect[d]=dict(n=len(subset),anomaly_call_rate=float(np.mean([r['prediction'] for r in subset])))
    metrics['per_defect']=per_defect
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    write_manifest(output/'predictions.csv',predicted)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    fpr,tpr,_=roc_curve(y,scores);axes[0].plot(fpr,tpr,color='#087f8c',label=f"AUROC {metrics['image_auroc']:.3f}");axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out image ROC');axes[0].legend()
    axes[1].hist(scores[y==0],bins=12,alpha=.7,label='Normal',color='#087f8c');axes[1].hist(scores[y==1],bins=12,alpha=.6,label='Anomaly',color='#e67932');axes[1].axvline(model.meta['image_threshold'],color='black',linestyle='--');axes[1].set(title='Score distribution',xlabel='Anomaly distance');axes[1].legend()
    axes[2].imshow(cm,cmap='Blues');axes[2].set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Anomaly'],yticklabels=['Normal','Anomaly'],xlabel='Predicted',ylabel='Actual',title='Frozen-threshold confusion matrix')
    for i in range(2):
        for j in range(2):axes[2].text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.savefig(output/'evaluation.png',dpi=180);plt.close(fig)
    # Fixed examples chosen by source ordering: two normal and first of every defect.
    chosen=[]
    for label in [0,1]:
        seen=set()
        for i,r in enumerate(test):
            if r['label']==label and (r['defect'] not in seen or (label==0 and len(chosen)<2)):
                chosen.append(i);seen.add(r['defect'])
    fig,axes=plt.subplots(len(chosen),3,figsize=(8,len(chosen)*2.3),squeeze=False,layout='constrained')
    for row,i in enumerate(chosen):
        axes[row,0].imshow(images[i]);axes[row,0].set_title(test[i]['defect'])
        axes[row,1].imshow(overlay(images[i],maps[i],model.meta['pixel_threshold']));axes[row,1].set_title(f"Score {predicted[i]['anomaly_score']:.2f}")
        mask=np.zeros((224,224))
        if test[i]['mask_path']:mask=np.asarray(Image.open(ROOT/test[i]['mask_path']))
        axes[row,2].imshow(mask,cmap='gray');axes[row,2].set_title('Ground truth')
        for ax in axes[row]:ax.axis('off')
    fig.savefig(output/'examples.png',dpi=140);plt.close(fig)
    print(json.dumps({k:metrics[k] for k in ['domain','test_images','image_auroc','f1','latency_ms_median']},indent=2),flush=True)
    return metrics
