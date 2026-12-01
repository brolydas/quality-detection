"""Package and reproduce a completed abaca baseline run without refitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, csv, hashlib, json, shutil, time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fiber_quality.abaca_baseline import Baseline, read_split
from fiber_quality.abaca import load_dataset, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    run=root/'outputs/abaca/baseline-v28'
    report=root/'reports/abaca/baseline'
    modeldir=root/'models/abaca_baseline'
    report.mkdir(parents=True,exist_ok=True);modeldir.mkdir(parents=True,exist_ok=True)
    shutil.copy2(run/'model.npz',modeldir/'model.npz')
    metrics=json.loads((run/'metrics.json').read_text())
    names,splits=load_dataset(run/'dataset/data.yaml')
    model=Baseline(modeldir/'model.npz')
    with (run/'test_predictions.csv').open(encoding='utf-8') as f:previous={r['filename']:r for r in csv.DictReader(f)}
    times=[];examples=[]
    for image,label in read_split(splits['test']):
        with Image.open(image) as im:r=model.predict(im)
        assert r['grade']==previous[image.name]['predicted_grade'],image.name
        times.append(r['latency_ms'])
        if len(examples)<8 and names[label] not in [v['true_grade'] for v in examples]:
            examples.append(dict(filename=image.name,true_grade=names[label],**r))
    metrics['fresh_checkpoint_predictions_reproduced']=len(times)
    metrics['single_image_feature_and_scoring_latency_ms']={
        'median':float(np.median(times)), 'p95':float(np.percentile(times,95)),
        'mean':float(np.mean(times)), 'samples':len(times),
        'scope':'PIL image loaded before timer; feature extraction and classifier included; disk I/O and camera capture excluded'}
    write_json(report/'metrics.json',metrics)
    write_json(report/'prediction_examples.json',examples)
    shutil.copy2(run/'test_predictions.csv',report/'test_predictions.csv')
    audit=json.loads((run/'dataset/audit.json').read_text())
    portable='\n'.join(f"{r['split']}|{Path(r['path']).name}|{r['file_sha256']}|{r['label_sha256']}" for r in audit['images'])
    archive_hash=None
    if args.archive:
        with Path(args.archive).open('rb') as f:archive_hash=hashlib.file_digest(f,'sha256').hexdigest()
    write_json(report/'dataset_audit_summary.json',dict(source=audit['source'],version=28,
        audit_passed=audit['audit_passed'],splits=audit['splits'],issues=audit['issues'],
        limitation=audit['limitation'],
        portable_manifest_sha256=hashlib.sha256(portable.encode()).hexdigest(),
        source_zip_sha256=archive_hash))
    import sklearn,skimage,cv2
    write_json(modeldir/'metadata.json',dict(task=metrics['task'],feature_version=metrics['feature_version'],
        selected_C=metrics['selected_C'],model_sha256=metrics['model_sha256'],
        software=dict(python=sys.version.split()[0],numpy=np.__version__,sklearn=sklearn.__version__,skimage=skimage.__version__,cv2=cv2.__version__),
        inference='Numeric NPZ loaded with allow_pickle=False; no external weights required.',
        validation_scope='Existing exported image splits; no batch/banana validation.'))
    cm=np.array(metrics['confusion_matrix']);labels=[n.split(' - ')[-1] for n in names]
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    ax.imshow(cm,cmap='Blues');ax.set(xticks=range(8),yticks=range(8),xticklabels=labels,yticklabels=labels,xlabel='Predicted grade',ylabel='Labelled grade',title=f'Abaca baseline: {metrics["test_accuracy"]:.1%} test accuracy (374 images)')
    for i in range(8):
        for j in range(8):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#222222')
    fig.savefig(report/'confusion_matrix.png',dpi=220);plt.close(fig)
    lines=['# Abaca v28: measured baseline results','',
        'Trained on the supplied AbacaFinalVLatest v28 YOLOv8 export on 1 December 2026. This fitted model classifies the whole image into one of eight abaca grades. It does not predict bounding boxes.','',
        '| Measure | Held-out result |','|---|---:|',
        f'| Accuracy | {metrics["test_accuracy"]:.4%} |',
        f'| Macro-F1 | {metrics["test_macro_f1"]:.4f} |',
        f'| Correct images | {int(np.trace(cm))}/374 |',
        '| Training / validation / test images | 9,594 / 426 / 374 |',
        f'| Selected Linear SVM C | {metrics["selected_C"]} |',
        f'| Median feature + scoring latency | {np.median(times):.2f} ms/image |','',
        '![Confusion matrix](../reports/abaca/baseline/confusion_matrix.png)','',
        'The descriptor combines spatial LAB/HSV histograms and HOG texture. StandardScaler is fitted on training data only. Three completed regularisation values are compared using validation macro-F1; the selected setting is refitted on training data only before test evaluation. A fourth C=1 trial was stopped after more than five CPU minutes without completing. No pretrained model or download was required.','',
        '| Grade | Precision | Recall | F1 | Test images |','|---|---:|---:|---:|---:|']
    for n in names:
        r=metrics['per_class'][n];lines.append(f'| {n} | {r["precision"]:.3f} | {r["recall"]:.3f} | {r["f1-score"]:.3f} | {int(r["support"])} |')
    lines += ['',
        'All 374 saved-checkpoint predictions were reproduced from image files. Numeric weights are in `models/abaca_baseline/model.npz`; predictions, metrics, example JSON and a dataset audit summary are in `reports/abaca/baseline/`. The model returns a decision margin, not a calibrated probability.','',
        'The export audit found no exact decoded-pixel or filename-family overlaps. Independent specimen and acquisition-batch IDs are unavailable, and near duplicates or colour/background shortcuts have not been ruled out. These scores describe this exported test split and do not establish generalisation to new factories, lighting, cameras or banana fibres. Latency excludes image loading and capture; it is not a measured camera frame rate.','',
        '## Run the fitted model','',
        'Install the project and its baseline extra (`python -m pip install -e ".[baseline]"`). Then:',
        '', '```bash','python -m fiber_quality.abaca_baseline predict --weights models/abaca_baseline/model.npz --image your_abaca.jpg','python -m fiber_quality.cli serve','```','',
        'Open `http://127.0.0.1:8000/abaca` and select the offline whole-image classifier. The YOLO option requires a separate detector checkpoint.','',
        'To reproduce fitting:', '', '```bash','python -m fiber_quality.abaca_baseline train --data data/abaca/data.yaml --output outputs/abaca/baseline-v28','python scripts/summarize_abaca_baseline.py','```','',
        '## YOLO status','',
        'YOLO training has not run. This runtime has a CPU-only PyTorch build, Ultralytics is absent, and network access blocked package installation. The existing YOLO/Colab pipeline remains available. Classification accuracy above must not be presented as detector mAP or as the dataset creator\'s published model result.','',
        'Dataset attribution: Team 12 Design Project Abaca (2025), *AbacaFinalVLatest*, version 28, Roboflow Universe, CC BY 4.0. https://universe.roboflow.com/team-12-design-project-abaca/abacafinalvlatest/dataset/28. Dataset images are not republished in this update.']
    (root/'docs/ABACA_BASELINE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(accuracy=metrics['test_accuracy'],macro_f1=metrics['test_macro_f1'],correct=int(np.trace(cm)),reproduced=len(times),latency=metrics['single_image_feature_and_scoring_latency_ms']),indent=2))


if __name__=='__main__':main()
