"""Natural material identification using real fabric close-ups, including Hessian.

This model identifies source material labels, not commercial fibre quality.
Hessian is a dataset label commonly associated with jute cloth; composition is
not chemically authenticated by this camera classifier.
"""
import csv,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,f1_score,log_loss
from .model import ROOT,Embedder,image_gate

LABELS=['Abaca','Cotton','Hessian','Linen','Silk','Wool']


def crops(image):
    im=ImageOps.exif_transpose(image).convert('RGB');im.thumbnail((768,768),Image.Resampling.LANCZOS)
    if min(im.size)<224:
        factor=224/min(im.size);im=im.resize((round(im.width*factor),round(im.height*factor)),Image.Resampling.BILINEAR)
    w,h=im.size
    return [im.crop((x,y,x+224,y+224)) for x,y in [(0,0),(w-224,0),(0,h-224),(w-224,h-224),((w-224)//2,(h-224)//2)]]


def image_features(images,embedder):
    patches=[p for im in images for p in crops(im)];features=[]
    for start in range(0,len(patches),15):
        maps=embedder.images(patches[start:start+15]);features.append(np.concatenate([maps.mean(axis=(1,2)),maps.std(axis=(1,2))],axis=1))
    descriptors=np.concatenate(features).reshape(len(images),5,-1)
    return np.concatenate([descriptors.mean(axis=1),descriptors.std(axis=1)],axis=1).astype(np.float32)


def read_rows():
    with (ROOT/'data/materials_manifest.csv').open() as f:return list(csv.DictReader(f))


def train_materials():
    rows=read_rows();embedder=Embedder();x=[];started=time.perf_counter()
    for start in range(0,len(rows),6):
        images=[]
        for row in rows[start:start+6]:
            p=ROOT/row['path']
            if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Material image hash mismatch')
            with Image.open(p) as im:images.append(im.convert('RGB'))
        x.append(image_features(images,embedder))
        if start%120==0:print('MATERIAL_FEATURES',start,'/',len(rows),flush=True)
    x=np.concatenate(x);y=np.array([int(r['label']) for r in rows]);train=np.array([r['split']=='train' for r in rows]);val=np.array([r['split']=='validation' for r in rows]);test=np.array([r['split']=='test' for r in rows])
    candidates={};validation={}
    for c in [.01,.1,1.0]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1500,class_weight='balanced',random_state=42));model.fit(x[train],y[train]);candidates[c]=model
        validation[c]=float(f1_score(y[val],model.predict(x[val]),average='macro'))
    best=max(validation,key=validation.get);model=candidates[best]
    # Heuristic confidence margin only. No assertion of calibrated probability or unknown-material detection.
    probabilities=model.predict_proba(x[test]);predicted=probabilities.argmax(axis=1)
    out=ROOT/'models/materials';out.mkdir(parents=True,exist_ok=True)
    scaler,linear=model.steps[0][1],model.steps[1][1]
    np.savez_compressed(out/'model.npz',mean=scaler.mean_,scale=scaler.scale_,coef=linear.coef_,intercept=linear.intercept_,classes=linear.classes_)
    metadata=dict(task='material_identification',labels=LABELS,encoder='frozen ResNet18 layer2/layer3',feature_dim=x.shape[1],
                  approach='five native 224px crops; patch mean/std; crop mean/std; StandardScaler; multinomial logistic regression',
                  selected_C=best,validation_macro_f1=validation,fit_seconds=round(time.perf_counter()-started,2),
                  model_sha256=hashlib.sha256((out/'model.npz').read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((ROOT/'data/materials_manifest.csv').read_bytes()).hexdigest(),
                  quality_grade_trained=False,physical_composition_authenticated=False,
                  split_note='Within-source contiguous image-index blocks: 0-89 fit, 90-119 validation, 120-149 test. Physical specimen IDs unavailable.')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    report=ROOT/'reports/materials';report.mkdir(parents=True,exist_ok=True)
    metrics=dict(accuracy=float(accuracy_score(y[test],predicted)),balanced_accuracy=float(balanced_accuracy_score(y[test],predicted)),macro_f1=float(f1_score(y[test],predicted,average='macro')),
                 log_loss=float(log_loss(y[test],probabilities,labels=np.arange(6))),confusion_matrix=confusion_matrix(y[test],predicted,labels=np.arange(6)).tolist(),labels=LABELS,
                 class_report=classification_report(y[test],predicted,target_names=LABELS,zero_division=0,output_dict=True),
                 split_counts={s:sum(r['split']==s for r in rows) for s in ['train','validation','test']},
                 scientific_scope='Within-source image-block holdout. Repeated views may depict the same physical cloth; this is not specimen-independent or external validation.')
    (report/'metrics.json').write_text(json.dumps(metrics,indent=2))
    with (report/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['path','actual_material','predicted_material','maximum_softmax_score'])
        for row,p,probs in zip([r for r in rows if r['split']=='test'],predicted,probabilities):w.writerow([row['path'],row['material'],LABELS[p],float(probs.max())])
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained');cm=np.array(metrics['confusion_matrix']);ax.imshow(cm,cmap='Greens');ax.set(xticks=range(6),yticks=range(6),xticklabels=LABELS,yticklabels=LABELS,xlabel='Predicted material',ylabel='Source label',title='Natural-material identification | held-out image blocks');ax.tick_params(axis='x',rotation=35)
    for i in range(6):
        for j in range(6):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>18 else 'black')
    fig.savefig(report/'evaluation.png',dpi=180);plt.close(fig)
    np.savez_compressed(ROOT/'tmp/material_feature_cache.npz',features=x,labels=y)
    print(json.dumps(metrics,indent=2));return metrics


class MaterialModel:
    def __init__(self):
        folder=ROOT/'models/materials';self.meta=json.loads((folder/'metadata.json').read_text());p=folder/'model.npz'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=self.meta['model_sha256']:raise ValueError('Material checkpoint checksum mismatch')
        with np.load(p,allow_pickle=False) as data:
            self.mean=data['mean'];self.scale=data['scale'];self.coef=data['coef'];self.intercept=data['intercept'];self.classes=data['classes']
        self.embedder=Embedder()
    def predict(self,image):
        started=time.perf_counter();warnings=image_gate(image);x=image_features([image],self.embedder)[0];z=((x-self.mean)/self.scale)@self.coef.T+self.intercept;z-=z.max();prob=np.exp(z);prob/=prob.sum();order=np.argsort(prob)[::-1]
        if prob[order[0]]<.7 or prob[order[0]]-prob[order[1]]<.2:warnings.append('Small class margin: review the material label.')
        return dict(predicted_material=LABELS[self.classes[order[0]]],class_scores={LABELS[c]:float(p) for c,p in zip(self.classes,prob)},
                    maximum_softmax_score=float(prob.max()),review_recommended=bool(warnings),warnings=warnings,
                    quality_grade=None,latency_ms=round((time.perf_counter()-started)*1000,2),
                    note='Material-label prediction, not fibre grade, chemical composition proof or calibrated confidence.')
