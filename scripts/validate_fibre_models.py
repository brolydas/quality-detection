"""Check published data identities and evaluate both fitted models without fitting."""
import csv,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,r2_score
from fiber_quality.model import ROOT
from fiber_quality.materials import MaterialModel,image_features
from fiber_quality.jute_properties import JutePropertyModel,FEATURES,TARGETS


def main():
    result={}
    for name in ['materials','fibres']:
        with (ROOT/'data'/f'{name}_manifest.csv').open() as f:rows=list(csv.DictReader(f))
        for r in rows:
            if hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Image checksum mismatch: '+r['path'])
        result[name+'_images_verified']=len(rows)
    model=MaterialModel();manifest=ROOT/'data/materials_manifest.csv'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==model.meta['manifest_sha256']
    with manifest.open() as f:rows=[r for r in csv.DictReader(f) if r['split']=='test']
    y=[];pred=[]
    for start in range(0,len(rows),6):
        batch=rows[start:start+6];images=[Image.open(ROOT/r['path']).convert('RGB') for r in batch];x=image_features(images,model.embedder);scores=((x-model.mean)/model.scale)@model.coef.T+model.intercept
        y.extend(int(r['label']) for r in batch);pred.extend(model.classes[scores.argmax(axis=1)].tolist())
    result['material_accuracy']=accuracy_score(y,pred);result['material_macro_f1']=f1_score(y,pred,average='macro')
    original=json.loads((ROOT/'reports/materials/metrics.json').read_text());assert abs(result['material_accuracy']-original['accuracy'])<1e-10;assert abs(result['material_macro_f1']-original['macro_f1'])<1e-10
    model=JutePropertyModel();p=ROOT/'data/jute_properties.csv';assert hashlib.sha256(p.read_bytes()).hexdigest()==model.meta['data_sha256']
    with p.open() as f:rows=[r for r in csv.DictReader(f) if r['split']=='test']
    measured=np.array([[float(r[k]) for k in TARGETS] for r in rows]);predicted=np.array([[model.predict(r)['predictions'][k] for k in TARGETS] for r in rows]);original=json.loads((ROOT/'reports/jute_properties/metrics.json').read_text())
    for i,k in enumerate(TARGETS):
        result[k+'_r2']=r2_score(measured[:,i],predicted[:,i]);assert abs(result[k+'_r2']-original['test_results'][k]['r2'])<1e-10
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
