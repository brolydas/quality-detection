"""Learn jute yarn tenacity/elongation from four physically measured fibre inputs.

These regressions do not take images. Vision-only appearance metrics must never
be silently substituted for mass-based defects, tex fineness or tested strength.
"""
from pathlib import Path
import csv,hashlib,json,math
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from .model import ROOT

FEATURES=['root_content_percent','defect_percent','bundle_strength_g_per_tex','fineness_tex']
TARGETS=['yarn_tenacity_cN_per_tex','yarn_elongation_percent']


def prepare_workbook(path):
    import openpyxl
    sheet=openpyxl.load_workbook(path,data_only=True).active
    rows=[]
    for number,values in enumerate(sheet.values,1):
        if all(isinstance(v,(int,float)) and np.isfinite(v) for v in values[:6]):
            rows.append(dict(source_row=number,**dict(zip(FEATURES+TARGETS,values[:6]))))
    # Full measured workbook contains 414 complete records; retain source rows.
    if len(rows)<30:raise ValueError('Insufficient numeric property observations')
    keys=[tuple(r[k] for k in FEATURES) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate input combinations require grouped splitting')
    ids=np.arange(len(rows));train,rest=train_test_split(ids,test_size=.4,random_state=42);val,test=train_test_split(rest,test_size=.5,random_state=42)
    mapping={i:'train' for i in train}|{i:'validation' for i in val}|{i:'test' for i in test}
    out=ROOT/'data/jute_properties.csv'
    for i,row in enumerate(rows):row['split']=mapping[i]
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return rows


def _metrics(y,p):
    return {k:dict(mae=float(mean_absolute_error(y[:,i],p[:,i])),rmse=float(np.sqrt(mean_squared_error(y[:,i],p[:,i]))),r2=float(r2_score(y[:,i],p[:,i]))) for i,k in enumerate(TARGETS)}


def train_properties():
    import joblib
    with (ROOT/'data/jute_properties.csv').open() as f:rows=list(csv.DictReader(f))
    x=np.array([[float(r[k]) for k in FEATURES] for r in rows]);y=np.array([[float(r[k]) for k in TARGETS] for r in rows])
    train=np.array([r['split']=='train' for r in rows]);val=np.array([r['split']=='validation' for r in rows]);test=np.array([r['split']=='test' for r in rows])
    candidates={'mean_baseline':DummyRegressor(),'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),
                'random_forest':RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=1.0,random_state=42,n_jobs=2),
                'svr_rbf':make_pipeline(StandardScaler(),MultiOutputRegressor(SVR(C=30,gamma=.2,epsilon=.05)))}
    validation={}
    for name,model in candidates.items():model.fit(x[train],y[train]);validation[name]=_metrics(y[val],model.predict(x[val]))
    # Model choice uses validation only, average normalized MAE of both targets.
    scales=np.maximum(y[train].std(axis=0),1e-12)
    selected=min(candidates,key=lambda n:np.mean([validation[n][k]['mae']/scales[i] for i,k in enumerate(TARGETS)]))
    model=candidates[selected] # Frozen after fit, not refitted on the validation/calibration set.
    val_residual=np.abs(y[val]-model.predict(x[val]));rank=math.ceil((val.sum()+1)*.9)
    # Selection and intervals share validation: interval is heuristic, no conformal coverage claim.
    interval=np.sort(val_residual,axis=0)[min(rank,int(val.sum()))-1]
    prediction=model.predict(x[test]);metrics=dict(dataset_rows=len(rows),split_counts={s:sum(r['split']==s for r in rows) for s in ['train','validation','test']},
        selected_model=selected,features=FEATURES,targets=TARGETS,validation_results=validation,test_results=_metrics(y[test],prediction),
        interval_note='90% validation-residual interval; model selection reused this set, so coverage is exploratory, not guaranteed.',
        test_interval_coverage={k:float(np.mean(np.abs(y[test,i]-prediction[:,i])<=interval[i])) for i,k in enumerate(TARGETS)},
        note='Experimental row holdout; batch/specimen IDs were not supplied. Inputs are measured values, not image-derived substitutes.')
    out=ROOT/'models/jute_properties';out.mkdir(exist_ok=True,parents=True);joblib.dump(model,out/'model.joblib',compress=3)
    meta=dict(selected_model=selected,features=FEATURES,targets=TARGETS,train_min=x[train].min(axis=0).tolist(),train_max=x[train].max(axis=0).tolist(),
              interval_halfwidth=interval.tolist(),artifact_sha256=hashlib.sha256((out/'model.joblib').read_bytes()).hexdigest(),
              data_sha256=hashlib.sha256((ROOT/'data/jute_properties.csv').read_bytes()).hexdigest(),
              source_doi='10.17632/sckhb4fk2s.1',license='CC-BY-4.0',commercial_grade_validated=False)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));report=ROOT/'reports/jute_properties';report.mkdir(exist_ok=True,parents=True)
    (report/'metrics.json').write_text(json.dumps(metrics,indent=2))
    with (report/'predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['source_row',*['actual_'+k for k in TARGETS],*['predicted_'+k for k in TARGETS]])
        for r,true,pred in zip([r for r in rows if r['split']=='test'],y[test],prediction):writer.writerow([r['source_row'],*true,*pred])
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for i,ax in enumerate(axes):
        ax.scatter(y[test,i],prediction[:,i],s=16,alpha=.8,color='#2b7359');low=min(y[test,i].min(),prediction[:,i].min());high=max(y[test,i].max(),prediction[:,i].max());ax.plot([low,high],[low,high],'--',color='gray');ax.set(xlabel='Measured',ylabel='Predicted',title=TARGETS[i].replace('_',' '))
    fig.savefig(report/'evaluation.png',dpi=170);plt.close(fig);print(json.dumps(metrics,indent=2));return metrics


class JutePropertyModel:
    def __init__(self):
        import joblib
        folder=ROOT/'models/jute_properties';self.meta=json.loads((folder/'metadata.json').read_text());p=folder/'model.joblib'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=self.meta['artifact_sha256']:raise ValueError('Property model checksum mismatch')
        self.model=joblib.load(p) # Only bundled trusted artifact; never load an uploaded pickle.
    def predict(self,values):
        x=np.array([float(values[k]) for k in FEATURES]);warnings=[]
        if not np.isfinite(x).all() or (x<0).any() or (x[:2]>100).any() or x[2]<=0 or x[3]<=0:raise ValueError('Physical inputs must be finite with valid units and positive strength/fineness')
        low=np.array(self.meta['train_min']);high=np.array(self.meta['train_max'])
        for k,v,a,b in zip(FEATURES,x,low,high):
            if v<a or v>b:warnings.append(f'{k} is outside the training range [{a:.3g}, {b:.3g}].')
        y=self.model.predict(x[None])[0];delta=np.array(self.meta['interval_halfwidth'])
        return dict(predictions=dict(zip(TARGETS,y.tolist())),exploratory_intervals={k:[float(v-d),float(v+d)] for k,v,d in zip(TARGETS,y,delta)},
                    model=self.meta['selected_model'],warnings=warnings,commercial_grade=None,
                    inputs_source='operator_supplied_measured_fibre_properties',note='Not an image-to-strength model. Residual intervals are exploratory.')
