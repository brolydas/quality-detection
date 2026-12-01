"""Local jute/fibre measurement and natural-material identification application."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import base64,csv,json,threading
from fastapi import FastAPI,File,Form,HTTPException,UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image,ImageOps,UnidentifiedImageError
from .model import ROOT
from .fibres import analyze_fibres

app=FastAPI(title='Jute & Fibre Analysis Lab',version='2.0.0')
app.mount('/static',StaticFiles(directory=Path(__file__).parent/'static'),name='static');lock=threading.Lock()
Image.MAX_IMAGE_PIXELS=24_000_000

@app.get('/')
def home():return FileResponse(Path(__file__).parent/'static/index.html')

@app.get('/abaca')
def abaca_home():return FileResponse(Path(__file__).parent/'static/abaca.html')

@lru_cache(maxsize=1)
def abaca_model():
    from .abaca import AbacaDetector
    return AbacaDetector()

@lru_cache(maxsize=1)
def abaca_baseline_model():
    from .abaca_baseline import Baseline
    return Baseline(ROOT/'models/abaca_baseline/model.npz')

@app.get('/health')
def health():return {'status':'ok','focus':['jute_fibres','bast_fibres','natural_materials'],'commercial_grade_validated':False}


def encode(image):
    out=BytesIO();image.save(out,format='PNG');return base64.b64encode(out.getvalue()).decode()


def catalog():
    result=[]
    for code,name,path in [('jute_sem','Jute fibre · CSIRO SEM','data/processed/references/jute_sem.jpg'),('jute_bundle','Raw jute bundles · field reference','data/processed/references/jute_bundle.jpg')]:
        if (ROOT/path).exists():result.append(dict(id=code,name=name,path=path,kind='reference'))
    p=ROOT/'data/fibres_manifest.csv'
    if p.exists():
        with p.open() as f:rows=list(csv.DictReader(f))
        for view in ['longitudinal','cross_section']:
            for i,r in enumerate([r for r in rows if r['view']==view][:3]):result.append(dict(id=view+'_'+str(i),name='Bast fibre · '+view.replace('_',' ')+' '+str(i+1),path=r['path'],kind=view))
    p=ROOT/'data/materials_manifest.csv'
    if p.exists():
        with p.open() as f:rows=list(csv.DictReader(f))
        for label in ['Hessian','Abaca','Cotton','Linen','Silk','Wool']:
            r=next((r for r in rows if r['material']==label and r['split']=='test'),None)
            if r:result.append(dict(id='material_'+label.lower(),name=label+' · held-out material',path=r['path'],kind='material'))
    return result

@app.get('/api/catalog')
def get_catalog():return [{k:v for k,v in r.items() if k!='path'} for r in catalog()]


def lookup(identifier):
    sample=next((r for r in catalog() if r['id']==identifier),None)
    if not sample:raise HTTPException(404,'Sample absent; run bootstrap first.')
    return sample

@app.get('/api/sample/{identifier}')
def sample(identifier:str):return FileResponse(ROOT/lookup(identifier)['path'])

@lru_cache(maxsize=1)
def material_model():
    from .materials import MaterialModel
    return MaterialModel()

@lru_cache(maxsize=1)
def jute_model():
    from .jute_properties import JutePropertyModel
    return JutePropertyModel()

@app.get('/api/results')
def evidence():
    result={}
    for name in ['materials','jute_properties']:
        p=ROOT/'reports'/name/'metrics.json';result[name]=json.loads(p.read_text()) if p.exists() else None
    return result


def inspect(image,task,mode,calibration,roi,envelope,max_side=1600):
    try:
        if not 128<=max_side<=1600:raise ValueError('Analysis size must be between 128 and 1600 pixels')
        if task=='fibres':
            result,overlay,mask=analyze_fibres(image,mode=mode,microns_per_pixel=calibration,roi=roi,bundle_envelope=envelope,max_side=max_side)
            result['overlay_png']=encode(overlay);result['mask_png']=encode(mask)
        elif task=='material':
            with lock:result=material_model().predict(image)
        elif task=='abaca':
            with lock:result,overlay=abaca_model().predict(image)
            result['overlay_png']=encode(overlay)
        elif task=='abaca-baseline':
            with lock:result=abaca_baseline_model().predict(image)
            result['overlay_png']=encode(image)
        else:raise ValueError('Task must be fibres, material, abaca or abaca-baseline')
        preview=ImageOps.exif_transpose(image).convert('RGB');preview.thumbnail((1000,1000));result['input_png']=encode(preview)
        return result
    except (ValueError,KeyError) as e:raise HTTPException(422,str(e)) from e
    except FileNotFoundError as e:
        message='Abaca weights missing; train the abaca model and set ABACA_WEIGHTS.' if task=='abaca' else 'Baseline checkpoint missing; see docs/ABACA_BASELINE.md.' if task=='abaca-baseline' else 'Data/model missing; run bootstrap first.'
        raise HTTPException(503,message) from e
    except ImportError as e:raise HTTPException(503,'Install the optional abaca dependencies first.') from e

@app.post('/api/analyze')
async def analyze(file:UploadFile=File(...),task:str=Form('fibres'),mode:str=Form('auto'),microns_per_pixel:str=Form(''),roi:str=Form(''),bundle_envelope:bool=Form(False),max_side:int=Form(1600)):
    data=await file.read(12*1024*1024+1)
    if len(data)>12*1024*1024:raise HTTPException(413,'Maximum image size is 12 MB')
    try:
        with Image.open(BytesIO(data)) as raw:raw.load();image=ImageOps.exif_transpose(raw).convert('RGB')
        calibration=float(microns_per_pixel) if microns_per_pixel else None;region=json.loads(roi) if roi else None
    except (OSError,UnidentifiedImageError,ValueError,Image.DecompressionBombError) as e:raise HTTPException(400,'Invalid image, calibration or ROI') from e
    return inspect(image,task,mode,calibration,region,bundle_envelope,max_side)

@app.post('/api/analyze-sample/{identifier}')
def analyze_sample(identifier:str,task:str='fibres'):
    s=lookup(identifier)
    with Image.open(ROOT/s['path']) as im:image=im.convert('RGB')
    if identifier=='jute_sem' and task=='fibres':return inspect(image,task,'bright',15/255,[0,0,1200,620],True)
    return inspect(image,task,'auto',None,None,False)

class JuteInputs(BaseModel):
    root_content_percent:float
    defect_percent:float
    bundle_strength_g_per_tex:float
    fineness_tex:float

@app.post('/api/jute-properties')
def jute_properties(values:JuteInputs):
    try:return jute_model().predict(values.model_dump())
    except ValueError as e:raise HTTPException(422,str(e)) from e

@app.get('/api/jute-examples')
def jute_examples():
    p=ROOT/'data/jute_properties.csv'
    if not p.exists():return []
    with p.open() as f:return [r for r in csv.DictReader(f) if r['split']=='test'][:3]

