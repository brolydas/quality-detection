"""Local demo API: no uploads are retained, no actuator commands are produced."""
from __future__ import annotations
import base64
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .data import ROOT, read_manifest
from .model import AnomalyModel, Embedder
from .pipeline import overlay

app=FastAPI(title='Fiber Quality Lab',version='1.0.0',description='Plant/textile proxy demo; no validated banana grading')
app.mount('/static',StaticFiles(directory=Path(__file__).parent/'static'),name='static')
lock=threading.Lock()
ALLOWED={'wood','carpet'}
MAX_UPLOAD=12*1024*1024
Image.MAX_IMAGE_PIXELS=24_000_000

@lru_cache(maxsize=1)
def shared_embedder():return Embedder()

@lru_cache(maxsize=2)
def get_model(category):
    if category not in ALLOWED:raise ValueError('Unsupported model')
    return AnomalyModel.load(ROOT/'models'/category,shared_embedder())

@app.get('/')
def index():return FileResponse(Path(__file__).parent/'static/index.html')

@app.get('/health')
def health():
    return {'status':'ok','models':{c:(ROOT/'models'/c/'model.npz').exists() for c in sorted(ALLOWED)},'banana_validated':False}

@app.get('/api/models')
def model_cards():
    result=[]
    for c in sorted(ALLOWED):
        p=ROOT/'models'/c/'metadata.json';m=ROOT/'reports'/c/'metrics.json'
        if p.exists():
            metadata=json.loads(p.read_text())
            result.append({'domain':c,'training_images':metadata['training_images'],'calibration_images':metadata['calibration_images'],
                           'image_threshold':metadata['image_threshold'],'metrics':json.loads(m.read_text()) if m.exists() else {},'banana_validated':False})
    return result

@app.get('/api/samples')
def samples(category:str='wood'):
    if category not in ALLOWED:raise HTTPException(400,'Unsupported category')
    p=ROOT/'data'/f'{category}_manifest.csv'
    if not p.exists():return []
    result=[];seen=set()
    for r in read_manifest(p):
        if r['split']=='test' and r['defect'] not in seen:
            result.append({'id':len(result),'name':r['defect'],'path':r['path']});seen.add(r['defect'])
    return result


def sample_path(category,index):
    items=samples(category)
    if not 0<=index<len(items):raise HTTPException(404,'Sample not found. Run scripts/bootstrap.py to unpack dataset.')
    return ROOT/items[index]['path']

@app.get('/api/sample/{category}/{index}')
def sample_image(category:str,index:int):return FileResponse(sample_path(category,index))


def encode(image):
    out=BytesIO();image.save(out,format='PNG');return base64.b64encode(out.getvalue()).decode()


def run_prediction(image,category,material,exploratory):
    if category not in ALLOWED:raise HTTPException(400,'Unsupported model')
    if material not in {'wood','carpet','banana','other'}:raise HTTPException(400,'Unsupported material declaration')
    try:
        with lock:
            model=get_model(category);result,heatmap=model.predict(image,material,exploratory)
            result['overlay_png']=encode(overlay(image,heatmap,model.meta['pixel_threshold']))
            result['input_png']=encode(image.resize((224,224)))
        return result
    except ValueError as e:raise HTTPException(422,str(e)) from e
    except FileNotFoundError as e:raise HTTPException(503,'Model data missing; run bootstrap first.') from e

@app.post('/api/predict')
async def predict(file:UploadFile=File(...),category:str=Form('wood'),material:str=Form('wood'),exploratory:bool=Form(False)):
    data=await file.read(MAX_UPLOAD+1)
    if len(data)>MAX_UPLOAD:raise HTTPException(413,'Upload must be at most 12 MB')
    try:
        with Image.open(BytesIO(data)) as raw:
            raw.load();image=ImageOps.exif_transpose(raw).convert('RGB')
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError,ValueError) as e:
        raise HTTPException(400,'Upload a valid JPG, PNG, or WebP image under 24 megapixels') from e
    return run_prediction(image,category,material,exploratory)

@app.post('/api/predict-sample/{category}/{index}')
def predict_sample(category:str,index:int):
    with Image.open(sample_path(category,index)) as image:
        return run_prediction(image.convert('RGB'),category,category,False)
