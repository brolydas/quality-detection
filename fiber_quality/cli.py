"""Jute/fibre monitoring, material recognition and measured-property modeling."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageOps


def main():
    parser=argparse.ArgumentParser(description='Jute & Fibre Analysis Lab');sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('fibres');p.add_argument('--image',required=True);p.add_argument('--mode',choices=['auto','bright','dark'],default='auto');p.add_argument('--microns-per-pixel',type=float);p.add_argument('--roi',help='x,y,width,height in original pixels');p.add_argument('--bundle-envelope',action='store_true');p.add_argument('--output',default='outputs/fibre-analysis')
    p=sub.add_parser('material');p.add_argument('--image',required=True);p.add_argument('--output',default='outputs/material.json')
    p=sub.add_parser('jute');p.add_argument('--root',type=float,required=True);p.add_argument('--defect',type=float,required=True);p.add_argument('--strength',type=float,required=True);p.add_argument('--fineness',type=float,required=True)
    sub.add_parser('train-materials');sub.add_parser('train-jute')
    p=sub.add_parser('serve');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000)
    p=sub.add_parser('import-custom');p.add_argument('--csv',required=True);p.add_argument('--domain',default='jute');p.add_argument('--output',default='data/jute_manifest.csv')
    p=sub.add_parser('train-anomaly');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('evaluate-anomaly');p.add_argument('--manifest',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    a=parser.parse_args()
    if a.command=='fibres':
        from .fibres import analyze_fibres
        with Image.open(a.image) as im:image=ImageOps.exif_transpose(im).convert('RGB')
        roi=[int(x) for x in a.roi.split(',')] if a.roi else None
        result,overlay,mask=analyze_fibres(image,mode=a.mode,microns_per_pixel=a.microns_per_pixel,roi=roi,bundle_envelope=a.bundle_envelope)
        out=Path(a.output);out.mkdir(exist_ok=True,parents=True);(out/'measurements.json').write_text(json.dumps(result,indent=2));overlay.save(out/'overlay.png');mask.save(out/'mask.png');print(json.dumps(result,indent=2))
    elif a.command=='material':
        from .materials import MaterialModel
        with Image.open(a.image) as im:r=MaterialModel().predict(im.convert('RGB'))
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
    elif a.command=='jute':
        from .jute_properties import JutePropertyModel
        print(json.dumps(JutePropertyModel().predict(dict(root_content_percent=a.root,defect_percent=a.defect,bundle_strength_g_per_tex=a.strength,fineness_tex=a.fineness)),indent=2))
    elif a.command=='train-materials':
        from .materials import train_materials
        train_materials()
    elif a.command=='train-jute':
        from .jute_properties import train_properties
        train_properties()
    elif a.command=='serve':
        import uvicorn
        uvicorn.run('fiber_quality.api:app',host=a.host,port=a.port)
    elif a.command=='import-custom':
        from .data import import_custom
        print(len(import_custom(a.csv,a.domain,a.output)))
    elif a.command=='train-anomaly':
        from .pipeline import train
        train(a.manifest,a.output)
    elif a.command=='evaluate-anomaly':
        from .pipeline import evaluate
        evaluate(a.manifest,a.model,a.output)

if __name__=='__main__':main()
