"""Command line interface. Run `python -m fiber_quality.cli --help`."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageOps


def main():
    parser=argparse.ArgumentParser(description='Fiber Quality Lab: trained proxy demonstration; banana grading unvalidated')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('download');p.add_argument('--category',choices=['wood','carpet'],required=True)
    p=sub.add_parser('prepare');p.add_argument('--category',choices=['wood','carpet'],required=True)
    p=sub.add_parser('train');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--memory-size',type=int,default=4096)
    p=sub.add_parser('evaluate');p.add_argument('--manifest',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('predict');p.add_argument('--image',required=True);p.add_argument('--model',required=True);p.add_argument('--material',required=True);p.add_argument('--exploratory',action='store_true');p.add_argument('--output',default='outputs/prediction')
    p=sub.add_parser('import-custom');p.add_argument('--csv',required=True);p.add_argument('--domain',default='banana');p.add_argument('--output',default='data/banana_manifest.csv')
    p=sub.add_parser('serve');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000)
    a=parser.parse_args()
    if a.command=='download':
        from .data import download
        print(download(a.category))
    elif a.command=='prepare':
        from .data import prepare
        prepare(a.category)
    elif a.command=='train':
        from .pipeline import train
        train(a.manifest,a.output,memory_size=a.memory_size)
    elif a.command=='evaluate':
        from .pipeline import evaluate
        evaluate(a.manifest,a.model,a.output)
    elif a.command=='predict':
        from .model import AnomalyModel
        from .pipeline import overlay
        model=AnomalyModel.load(a.model)
        with Image.open(a.image) as im:image=ImageOps.exif_transpose(im).convert('RGB')
        result,heatmap=model.predict(image,a.material,a.exploratory)
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
        (out/'prediction.json').write_text(json.dumps(result,indent=2));overlay(image,heatmap,model.meta['pixel_threshold']).save(out/'overlay.png')
        print(json.dumps(result,indent=2))
    elif a.command=='import-custom':
        from .data import import_custom
        print(f"Imported {len(import_custom(a.csv,a.domain,a.output))} images")
    elif a.command=='serve':
        import uvicorn
        uvicorn.run('fiber_quality.api:app',host=a.host,port=a.port)

if __name__=='__main__':main()
