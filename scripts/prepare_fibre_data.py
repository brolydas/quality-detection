"""Prepare actual microscopy, jute reference images and natural-material data."""
from pathlib import Path
import csv,hashlib,json,re,sys
from io import BytesIO
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from fiber_quality.model import ROOT


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def prepare():
    import pyarrow.parquet as pq
    sources=json.loads((ROOT/'tmp/hf_fabrics_tree.json').read_text());source_by_name={Path(s['path']).name:s for s in sources if s['path'].endswith('.jpg')}
    names=['Abaca','Cotton','Hessian','Linen','Silk','Wool'];rows=[]
    for p in sorted((ROOT/'data/raw').glob('materials_*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                blob=row['image']['bytes'];name=Path(row['image']['path']).name;label=names[int(row['label'])];index=int(re.search(r'_(\d+)\.',name).group(1));source=source_by_name[name]
                original_sha=hashlib.sha256(blob).hexdigest()
                if original_sha!=source['lfs']['oid']:raise ValueError('Converted source bytes differ: '+name)
                out=ROOT/'data/processed/materials'/label/name;out.parent.mkdir(parents=True,exist_ok=True)
                with Image.open(BytesIO(blob)) as im:
                    im=im.convert('RGB');im.thumbnail((1024,1024),Image.Resampling.LANCZOS);im.save(out,quality=94,subsampling=0)
                    # Two-stage reduction matches the released processed dataset exactly.
                    im=Image.open(out).convert('RGB');im.thumbnail((768,768),Image.Resampling.LANCZOS);im.save(out,quality=88,subsampling=2,optimize=True)
                # Contiguous acquisition-index holdout; no claims of independent specimens.
                split='train' if index<90 else 'validation' if index<120 else 'test'
                rows.append(dict(path=out.relative_to(ROOT).as_posix(),material=label,label=int(row['label']),source_index=index,acquisition_block=f'{label}:{index//10}',split=split,
                                 source_sha256=original_sha,sha256=digest(out),source_path=source['path']))
    if len(rows)!=900:raise ValueError(f'Expected 900 material images, got {len(rows)}')
    rows.sort(key=lambda r:(r['material'],r['source_index']));write_csv(ROOT/'data/materials_manifest.csv',rows)
    seen={}
    for row in rows:
        for key in ['source_sha256','sha256']:
            if row[key] in seen and seen[row[key]]!=row['split']:raise ValueError('Duplicate crosses split')
            seen[row[key]]=row['split']
    fibre_rows=[]
    for kind,folder in [('longitudinal','BTMFA'),('cross_section','BTCT')]:
        for p in sorted((ROOT/'data/raw/fibres'/folder).glob('*.tif')):
            identifier=re.sub(r'[^A-Za-z0-9]+','_',p.stem).strip('_');out=ROOT/'data/processed/fibres'/kind/(identifier+'.png');out.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(p) as im:im.convert('RGB').save(out)
            number=re.search(r'BT\s*(\d+)',p.stem);group='BT'+number.group(1) if number else identifier
            fibre_rows.append(dict(path=out.relative_to(ROOT).as_posix(),view=kind,group_id=group,identity_label='blind_bast_fibre_unresolved',source_sha256=digest(p),sha256=digest(out)))
    write_csv(ROOT/'data/fibres_manifest.csv',fibre_rows)
    references=[]
    for name,author,license,url in [
        ('jute_sem.jpg','CSIRO','CC-BY-3.0','https://commons.wikimedia.org/wiki/File:CSIRO_ScienceImage_8271_Jute_fibre.jpg'),
        ('jute_bundle.jpg','Fahad Faisal','CC-BY-SA-3.0','https://commons.wikimedia.org/wiki/File:SilkRoad_BD..Raw_jute_of_Faridpur.JPG')]:
        source=ROOT/'data/raw'/name;out=ROOT/'data/processed/references'/name;out.parent.mkdir(exist_ok=True,parents=True);out.write_bytes(source.read_bytes());references.append(dict(path=out.relative_to(ROOT).as_posix(),author=author,license=license,source=url,sha256=digest(out),purpose='geometry/reference only; no quality labels'))
    (ROOT/'data/reference_images.json').write_text(json.dumps(references,indent=2))
    # White scale bar is 255 px long and visibly labelled 15 um in the source.
    preset=dict(bundle_envelope=True,image='data/processed/references/jute_sem.jpg',roi=[0,0,1200,620],segmentation='bright',microns_per_pixel=15/255,
                scale_bar_bbox=[412,639,255,15],scale_bar_label_um=15,scale_source='CSIRO original image; rectangular bar component, verified visually',
                note='Only visible bundle geometry, with image-edge censoring; not true staple length or tex fineness.')
    (ROOT/'data/jute_sem_preset.json').write_text(json.dumps(preset,indent=2))
    print(json.dumps(dict(material_images=len(rows),fibre_images=len(fibre_rows),references=len(references)),indent=2))

if __name__=='__main__':prepare()
