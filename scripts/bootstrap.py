"""Install model backbone cache and unpack the bundled derived dataset."""
from pathlib import Path
import hashlib
import json
import sys
import tarfile
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fiber_quality.data import ROOT, safe_extract

TARGET=ROOT/'models/backbone/resnet18-f37072fd.pth'

def main():
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    if (ROOT/'models/encoder.ts').exists():
        metadata=json.loads((ROOT/'models/encoder.json').read_text())
        if hashlib.sha256((ROOT/'models/encoder.ts').read_bytes()).hexdigest()!=metadata['sha256']:
            raise ValueError('Encoder checksum failed')
        print('Bundled encoder verified; no backbone download needed.')
    elif not TARGET.exists():
        temp=TARGET.with_suffix('.part')
        print('Downloading public torchvision ResNet18 ImageNet weights (44.7 MB).')
        urllib.request.urlretrieve('https://download.pytorch.org/models/resnet18-f37072fd.pth',temp)
        if not hashlib.sha256(temp.read_bytes()).hexdigest().startswith('f37072fd'):
            temp.unlink();raise ValueError('Backbone checksum failed')
        temp.replace(TARGET)
    elif not hashlib.sha256(TARGET.read_bytes()).hexdigest().startswith('f37072fd'):
        raise ValueError('Existing backbone checksum failed')
    pack_manifest=ROOT/'data/packs.json'
    if pack_manifest.exists():
        for pack in json.loads(pack_manifest.read_text())['files']:
            archive=ROOT/pack['path']
            if hashlib.sha256(archive.read_bytes()).hexdigest()!=pack['sha256']:
                raise ValueError('Dataset shard checksum failed: '+pack['path'])
            safe_extract(archive,ROOT/'data')
        print('Bundled research dataset unpacked.')
    print('Ready. Run python -m fiber_quality.cli serve')

if __name__=='__main__':main()
