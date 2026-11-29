"""Verify the bundled encoder and unpack actual fibre/material dataset shards."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fiber_quality.data import safe_extract
from fiber_quality.model import ROOT


def main():
    meta=json.loads((ROOT/'models/encoder.json').read_text());p=ROOT/'models/encoder.ts'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Encoder checksum mismatch')
    for shard in json.loads((ROOT/'data/packs.json').read_text())['files']:
        p=ROOT/shard['path']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=shard['sha256']:raise ValueError('Dataset shard checksum mismatch: '+str(p))
        safe_extract(p,ROOT/'data')
    print('Encoder and actual fibre/material data verified. Run python -m fiber_quality.cli serve')

if __name__=='__main__':main()
