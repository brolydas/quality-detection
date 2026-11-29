"""Export only the frozen feature layers and verify TorchScript parity."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from fiber_quality.model import Embedder, ROOT


def main():
    embedder=Embedder();x=torch.randn(2,3,224,224)
    with torch.inference_mode():
        expected=embedder(x)
        traced=torch.jit.trace(embedder,x)
        actual=traced(x)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    target=ROOT/'models/encoder.ts'
    torch.jit.save(traced,target)
    reloaded=torch.jit.load(str(target),map_location='cpu')
    with torch.inference_mode():torch.testing.assert_close(reloaded(x),expected,rtol=1e-5,atol=1e-5)
    metadata=dict(artifact='models/encoder.ts',sha256=hashlib.sha256(target.read_bytes()).hexdigest(),bytes=target.stat().st_size,
                  torch=torch.__version__,shape='N x 3 x 224 x 224 -> N x 28 x 28 x 384',
                  parity_max_absolute_error=float((actual-expected).abs().max()),weights='torchvision ResNet18_IMAGENET1K_V1 through layer3',
                  preprocessing='Bilinear full-image resize 224; RGB [0,1]; ImageNet mean/std normalization')
    (ROOT/'models/encoder.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))

if __name__=='__main__':main()
