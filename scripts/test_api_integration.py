"""Integration smoke test against bundled fitted artifacts and real test images."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from fiber_quality.api import app
from fiber_quality.data import ROOT


def main():
    client=TestClient(app);evidence={}
    for category in ['wood','carpet']:
        samples=client.get('/api/samples',params={'category':category}).json()
        assert len(samples)>0
        chosen=next(s for s in samples if s['name']=='hole')
        response=client.post(f"/api/predict-sample/{category}/{chosen['id']}")
        assert response.status_code==200,response.text
        r=response.json();assert r['domain_match'] and r['grade'] is None
        assert r['overlay_png'] and r['input_png']
        evidence[category]={k:r[k] for k in ['decision','anomaly_score','latency_ms','grade','domain_match']}
    image=(ROOT/'data/processed/wood/test/hole/000.png').read_bytes()
    for exploratory,expected in [('false',422),('true',200)]:
        response=client.post('/api/predict',data={'category':'wood','material':'banana','exploratory':exploratory},files={'file':('test.png',image,'image/png')})
        assert response.status_code==expected
        if expected==200:
            r=response.json();assert r['decision']=='unvalidated' and r['grade'] is None and not r['banana_validated']
            evidence['banana_scope_guard']={k:r[k] for k in ['decision','grade','banana_validated','domain_match']}
    assert client.get('/').status_code==200
    (ROOT/'reports/api_integration.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
