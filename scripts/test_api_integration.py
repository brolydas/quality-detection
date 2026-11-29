"""Real-model API smoke tests: jute geometry, Hessian identification and properties."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from fiber_quality.api import app
from fiber_quality.model import ROOT


def main():
    c=TestClient(app);result={}
    r=c.post('/api/analyze-sample/jute_sem');assert r.status_code==200,r.text;v=r.json()
    assert v['commercial_grade'] is None and v['physical_calibration_available'];assert v['geometry_target']=='convex_bundle_envelope';assert v['border_censored'];result['jute_geometry']={k:v[k] for k in ['median_apparent_width_um','projected_span_um','commercial_grade','border_censored']}
    r=c.post('/api/analyze-sample/material_hessian?task=material');assert r.status_code==200,r.text;v=r.json();assert v['predicted_material']=='Hessian';assert v['quality_grade'] is None;result['hessian']={k:v[k] for k in ['predicted_material','maximum_softmax_score','quality_grade']}
    r=c.post('/api/analyze-sample/longitudinal_0');assert r.status_code==200;assert not r.json()['physical_calibration_available'];result['unscaled_fibre_pixels_only']=True
    values=dict(root_content_percent=10,defect_percent=1.5,bundle_strength_g_per_tex=19,fineness_tex=3.2);r=c.post('/api/jute-properties',json=values);assert r.status_code==200;assert r.json()['commercial_grade'] is None;result['jute_properties']=r.json()
    r=c.post('/api/jute-properties',json=values|{'fineness_tex':-1});assert r.status_code==422
    r=c.post('/api/analyze',files={'file':('bad.png',b'invalid','image/png')});assert r.status_code==400
    assert c.get('/api/sample/nonexistent_file').status_code==404;assert c.get('/').status_code==200
    (ROOT/'reports/api_integration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
