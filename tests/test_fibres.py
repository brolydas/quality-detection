"""Known geometry, calibration, invalid inputs and real artifact consistency."""
import csv,json
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
import pytest
from fiber_quality.fibres import analyze_fibres
from fiber_quality.model import ROOT
from fiber_quality.jute_properties import JutePropertyModel


def rectangle():
    image=np.zeros((100,400),dtype=np.uint8);image[40:60,20:380]=255
    return Image.fromarray(image)


def test_known_width_and_scale():
    r,_,_=analyze_fibres(rectangle(),mode='bright',microns_per_pixel=2)
    assert abs(r['median_apparent_width_px']-20)<2
    assert abs(r['projected_span_px']-359)<2
    assert abs(r['median_apparent_width_um']-40)<4
    assert r['commercial_grade'] is None


def test_scale_is_not_assumed():
    r,_,_=analyze_fibres(rectangle(),mode='bright')
    assert not r['physical_calibration_available'] and 'median_apparent_width_um' not in r


def test_partial_fibre_reports_censoring():
    im=Image.new('L',(200,100));a=np.asarray(im).copy();a[40:60,:]=255
    r,_,_=analyze_fibres(Image.fromarray(a),mode='bright')
    assert r['border_censored'] and any('cropped' in w for w in r['warnings'])


def test_empty_frame_has_no_invented_width():
    r,_,_=analyze_fibres(Image.new('RGB',(200,100)),mode='auto')
    assert r['median_apparent_width_px'] is None and r['foreground_area_px2']==0


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf')])
def test_invalid_calibration_rejected(value):
    with pytest.raises(ValueError):analyze_fibres(rectangle(),microns_per_pixel=value)


def test_roi_outside_image_rejected():
    with pytest.raises(ValueError):analyze_fibres(rectangle(),roi=[390,0,100,100])


def test_bundled_manifests_match_fitted_models():
    for folder,path,key in [('materials','data/materials_manifest.csv','manifest_sha256'),('jute_properties','data/jute_properties.csv','data_sha256')]:
        meta=json.loads((ROOT/'models'/folder/'metadata.json').read_text())
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==meta[key]


def test_material_acquisition_blocks_do_not_cross_splits():
    rows=list(csv.DictReader((ROOT/'data/materials_manifest.csv').open()));seen={}
    for row in rows:
        group=row['acquisition_block'];assert group not in seen or seen[group]==row['split'];seen[group]=row['split']


def test_property_model_rejects_invalid_units_and_flags_extrapolation():
    model=JutePropertyModel();values=dict(root_content_percent=10,defect_percent=1.5,bundle_strength_g_per_tex=19,fineness_tex=3.2)
    with pytest.raises(ValueError):model.predict(values|{'bundle_strength_g_per_tex':0})
    r=model.predict(values|{'bundle_strength_g_per_tex':100});assert r['warnings'] and r['commercial_grade'] is None
