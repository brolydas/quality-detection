"""Failure-mode checks: leakage, artifact integrity, calibration, API boundaries."""
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from fiber_quality import data
from fiber_quality.model import AnomalyModel, conformal_threshold, image_gate
from fiber_quality.signals import HybridMADEMA, visible_geometry


class FakeEmbedder:
    def images(self, images):
        return np.ones((len(images),3,3,8),dtype=np.float32)


@pytest.fixture
def fitted():
    rng=np.random.default_rng(17)
    return AnomalyModel(FakeEmbedder()).fit_embeddings(rng.normal(size=(12,3,3,8)).astype(np.float32),
        rng.normal(size=(25,3,3,8)).astype(np.float32),domain='wood',memory_size=40,projection_dim=4)


def test_conformal_order_statistic():
    assert conformal_threshold(np.arange(19),.05)==18
    with pytest.raises(ValueError):conformal_threshold(np.arange(18),.05)
    with pytest.raises(ValueError):conformal_threshold([1,np.nan],.5)


def test_domain_mismatch_cannot_receive_grade(fitted):
    image=Image.fromarray(np.random.default_rng(1).integers(10,245,(224,224,3),dtype=np.uint8))
    with pytest.raises(ValueError,match='exploratory'):fitted.predict(image,'banana')
    result,_=fitted.predict(image,'banana',exploratory=True)
    assert result['decision']=='unvalidated' and result['grade'] is None and not result['banana_validated']


def test_blank_image_is_unvalidated(fitted):
    result,_=fitted.predict(Image.new('RGB',(224,224),'white'),'wood')
    assert result['decision']=='unvalidated' and result['warnings']


def test_saved_model_preserves_predictions_and_rejects_corruption(fitted,tmp_path):
    fitted.save(tmp_path)
    loaded=AnomalyModel.load(tmp_path,FakeEmbedder())
    features=FakeEmbedder().images([Image.new('RGB',(224,224))])
    np.testing.assert_allclose(fitted.maps_from_embeddings(features),loaded.maps_from_embeddings(features))
    with (tmp_path/'model.npz').open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):AnomalyModel.load(tmp_path,FakeEmbedder())


def test_physical_specimen_leakage_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(data,'ROOT',tmp_path)
    rows=[]
    for i,split in enumerate(['train','calibration']):
        p=tmp_path/f'{i}.png';Image.new('RGB',(224,224),(i*50,10,20)).save(p)
        rows.append(dict(path=p.name,domain='banana',split=split,label=0,defect='good',group_id='same_specimen',sha256=data.sha256(p),source_sha256=data.sha256(p),mask_path=''))
    path=tmp_path/'manifest.csv';data.write_manifest(path,rows)
    with pytest.raises(ValueError,match='leaked'):data.validate_manifest(path)


def test_exact_duplicate_leakage_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(data,'ROOT',tmp_path);p=tmp_path/'x.png';Image.new('RGB',(224,224)).save(p)
    rows=[dict(path='x.png',domain='wood',split='train',label=0,group_id='a',sha256=data.sha256(p)),
          dict(path='y.png',domain='wood',split='calibration',label=0,group_id='b',sha256=data.sha256(p))]
    (tmp_path/'y.png').write_bytes(p.read_bytes());manifest=tmp_path/'m.csv';data.write_manifest(manifest,rows)
    with pytest.raises(ValueError,match='leaked'):data.validate_manifest(manifest)


def test_unsafe_archive_rejected(tmp_path):
    archive=tmp_path/'bad.tar'
    with tarfile.open(archive,'w') as t:
        entry=tarfile.TarInfo('../outside.txt');entry.size=3;t.addfile(entry,io.BytesIO(b'bad'))
    with pytest.raises(ValueError,match='Unsafe'):data.safe_extract(archive,tmp_path/'out')


def test_smoothing_constant_signal_and_bad_parameters():
    smoother=HybridMADEMA(window=3,alpha=.2)
    np.testing.assert_allclose([smoother.update(5) for _ in range(20)],5)
    with pytest.raises(ValueError):HybridMADEMA(alpha=0)


def test_geometry_uses_spatial_calibration():
    a=np.zeros((100,100),dtype=np.uint8);a[20:80,45:55]=255
    result,_=visible_geometry(Image.fromarray(a),pixels_per_mm=10)
    assert result['calibrated'] and 5<result['projected_length_mm']<7


def test_api_rejects_invalid_file_and_category_without_inference():
    from fiber_quality.api import app
    client=TestClient(app)
    assert client.get('/health').status_code==200
    assert client.get('/api/samples?category=../../').status_code==400
    response=client.post('/api/predict',files={'file':('bad.png',b'invalid','image/png')})
    assert response.status_code==400
