"""Create a clearly labelled measurement replay from the real CSIRO jute image.

This is a software replay with injected lighting/position perturbations. It is
not recorded extraction footage, and it does not validate industrial dynamics.
"""
from pathlib import Path
import csv,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from PIL import Image
from fiber_quality.fibres import analyze_fibres
from fiber_quality.signals import HybridMADEMA
from fiber_quality.model import ROOT


def main():
    source=np.asarray(Image.open(ROOT/'data/processed/references/jute_sem.jpg').convert('RGB'))[:620]
    source=cv2.resize(source,(600,310));rng=np.random.default_rng(42);out=ROOT/'reports/fibres';out.mkdir(exist_ok=True,parents=True)
    # Every video frame is an actual source image transformation, labelled as replay.
    writer=cv2.VideoWriter(str(out/'jute_monitor_replay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(1200,400))
    if not writer.isOpened():raise RuntimeError('MP4 encoder unavailable')
    smoother=HybridMADEMA(window=7,alpha=.25);rows=[]
    try:
        for frame in range(60):
            shift=int(rng.integers(-2,3));brightness=1+rng.normal(0,.045);image=np.clip(source.astype(float)*brightness+rng.normal(0,1.5,source.shape),0,255).astype(np.uint8)
            image=cv2.warpAffine(image,np.float32([[1,0,0],[0,1,shift]]),(600,310),borderMode=cv2.BORDER_CONSTANT)
            r,overlay,_=analyze_fibres(Image.fromarray(image),mode='bright',bundle_envelope=True,max_side=600)
            raw=r['foreground_area_px2'];filtered=smoother.update(raw);rows.append(dict(frame=frame,raw_area_px2=raw,smoothed_area_px2=filtered,width_px=r['median_apparent_width_px'],analysis_ms=r['latency_ms']))
            panel=np.full((400,1200,3),245,dtype=np.uint8);panel[:310,:600]=image;panel[:310,600:]=np.asarray(overlay)
            cv2.putText(panel,'SOFTWARE REPLAY - CSIRO jute image; not extraction footage',(15,338),cv2.FONT_HERSHEY_SIMPLEX,.65,(35,55,40),2)
            cv2.putText(panel,f"Frame {frame+1}/60  |  Area {raw:.0f} px2  |  MA-DEMA {filtered:.0f} px2  |  Width {r['median_apparent_width_px']:.1f} px",(15,370),cv2.FONT_HERSHEY_SIMPLEX,.62,(35,55,40),1)
            writer.write(cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
    finally:writer.release()
    with (out/'replay_measurements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    raw=np.array([r['raw_area_px2'] for r in rows]);smoothed=np.array([r['smoothed_area_px2'] for r in rows]);metrics=dict(frames=60,display_fps=10,scope='Transformed-image software replay, not recorded extraction video or an accuracy test',
        median_analysis_ms=float(np.median([r['analysis_ms'] for r in rows])),raw_area_std_px2=float(raw[10:].std()),smoothed_area_std_px2=float(smoothed[10:].std()),
        area_std_reduction_percent=float(100*(1-smoothed[10:].std()/raw[10:].std())),window=7,alpha=.25,source_author='CSIRO',source_license='CC-BY-3.0',
        note='Display playback rate is not measured capture throughput. Smoothing trades responsiveness for lower variation.')
    (out/'replay_metrics.json').write_text(json.dumps(metrics,indent=2))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,3.6),layout='constrained');ax.plot(raw,label='Raw segmented area',color='#a69c87',alpha=.8);ax.plot(smoothed,label='MA-DEMA',color='#315c45',linewidth=2);ax.set(xlabel='Replay frame',ylabel='Foreground envelope area (px²)',title='Jute image replay: causal geometry signal smoothing');ax.legend();fig.savefig(out/'monitoring.png',dpi=170);plt.close(fig);print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
