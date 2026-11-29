"""Record frame-level anomaly distances and causal smoothed scores.

Usage: python scripts/monitor_video.py --source clip.mp4 --model models/wood --material wood
Install pip install -e '.[camera]' first. Camera source 0 is supported.
"""
import argparse
import csv
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from PIL import Image
from fiber_quality.model import AnomalyModel
from fiber_quality.signals import HybridMADEMA


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='0');p.add_argument('--model',default='models/wood');p.add_argument('--material',default='wood');p.add_argument('--output',default='outputs/monitor.csv');p.add_argument('--every',type=int,default=5);p.add_argument('--frames',type=int,default=300);p.add_argument('--window',type=int,default=11);p.add_argument('--alpha',type=float,default=.15);a=p.parse_args()
    if a.every<1 or a.frames<1:raise ValueError('every and frames must be positive')
    capture=cv2.VideoCapture(int(a.source) if a.source.isdecimal() else a.source)
    if not capture.isOpened():raise RuntimeError('Cannot open video/camera source')
    model=AnomalyModel.load(a.model);smooth=HybridMADEMA(a.window,a.alpha);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        with out.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['frame','source_time_ms','elapsed_s','raw_score','smoothed_score','raw_decision','material','scope']);writer.writeheader()
            for frame in range(a.frames):
                success,bgr=capture.read()
                if not success:break
                if frame%a.every:continue
                image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                result,_=model.predict(image,a.material,exploratory=a.material!=model.meta['domain'])
                writer.writerow(dict(frame=frame,source_time_ms=capture.get(cv2.CAP_PROP_POS_MSEC),elapsed_s=time.perf_counter()-start,raw_score=result['anomaly_score'],smoothed_score=smooth.update(result['anomaly_score']),raw_decision=result['decision'],material=a.material,scope='monitoring_only_no_actuation'))
    finally:capture.release()
    print(out)

if __name__=='__main__':main()
