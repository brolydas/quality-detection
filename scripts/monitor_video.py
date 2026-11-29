"""Log raw and smoothed fibre geometry from a camera or video; never actuate machinery."""
import argparse,csv,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from fiber_quality.fibres import analyze_fibres
from fiber_quality.signals import HybridMADEMA


def main():
    import cv2
    p=argparse.ArgumentParser();p.add_argument('--source',default='0');p.add_argument('--output',default='outputs/fibre-monitor.csv');p.add_argument('--mode',choices=['auto','bright','dark'],default='auto');p.add_argument('--microns-per-pixel',type=float);p.add_argument('--roi');p.add_argument('--bundle-envelope',action='store_true');p.add_argument('--every',type=int,default=3);p.add_argument('--frames',type=int,default=300);p.add_argument('--window',type=int,default=11);p.add_argument('--alpha',type=float,default=.15);a=p.parse_args()
    if a.every<1 or a.frames<1:raise ValueError('Positive frame limits required')
    source=int(a.source) if a.source.isdecimal() else a.source;cap=cv2.VideoCapture(source)
    if not cap.isOpened():raise RuntimeError('Cannot open camera/video')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);area_filter=HybridMADEMA(a.window,a.alpha);width_filter=HybridMADEMA(a.window,a.alpha);roi=[int(x) for x in a.roi.split(',')] if a.roi else None
    try:
        with out.open('w',newline='') as f:
            columns=['frame','source_time_ms','area_px2','area_smoothed_px2','width_px','width_smoothed_px','occupancy_percent','orientation_deg','latency_ms','warnings']
            writer=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');writer.writeheader()
            for frame in range(a.frames):
                ok,bgr=cap.read()
                if not ok:break
                if frame%a.every:continue
                im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));r,_,_=analyze_fibres(im,mode=a.mode,roi=roi,microns_per_pixel=a.microns_per_pixel,bundle_envelope=a.bundle_envelope,max_side=640)
                # Keep filters in original-ROI pixel units. Never smooth a missing width as zero.
                width=r['median_apparent_width_px'];smooth_width=width_filter.update(width) if width is not None else None
                writer.writerow(dict(frame=frame,source_time_ms=cap.get(cv2.CAP_PROP_POS_MSEC),area_px2=r['foreground_area_px2'],area_smoothed_px2=area_filter.update(r['foreground_area_px2']),width_px=width,width_smoothed_px=smooth_width,occupancy_percent=r['occupancy_percent'],orientation_deg=r['orientation_deg'],latency_ms=r['latency_ms'],warnings=' | '.join(r['warnings'])))
    finally:cap.release()
    print(out)

if __name__=='__main__':main()
