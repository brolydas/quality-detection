"""Causal signal smoothing inspired by the uploaded lotus monitoring study.

Monitoring only. Do not connect this research demo to machine actuation.
"""
from collections import deque

class HybridMADEMA:
    def __init__(self, window=11, alpha=.15):
        if window<1 or not 0<alpha<=1:raise ValueError('Positive window and alpha in (0,1] required')
        self.values=deque(maxlen=window);self.alpha=alpha;self.e1=None;self.e2=None
    def update(self,value):
        self.values.append(float(value));mean=sum(self.values)/len(self.values)
        if self.e1 is None:self.e1=self.e2=mean
        else:
            self.e1=self.alpha*mean+(1-self.alpha)*self.e1
            self.e2=self.alpha*self.e1+(1-self.alpha)*self.e2
        return 2*self.e1-self.e2


def visible_geometry(image, background='dark', pixels_per_mm=None):
    """Experimental Otsu segmentation for isolated fibers on a uniform background.

    Not used for benchmark decisions. No tensile-strength or moisture estimate.
    """
    import numpy as np
    from scipy.ndimage import binary_opening, label
    from PIL import Image
    gray=np.asarray(image.convert('L'),dtype=np.float32)/255
    hist,edges=np.histogram(gray,bins=256,range=(0,1));p=hist/max(hist.sum(),1)
    centers=(edges[:-1]+edges[1:])/2;omega=np.cumsum(p);mu=np.cumsum(p*centers)
    between=(mu[-1]*omega-mu)**2/np.maximum(omega*(1-omega),1e-12)
    threshold=centers[int(np.argmax(between))]
    mask=gray>threshold if background=='dark' else gray<threshold
    mask=binary_opening(mask,iterations=1)
    objects,n=label(mask)
    ys,xs=np.nonzero(mask)
    result={'area_pixels':int(mask.sum()),'foreground_fraction':float(mask.mean()),'components':int(n),'threshold':float(threshold),
            'calibrated':pixels_per_mm is not None,'note':'Projection dimensions and foreground area only; overlaps and thin fibers bias measurements.'}
    if len(xs):
        points=np.column_stack((xs,ys));cov=np.cov(points.T) if len(points)>2 else np.zeros((2,2));_,vectors=np.linalg.eigh(cov)
        proj=points@vectors;spans=np.ptp(proj,axis=0)
        result.update(projected_length_pixels=float(spans[1]),projected_width_pixels=float(spans[0]))
        if pixels_per_mm is not None:
            if pixels_per_mm<=0:raise ValueError('pixels_per_mm must be positive')
            result.update(projected_length_mm=float(spans[1]/pixels_per_mm),area_mm2=float(mask.sum()/pixels_per_mm**2))
    return result,mask
