"""Geometry of visible fibres at native ROI resolution and causal monitoring.

Image measurements are appearance/geometry proxies. They are not commercial
jute grades, tex fineness, mechanical strength, or mass-based root content.
"""
from __future__ import annotations
import math
import time
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage import color, feature, filters, measure, morphology


def _centerline_length(skeleton):
    """Approximate geodesic diameter of the largest visible skeleton component."""
    labeled, count=ndi.label(skeleton,np.ones((3,3)))
    if not count:return 0.0
    sizes=np.bincount(labeled.ravel());sizes[0]=0;part=labeled==sizes.argmax()
    yy,xx=np.nonzero(part);n=len(yy)
    if n<2:return float(n)
    index=np.full(part.shape,-1,dtype=np.int32);index[yy,xx]=np.arange(n)
    sources=[];targets=[];weights=[]
    for dy,dx in [(0,1),(1,-1),(1,0),(1,1)]:
        ny,nx=yy+dy,xx+dx;valid=(ny>=0)&(ny<part.shape[0])&(nx>=0)&(nx<part.shape[1]);a=np.flatnonzero(valid)
        b=index[ny[valid],nx[valid]];ok=b>=0;a=a[ok];b=b[ok]
        sources.extend(a.tolist());targets.extend(b.tolist());weights.extend([math.hypot(dy,dx)]*len(a))
    graph=coo_matrix((weights,(sources,targets)),shape=(n,n)).tocsr();graph=graph+graph.T
    first=dijkstra(graph,directed=False,indices=0);endpoint=int(np.argmax(np.where(np.isfinite(first),first,-1)))
    second=dijkstra(graph,directed=False,indices=endpoint)
    return float(np.max(second[np.isfinite(second)]))


def analyze_fibres(image, *, mode='auto', microns_per_pixel=None, roi=None, max_side=1600, min_area=24, bundle_envelope=False):
    start=time.perf_counter();image=ImageOps.exif_transpose(image).convert('RGB')
    original_size=image.size
    if roi is not None:
        if len(roi)!=4:raise ValueError('ROI must be x,y,width,height')
        x,y,w,h=[int(v) for v in roi]
        if min(x,y)<0 or min(w,h)<16 or x+w>image.width or y+h>image.height:raise ValueError('ROI outside image or smaller than 16 pixels')
        image=image.crop((x,y,x+w,y+h))
    if microns_per_pixel is not None and (not np.isfinite(microns_per_pixel) or microns_per_pixel<=0):
        raise ValueError('Calibration must be finite and positive')
    width,height=image.size;scale=min(1,max_side/max(image.size))
    if scale<1:image=image.resize((round(width*scale),round(height*scale)),Image.Resampling.BILINEAR)
    rgb=np.asarray(image,dtype=np.float32)/255;gray=color.rgb2gray(rgb);h,w=gray.shape
    if min(h,w)<16:raise ValueError('Image is too small')
    warnings=[]
    if mode=='auto':
        border=np.concatenate([rgb[:max(1,h//20)].reshape(-1,3),rgb[-max(1,h//20):].reshape(-1,3),rgb[:,:max(1,w//20)].reshape(-1,3),rgb[:,-max(1,w//20):].reshape(-1,3)])
        bg=np.median(border,axis=0);distance=np.linalg.norm(rgb-bg,axis=2)
        threshold=filters.threshold_otsu(distance) if distance.std()>1e-6 else float(distance.max()+1)
        mask=distance>threshold;segmentation='border_color_distance_otsu'
    elif mode in {'bright','dark'}:
        threshold=filters.threshold_otsu(gray) if gray.std()>1e-6 else float(gray.max()+1)
        mask=gray>threshold if mode=='bright' else gray<threshold;segmentation='grayscale_otsu_'+mode
    else:raise ValueError('Mode must be auto, bright, or dark')
    labels,n=ndi.label(mask);counts=np.bincount(labels.ravel());keep=counts>=max(4,int(min_area*scale*scale));keep[0]=False;mask=keep[labels]
    inverse,n=ndi.label(~mask);counts=np.bincount(inverse.ravel());small=counts<max(4,int(24*scale*scale));small[0]=False;mask |= small[inverse]
    mask=morphology.closing(mask,morphology.disk(1))
    if bundle_envelope and mask.any():
        mask=morphology.convex_hull_image(mask)
        warnings.append('Convex bundle envelope selected: internal gaps are filled; area and width describe the envelope, not individual strands.')
    regions=measure.regionprops(measure.label(mask));skeleton=morphology.skeletonize(mask)
    degree=ndi.convolve(skeleton.astype(np.uint8),np.ones((3,3),dtype=np.uint8))-skeleton
    dist=ndi.distance_transform_edt(mask)
    valid_skeleton=skeleton & (degree==2) & (dist>=1)
    widths=2*dist[valid_skeleton]/scale
    # Avoid partial-edge widths and distinguish strands from branched/merged bundles.
    edge_margin=max(2,int(.01*min(h,w)));valid_skeleton[:edge_margin]=False;valid_skeleton[-edge_margin:]=False;valid_skeleton[:,:edge_margin]=False;valid_skeleton[:,-edge_margin:]=False
    widths=2*dist[valid_skeleton]/scale
    area=float(mask.sum()/scale**2);occupancy=float(mask.mean());largest=max(regions,key=lambda r:r.area) if regions else None
    length=_centerline_length(skeleton)/scale
    ys,xs=np.nonzero(mask);orientation=None;alignment=None;major=minor=0.0
    if len(xs)>=3:
        points=np.column_stack([xs,ys]);eigenvalues,eigenvectors=np.linalg.eigh(np.cov(points.T));direction=eigenvectors[:,-1]
        orientation=float(np.degrees(np.arctan2(direction[1],direction[0]))%180)
        alignment=float((eigenvalues[-1]-eigenvalues[0])/max(eigenvalues.sum(),1e-12));projected=points@eigenvectors
        minor,major=(np.ptp(projected,axis=0)/scale).tolist()
    touched=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
    if touched:warnings.append('Foreground touches ROI boundary: visible length is cropped, not total staple length.')
    if occupancy<.005:warnings.append('Insufficient segmented foreground.')
    if occupancy>.85:warnings.append('Foreground fills most of the ROI; isolate fibres or choose another segmentation mode.')
    if gray.std()<.015:warnings.append('Low image contrast.')
    branch_count=int((skeleton&(degree>=3)).sum());branch_fraction=float(branch_count/max(1,skeleton.sum()))
    if branch_fraction>.1:warnings.append('Branched or overlapping foreground: widths describe the segmented bundle, not individual fibre diameter.')
    canny=feature.canny(gray,sigma=1.2);foreground_rgb=rgb[mask]
    brightness=float(gray[mask].mean()) if mask.any() else None
    lab=color.rgb2lab(rgb)
    lab_mean=lab[mask].mean(axis=0).tolist() if mask.any() else None
    result=dict(analysis='visible_fibre_geometry_v2',segmentation=segmentation,threshold=float(threshold),input_size=list(original_size),roi=list(roi) if roi else None,
        analysis_size=[w,h],geometry_target='convex_bundle_envelope' if bundle_envelope else 'segmented_visible_strands',resize_scale=scale,foreground_area_px2=area,occupancy_percent=100*occupancy,
        visible_centerline_length_px=length,projected_span_px=float(major),projected_width_px=float(minor),component_count=len(regions),
        median_apparent_width_px=float(np.median(widths)) if len(widths) else None,
        width_p10_px=float(np.quantile(widths,.1)) if len(widths) else None,width_p90_px=float(np.quantile(widths,.9)) if len(widths) else None,
        width_cv_percent=float(100*widths.std()/widths.mean()) if len(widths) else None,
        orientation_deg=orientation,alignment_index=alignment,edge_density_percent=float(100*canny.mean()),
        skeleton_branch_fraction=branch_fraction,brightness_mean=brightness,lab_mean=lab_mean,
        intensity_texture_std=float(gray[mask].std()) if mask.any() else None,
        border_censored=touched,microns_per_pixel=microns_per_pixel,physical_calibration_available=microns_per_pixel is not None,
        commercial_grade=None,mechanical_strength=None,fineness_tex=None,root_mass_percent=None,
        warnings=warnings,latency_ms=0.0,
        note='Apparent mask/bundle width and visible span only; no validated jute defect percentage or commercial grade.')
    if microns_per_pixel is not None:
        for key in ['visible_centerline_length_px','projected_span_px','projected_width_px','median_apparent_width_px','width_p10_px','width_p90_px']:
            result[key.replace('_px','_um')]=None if result[key] is None else result[key]*microns_per_pixel
        result['foreground_area_um2']=area*microns_per_pixel**2
    overlay=rgb.copy();overlay[mask]=.65*overlay[mask]+.35*np.array([.1,.9,.4]);overlay[skeleton]=[1,.2,.1]
    result['latency_ms']=round((time.perf_counter()-start)*1000,3)
    return result,Image.fromarray(np.uint8(np.clip(overlay,0,1)*255)),Image.fromarray(mask.astype(np.uint8)*255)
