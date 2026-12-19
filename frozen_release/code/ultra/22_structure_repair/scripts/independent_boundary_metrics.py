"""Evaluation-only contour operator, distinct from training support/histogram.

This is independent of the loss implementation, NOT expert anatomical truth.
All distances are in working-grid voxels, not scanner millimetres.
"""
import numpy as np
from scipy import ndimage


def otsu_contour(array):
    x=np.asarray(array,dtype=np.float32)
    if x.ndim!=3 or not np.isfinite(x).all():raise RuntimeError('Invalid contour image')
    smooth=ndimage.gaussian_filter(x,.6)
    hist,edges=np.histogram(smooth,bins=256,range=(-1,1))
    centres=(edges[1:]+edges[:-1])/2
    probability=hist.astype(np.float64)/hist.sum()
    weight=np.cumsum(probability);moment=np.cumsum(probability*centres)
    denom=weight*(1-weight)
    score=np.divide((moment[-1]*weight-moment)**2,denom,out=np.full_like(weight,-1.),where=denom>1e-10)
    threshold=float(centres[int(score.argmax())])
    mask=smooth>threshold
    labels,_=ndimage.label(mask,structure=np.ones((3,3,3)))
    counts=np.bincount(labels.ravel());counts[0]=0
    if not counts.max():raise RuntimeError('Empty independent contour')
    mask=ndimage.binary_fill_holes(labels==int(counts.argmax()))
    return mask,threshold


def compare_contours(candidate,reference):
    candidate=np.asarray(candidate,dtype=bool);reference=np.asarray(reference,dtype=bool)
    if candidate.shape!=reference.shape or not candidate.any() or not reference.any():raise RuntimeError('Invalid contour pair')
    a=candidate^ndimage.binary_erosion(candidate);b=reference^ndimage.binary_erosion(reference)
    da=ndimage.distance_transform_edt(~a);db=ndimage.distance_transform_edt(~b)
    distances=np.concatenate([db[a],da[b]])
    return {'independent_asd_vox':float(distances.mean()),'independent_hd95_vox':float(np.quantile(distances,.95)),
        'independent_dice':float(2*(candidate&reference).sum()/(candidate.sum()+reference.sum())),
        'independent_volume_absdelta':float(abs(candidate.mean()-reference.mean()))}


def evaluate_boundary(array,reference_mask):
    mask,t=otsu_contour(array)
    return {**compare_contours(mask,reference_mask),'independent_threshold':t}
