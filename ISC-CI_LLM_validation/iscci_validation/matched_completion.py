"""Explicit vocabulary controls for the retrospective completion comparison."""
import numpy as np


def matched_columns(source, completed, mode):
    if source.shape!=completed.shape or not np.isin(source,[0,1]).all() or not np.isin(completed,[0,1]).all():
        raise ValueError('Aligned binary matrices required; unknown judgments must be excluded explicitly')
    s,c=source.sum(0)>3,completed.sum(0)>3
    if mode=='candidate_matched':
        a=np.arange(source.shape[1]);return a,a.copy()
    if mode=='native_retention':return np.flatnonzero(s),np.flatnonzero(c)
    if mode=='shared_retained':
        a=np.flatnonzero(s&c);return a,a.copy()
    raise ValueError('Unknown vocabulary rule')
