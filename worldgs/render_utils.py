"""Shared production helper; implementation moved unchanged from worldgs/reference_pipeline.py."""
import numpy as np

def boundaries(hit,owners):
    ids=np.full(hit['faces'].shape,-1,int);valid=hit['faces']>=0;ids[valid]=owners[hit['faces'][valid]];edge=np.zeros(ids.shape,bool);edge[1:]|=ids[1:]!=ids[:-1];edge[:,1:]|=ids[:,1:]!=ids[:,:-1];return np.uint8(edge&valid)*255
