import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('feature_diagnostic',Path(__file__).resolve().parents[2]/'scripts/diagnostics/dropvla_feature_similarity.py')
diagnostic=importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def test_identical_and_scaled_features_distinguish_direction_from_magnitude():
    x=np.arange(1,13,dtype=float).reshape(4,3)
    mask=np.array([True,False,False,False])
    identity,_=diagnostic.metrics(x,x.copy(),mask)
    assert identity['flattened_cosine']==pytest.approx(1)
    assert identity['relative_l2']==0
    scaled,_=diagnostic.metrics(x,2*x,mask)
    assert scaled['flattened_cosine']==pytest.approx(1)
    assert scaled['relative_l2']==pytest.approx(1)
    assert scaled['norm_ratio']==pytest.approx(2)


def test_local_change_not_hidden_by_many_unchanged_tokens():
    x=np.ones((256,3));y=x.copy();y[0]=-x[0]
    mask=np.arange(256)==0
    result,tokens=diagnostic.metrics(x,y,mask)
    assert result['flattened_cosine']>.99
    assert result['local_token_cosine']==pytest.approx(-1)
    assert result['nonlocal_token_cosine']==pytest.approx(1)
    assert tokens[0]==pytest.approx(-1)


def test_zero_norm_is_undefined_not_false_similarity():
    x=np.zeros((4,3));result,tokens=diagnostic.metrics(x,x,np.array([True,False,False,False]))
    assert result['flattened_cosine'] is None and result['relative_l2'] is None
    assert result['undefined_token_cosines']==4 and np.isnan(tokens).all()


def test_pixel_mask_maps_to_matching_spatial_tokens():
    mask=np.zeros((224,224),dtype=bool);mask[5:16,5:16]=True
    tokens=diagnostic.spatial_mask(mask,256)
    assert np.flatnonzero(tokens).tolist()==[0,1,16,17]
    with pytest.raises(ValueError):diagnostic.spatial_mask(mask,257)


def test_nonfinite_or_misaligned_features_rejected():
    x=np.ones((4,3));x[0,0]=np.nan
    with pytest.raises(ValueError):diagnostic.metrics(x,x,np.ones(4,dtype=bool))
    with pytest.raises(ValueError):diagnostic.metrics(np.ones((4,3)),np.ones((4,4)),np.ones(4,dtype=bool))
