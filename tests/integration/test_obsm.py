"""Census accuracy for ingested ``obsm``. Uses the processed slice, not raw."""
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

from cspray.data import SprayData
from cspray.read import OBSM_MAX_DIMS, construct_h5ad_path_df, inspect_h5ads


def _dense_obsm_keys(adata, cap=OBSM_MAX_DIMS):
    """Keys the reader should keep under ``obsm_keys='all'`` (same guard)."""
    keys = []
    n_obs = adata.n_obs
    for key, val in adata.obsm.items():
        if sparse.issparse(val) or isinstance(val, pd.DataFrame):
            continue
        arr = np.asarray(val)
        if arr.ndim != 2 or arr.shape[0] != n_obs:
            continue
        n_dims = int(arr.shape[1])
        if n_dims == n_obs or n_dims > cap:
            continue
        keys.append(str(key))
    return keys


def _from_h5ads(spark, path, **kw):
    listing = construct_h5ad_path_df(path=path, spark=spark)
    row = inspect_h5ads(listing, spark, force_partitioning=1).collect()[0]
    if row.has_raw and row.raw_csr:
        from_raw = True
    elif row.main_csr:
        from_raw = False
    else:
        pytest.skip("census processed slice X is not CSR in raw or main")
    return SprayData.from_h5ads(
        spark, path=path, from_raw=from_raw, mode='delta',
        force_partitioning=4, **kw,
    )


def test_obsm_default_off_on_processed(processed_obsm_h5ad, spark_collect):
    sdata = _from_h5ads(spark_collect, processed_obsm_h5ad)
    sdata.set_intermediary_persistance(False)
    assert sdata.obsm is None


def test_obsm_matches_scanpy_processed(processed_obsm_h5ad, spark_collect):
    path = processed_obsm_h5ad
    adata = sc.read_h5ad(path)
    expect_keys = _dense_obsm_keys(adata)
    if not expect_keys:
        pytest.skip("census processed slice has no dense 2-D obsm under the guard")

    sdata = _from_h5ads(spark_collect, path, obsm_keys='all')
    sdata.set_intermediary_persistance(False)
    assert sdata.obsm is not None
    pdf = sdata.obsm.toPandas()
    got_keys = set(pdf['key'].unique())
    assert got_keys == set(expect_keys)

    for key in expect_keys:
        expected = np.asarray(adata.obsm[key], dtype=np.float32)
        sub = pdf.loc[pdf['key'] == key].sort_values('cell_idx')
        assert list(sub['cell_idx']) == list(range(adata.n_obs))
        assert (sub['n_dims'] == expected.shape[1]).all()
        assert set(sub['source']) == {'h5ad'}
        got = np.stack(sub['features'].to_numpy())
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
