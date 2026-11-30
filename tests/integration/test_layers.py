"""Census accuracy for ingested ``layers``. Uses the processed slice, not raw."""
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

from cspray.data import SprayData
from cspray.read import construct_h5ad_path_df, inspect_h5ads


def _readable_layer_keys(adata):
    """Keys the reader should keep under ``layer_keys='all'`` (same guard)."""
    keys = []
    n_obs = adata.n_obs
    for key, val in adata.layers.items():
        # AnnData exposes layers[None] as a view of X; that is not /layers on disk.
        if key is None:
            continue
        if isinstance(val, pd.DataFrame) or sparse.isspmatrix_csc(val):
            continue
        if sparse.issparse(val):
            if val.ndim == 2 and val.shape[0] == n_obs:
                keys.append(str(key))
            continue
        arr = np.asarray(val)
        if arr.ndim == 2 and arr.shape[0] == n_obs:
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


def test_layers_default_off_on_processed(processed_obsm_h5ad, spark_collect):
    sdata = _from_h5ads(spark_collect, processed_obsm_h5ad)
    sdata.set_intermediary_persistance(False)
    assert sdata.layers is None


def test_layers_matches_scanpy_processed(processed_obsm_h5ad, spark_collect):
    path = processed_obsm_h5ad
    adata = sc.read_h5ad(path)
    expect_keys = _readable_layer_keys(adata)
    if not expect_keys:
        pytest.skip("census processed slice has no CSR/dense layers under the guard")

    sdata = _from_h5ads(spark_collect, path, layer_keys='all')
    sdata.set_intermediary_persistance(False)
    assert sdata.layers is not None
    pdf = sdata.layers.toPandas()
    got_keys = set(pdf['key'].unique())
    assert got_keys == set(expect_keys)

    for key in expect_keys:
        raw = adata.layers[key]
        expected = (
            raw.astype(np.float32)
            if sparse.issparse(raw)
            else np.asarray(raw, dtype=np.float32)
        )
        if sparse.issparse(expected):
            expected = expected.toarray()
        exp_coo = sparse.coo_matrix(expected)
        sub = pdf.loc[pdf['key'] == key]
        assert len(sub) == exp_coo.nnz
        got = sparse.coo_matrix(
            (
                sub['expression'].to_numpy(dtype=np.float32),
                (
                    sub['cell_idx'].to_numpy(dtype=np.int64),
                    sub['gene_idx'].to_numpy(dtype=np.int64),
                ),
            ),
            shape=expected.shape,
        )
        np.testing.assert_allclose(got.toarray(), expected, rtol=1e-5, atol=1e-5)
