"""Census accuracy for ingested ``layers``. Uses the processed slice, not raw."""
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from pyspark.sql import functions as F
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
    """Every stored nnz equals Scanpy. Compare in Spark; do not collect the table."""
    path = processed_obsm_h5ad
    adata = sc.read_h5ad(path)
    expect_keys = _readable_layer_keys(adata)
    if not expect_keys:
        pytest.skip("census processed slice has no CSR/dense layers under the guard")

    sdata = _from_h5ads(spark_collect, path, layer_keys='all')
    sdata.set_intermediary_persistance(False)
    assert sdata.layers is not None
    got_keys = {r.key for r in sdata.layers.select('key').distinct().collect()}
    assert got_keys == set(expect_keys)

    for key in expect_keys:
        raw = adata.layers[key]
        if sparse.issparse(raw):
            expected = raw.astype(np.float32).toarray()
        else:
            expected = np.asarray(raw, dtype=np.float32)
        n_expect = int(np.count_nonzero(expected))
        bc = spark_collect.sparkContext.broadcast(expected)
        atol = 1e-5
        rtol = 1e-5

        def _cmp(pdf_iter):
            exp = bc.value
            n_obs, n_vars = exp.shape
            for pdf in pdf_iter:
                if pdf.empty:
                    yield pd.DataFrame({
                        'n': np.array([0], dtype=np.int64),
                        'n_bad': np.array([0], dtype=np.int64),
                    })
                    continue
                ci = pdf['cell_idx'].to_numpy(dtype=np.int64)
                gi = pdf['gene_idx'].to_numpy(dtype=np.int64)
                val = pdf['expression'].to_numpy(dtype=np.float32)
                ok = (ci >= 0) & (ci < n_obs) & (gi >= 0) & (gi < n_vars)
                pred = np.zeros(len(ci), dtype=np.float32)
                pred[ok] = exp[ci[ok], gi[ok]]
                close = np.abs(val - pred) <= (atol + rtol * np.abs(pred))
                n_bad = int((~ok | ~close).sum())
                yield pd.DataFrame({
                    'n': np.array([len(pdf)], dtype=np.int64),
                    'n_bad': np.array([n_bad], dtype=np.int64),
                })

        stats = (
            sdata.layers.filter(F.col('key') == key)
            .select('cell_idx', 'gene_idx', 'expression')
            .mapInPandas(_cmp, schema='n long, n_bad long')
        )
        n, n_bad = stats.agg(F.sum('n'), F.sum('n_bad')).collect()[0]
        bc.unpersist()
        assert n_bad == 0, f"{key}: {n_bad} values differ from scanpy"
        assert n == n_expect, f"{key}: stored {n} nnz, scanpy {n_expect}"
