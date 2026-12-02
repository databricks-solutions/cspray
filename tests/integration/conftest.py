import pytest
import tempfile
import os
import shutil

import cellxgene_census

import scanpy as sc
from cspray.data import SprayData
import cspray as cs
import pandas as pd
import numpy as np

_CENSUS_VERSION = '2025-01-30'
_CENSUS_DENSE_ID = '0de831e0-a525-4ec5-b717-df56f2de2bf0'
_CENSUS_CSR_ID = 'bdd109f1-ca27-45dc-bb9f-473008449428'


def _census_cache_dir():
    path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '.cache', 'census')
    )
    os.makedirs(path, exist_ok=True)
    return path


def _census_refresh():
    return os.environ.get('CSPRAY_CENSUS_REFRESH', '').strip().lower() in {
        '1', 'true', 'yes',
    }


def _cached_h5ad(path, fill):
    """Return ``path``, downloading/writing only on miss or refresh. Keep on disk."""
    if _census_refresh() and os.path.exists(path):
        os.remove(path)
        print(f'census cache refresh: {path}')
    if os.path.exists(path):
        print(f'census cache hit: {path}')
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f'census cache miss: {path}')
    fill(path)
    return path


def _census_source_path(dataset_id, census_version=_CENSUS_VERSION):
    return os.path.join(
        _census_cache_dir(), f'{dataset_id}_{census_version}.h5ad',
    )


def _census_slice_path(dataset_id, kind, census_version=_CENSUS_VERSION):
    return os.path.join(
        _census_cache_dir(),
        f'{dataset_id}_{census_version}_{kind}_n500.h5ad',
    )


def _download_census_source(dataset_id, census_version=_CENSUS_VERSION):
    path = _census_source_path(dataset_id, census_version)

    def fill(dest):
        cellxgene_census.download_source_h5ad(
            dataset_id=dataset_id,
            to_path=dest,
            census_version=census_version,
            progress_bar=False,
        )

    return _cached_h5ad(path, fill)


# def my_write_fn(df, name:str):
#     df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(name)

# def my_read_fn(spark, name:str):
#     return spark.read.format("delta").load(name)

@pytest.fixture(scope="session")
def census_source_h5ad():
    """CELLxGENE source on disk (processed object). Cached under tests/.cache/census."""
    yield _download_census_source(_CENSUS_DENSE_ID)


@pytest.fixture(scope="session")
def census_slice_h5ads(census_source_h5ad):
    """500-cell slices: raw counts (pipeline) and processed (obsm). Cached next to source."""
    processed_path = _census_slice_path(_CENSUS_DENSE_ID, 'processed')
    raw_path = _census_slice_path(_CENSUS_DENSE_ID, 'raw')
    if _census_refresh():
        for p in (processed_path, raw_path):
            if os.path.exists(p):
                os.remove(p)
                print(f'census cache refresh: {p}')
    have_p = os.path.exists(processed_path)
    have_r = os.path.exists(raw_path)
    if have_p:
        print(f'census cache hit: {processed_path}')
    if have_r:
        print(f'census cache hit: {raw_path}')
    if not (have_p and have_r):
        print(f'census cache miss: slices from {census_source_h5ad}')
        adata = sc.read_h5ad(census_source_h5ad)
        if not have_p:
            adata[:500, :].copy().write(processed_path)
        if not have_r:
            raw_src = adata
            if "_raw" in adata.__dict__ and adata._raw is not None:
                raw_src = adata.raw.to_adata()
            raw_src[:500, :].copy().write(raw_path)
    yield {'raw': raw_path, 'processed': processed_path}


@pytest.fixture(scope="session")
def downloaded_file(census_slice_h5ads):
    """500-cell slice of **raw** counts. ``raw.to_adata()`` drops ``obsm``.

    Pipeline tests use this. Do not use it to check embeddings.
    """
    yield census_slice_h5ads['raw']


@pytest.fixture(scope="session")
def processed_obsm_h5ad(census_slice_h5ads):
    """500-cell slice of the **processed** Census object, ``obsm`` kept.

    AnnData slices embeddings with cells. Independent of ``downloaded_file``.
    """
    yield census_slice_h5ads['processed']


@pytest.fixture(scope="session")
def census_csr_layers_source_h5ad():
    """CELLxGENE source with a CSR ``/layers`` group."""
    yield _download_census_source(_CENSUS_CSR_ID)


@pytest.fixture(scope="session")
def processed_csr_layers_h5ad(census_csr_layers_source_h5ad):
    """500-cell processed slice; ``/layers`` CSR kept. Not ``raw.to_adata()``."""
    path = _census_slice_path(_CENSUS_CSR_ID, 'processed')

    def fill(dest):
        adata = sc.read_h5ad(census_csr_layers_source_h5ad)
        adata[:500, :].copy().write(dest)

    yield _cached_h5ad(path, fill)

@pytest.fixture(scope="module")
def scanpy_read_stage(downloaded_file):
    adata = sc.read_h5ad(
        downloaded_file,
    )
    return adata

@pytest.fixture(scope="module")
def scanpy_pp_stage(scanpy_read_stage):

    adata = scanpy_read_stage

    gene_col = 'index'

    # for later testing
    adata.obs['int_idx'] = np.arange(len(adata.obs))
    adata.var['int_idx'] = np.arange(len(adata.var))

    adata.var = adata.var.reset_index()
    # adata.var['index'] = adata.var['index'].astype(str) 
    adata.var['Gene name'] = adata.var['index']
    adata.var = adata.var.set_index('index')

    adata.var["mt"] = adata.var['Gene name'].str.startswith("MT-",na=False)
    # ribosomal genes
    adata.var["ribo"] = adata.var['Gene name'].str.startswith(("RPS", "RPL"),na=False)
    # hemoglobin genes
    adata.var["hb"] = adata.var['Gene name'].str.contains("^HB[^(P)]",na=False)

    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt", "ribo", "hb"], inplace=True, log1p=True
    )

    print("start filter")
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
    adata = adata[adata.obs.pct_counts_mt < 8, :]
    return adata

@pytest.fixture(scope="module")
def scanpy_ppnorm_stage(scanpy_pp_stage):

    adata = scanpy_pp_stage

    sc.pp.normalize_total(adata,target_sum=1e4)
    return adata

@pytest.fixture(scope="module")
def scanpy_ppnormlog_stage(scanpy_ppnorm_stage):

    adata = scanpy_ppnorm_stage

    sc.pp.log1p(adata)
    return adata

@pytest.fixture(scope="module")
def scanpy_hvg_stage(scanpy_ppnormlog_stage):

    adata = scanpy_ppnormlog_stage

    sc.pp.highly_variable_genes(adata, n_top_genes=500)
    return adata

####################################################################
################ CSPRAY FIXTURES ################################
####################################################################

@pytest.fixture(scope="module")
def build_dir():
    temp_dir = tempfile.TemporaryDirectory()
    yield temp_dir.name
    #teardown
    shutil.rmtree(temp_dir.name)

@pytest.fixture(scope="module")
def cspray_read_stage(downloaded_file, spark_collect, build_dir):
    
    sdata = SprayData.from_h5ads(
      spark_collect,
      path=downloaded_file,
      force_partitioning=4, # optional forcing of partitions - only useful for small numbers of files/chunks, set to total cores
      from_raw=False, # we could force reading from raw field in h5ad (normally we would do this for processing the raw counts, here we're just testing an example file without a raw field)
      mode='delta' # use delta tables on disk for storage
    )
    sdata.to_tables_and_reset(
      spark_collect,
      table_base=build_dir, 
      join_char='/bronze_', 
    )
    return sdata

@pytest.fixture(scope="module")
def cspray_pp_stage(cspray_read_stage, spark_collect, build_dir):

    sdata = cspray_read_stage

    cs.pp.calculate_qc_metrics(sdata)
    cs.pp.filter_cells(sdata)
    cs.pp.filter_genes(sdata)
    cs.pp.apply_samplewise_mt_statistic(sdata)
    cs.pp.filter_cells_on_mt(sdata)

    cs.pp.normalize(sdata)
    cs.pp.log1p_counts(sdata)

    sdata.to_tables_and_reset(
        spark_collect,
        table_base=build_dir, 
        join_char='/silver_pp_', 
    )
    return sdata

@pytest.fixture(scope="module")
def cspray_hvg_stage(cspray_pp_stage, spark_collect, build_dir):

    sdata = cspray_pp_stage

    cs.pp.calculate_hvg(sdata, n_hvg=500)

    sdata.to_tables_and_reset(
        spark_collect,
        table_base=build_dir, 
        join_char='/silver_hvg_', 
        subset=['X','var','obs','sta']
    )
    return sdata

@pytest.fixture(scope="module")
def cspray_final_stage(cspray_hvg_stage, spark_collect, build_dir):
    sdata = cspray_hvg_stage
    
    cs.pp.pca(sdata, n_hvg=500)
    sdata.to_tables_and_reset(
        spark_collect,
        table_base=build_dir, 
        join_char='/silver_pca_',
        subset=['obs'] 
    )

    scores_pdf = cs.tl.kmeans(sdata, ks=[2,3])
    sdf_rank = cs.tl.rank_marker_genes(sdata, fc_cutoff=0.15)

    sdata.to_tables_and_reset(
        spark_collect,
        table_base=build_dir, 
        join_char='/gold_',
        subset = ['clu','obs','sam','sta'] # only save key tables
    )
    return sdata
