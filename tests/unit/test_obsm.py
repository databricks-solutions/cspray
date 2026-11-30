import os
import pytest

from cspray.data import SprayData
from cspray import ingest
from pyspark.sql import functions as F
from pyspark.sql import types as T


def _from_h5ads(spark, path, **kw):
    return SprayData.from_h5ads(
        spark, path=path, from_raw=False, mode='delta',
        force_partitioning=2, **kw,
    )


def test_from_h5ads_obsm_default_off(dummy_h5ad_obsm_pair, spark_collect):
    sdata = _from_h5ads(spark_collect, dummy_h5ad_obsm_pair)
    assert sdata.obsm is None


def test_from_h5ads_obsm_reads_long(dummy_h5ad_obsm_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_obsm_pair, obsm_keys=['X_pca'],
    )
    df = sdata.obsm
    assert df is not None
    assert {f.name: f.dataType for f in df.schema.fields}['features'] == T.ArrayType(
        T.FloatType(), True
    )
    rows = df.orderBy('fp_int', 'cell_idx').collect()
    assert {r.key for r in rows} == {'X_pca'}
    assert {r.source for r in rows} == {'h5ad'}
    by_fp = {}
    for r in rows:
        by_fp.setdefault(r.fp_int, []).append(r)
    widths = sorted({r.n_dims for r in rows})
    assert widths == [4, 6]
    a_rows = [r for r in rows if r.n_dims == 4]
    assert len(a_rows) == 3
    assert a_rows[0].features == [0.0, 1.0, 2.0, 3.0]
    assert a_rows[0].n_dims == len(a_rows[0].features)
    b_rows = [r for r in rows if r.n_dims == 6]
    assert len(b_rows) == 3
    assert b_rows[0].features == [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]


def test_obsm_missing_key_in_one_file(dummy_h5ad_obsm_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_obsm_pair, obsm_keys=['X_umap'],
    )
    rows = sdata.obsm.collect()
    assert {r.key for r in rows} == {'X_umap'}
    assert len(rows) == 3
    assert rows[0].features == [10.0, 20.0]


def test_obsm_int_cast_to_float32(dummy_h5ad_obsm_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_obsm_pair, obsm_keys=['spatial'],
    )
    rows = sdata.obsm.orderBy('cell_idx').collect()
    assert len(rows) == 3
    assert rows[0].features == [0.0, 0.0]
    assert rows[2].features == [2.0, 1.0]


def test_obsm_requested_key_no_file_warns(dummy_h5ad_obsm_pair, spark_collect):
    with pytest.warns(UserWarning, match='not found in any file'):
        sdata = _from_h5ads(
            spark_collect, dummy_h5ad_obsm_pair, obsm_keys=['no_such_key'],
        )
    assert sdata.obsm.count() == 0


def test_obsm_all_skips_guarded_keys(dummy_h5ad_obsm_pair, spark_collect):
    sdata = _from_h5ads(spark_collect, dummy_h5ad_obsm_pair, obsm_keys='all')
    keys = {r.key for r in sdata.obsm.select('key').distinct().collect()}
    assert keys == {'X_pca', 'X_umap', 'spatial'}
    assert 'graph' not in keys
    assert 'wide' not in keys
    assert 'sparse_emb' not in keys


@pytest.mark.parametrize('key, match', [
    ('graph', 'square'),
    ('wide', 'cap'),
    ('sparse_emb', 'dense'),
])
def test_obsm_named_guard_errors(
    dummy_h5ad_obsm_pair, spark_collect, key, match,
):
    with pytest.raises(Exception, match=match):
        _from_h5ads(
            spark_collect, dummy_h5ad_obsm_pair, obsm_keys=[key],
        ).obsm.count()


def test_obsm_chunk_alignment(dummy_h5ad_obsm_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_obsm_pair[0],
        obsm_keys=['X_pca'], metadata_chunk_size=2,
    )
    obs_idx = {r.cell_idx for r in sdata.obs.select('cell_idx').collect()}
    om_idx = {r.cell_idx for r in sdata.obsm.select('cell_idx').collect()}
    assert om_idx == obs_idx == {0, 1, 2}
    assert sdata.obsm.count() == 3


def test_ingest_obsm_default_off_no_table(
    dummy_h5ad_obsm_pair, spark_collect, tmp_path,
):
    h5dir = tmp_path / 'h5ads'
    h5dir.mkdir()
    os.symlink(dummy_h5ad_obsm_pair[0], h5dir / 'a.h5ad')
    tables = str(tmp_path / 'tables')
    ingest.run(
        spark_collect, path=str(h5dir), table_base=tables, join_char='/',
        mode='delta', from_raw=False, force_partitioning=2,
        create_if_not_exists=True,
    )
    assert not os.path.exists(os.path.join(tables, 'obsm'))


def test_ingest_obsm_replace_where_keeps_other(
    dummy_h5ad_obsm_pair, spark_collect, tmp_path,
):
    h5dir = tmp_path / 'h5ads'
    h5dir.mkdir()
    a = str(h5dir / 'a.h5ad')
    b = str(h5dir / 'b.h5ad')
    os.symlink(dummy_h5ad_obsm_pair[0], a)
    os.symlink(dummy_h5ad_obsm_pair[1], b)
    tables = str(tmp_path / 'tables')
    kw = dict(
        spark=spark_collect, path=str(h5dir), table_base=tables, join_char='/',
        mode='delta', from_raw=False, force_partitioning=2,
        create_if_not_exists=True, obsm_keys=['X_pca'],
    )
    ingest.run(**kw)
    om = spark_collect.read.format('delta').load(tables + '/obsm')
    b_n = om.filter(F.col('n_dims') == 6).count()
    assert b_n == 3
    ingest.run(**kw, force=a)
    om2 = spark_collect.read.format('delta').load(tables + '/obsm')
    assert om2.filter(F.col('n_dims') == 6).count() == b_n
    assert om2.filter(F.col('n_dims') == 4).count() == 3
    assert om2.count() == 6
