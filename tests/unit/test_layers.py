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


def test_from_h5ads_layers_default_off(dummy_h5ad_layers_pair, spark_collect):
    sdata = _from_h5ads(spark_collect, dummy_h5ad_layers_pair)
    assert sdata.layers is None


def test_from_h5ads_layers_reads_long(dummy_h5ad_layers_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_layers_pair, layer_keys=['counts'],
    )
    df = sdata.layers
    assert df is not None
    assert {f.name: f.dataType for f in df.schema.fields}['expression'] == T.FloatType()
    rows = df.orderBy('fp_int', 'cell_idx', 'gene_idx').collect()
    assert {r.key for r in rows} == {'counts'}
    by_fp = {}
    for r in rows:
        by_fp.setdefault(r.fp_int, []).append(r)
    widths = sorted(len(v) for v in by_fp.values())
    assert widths == [3, 5]
    a_rows = [r for r in rows if r.expression in (1.0, 2.0, 3.0)]
    assert len(a_rows) == 3
    assert {(r.cell_idx, r.gene_idx, r.expression) for r in a_rows} == {
        (0, 0, 1.0), (1, 1, 2.0), (2, 2, 3.0),
    }
    b_rows = [r for r in rows if r.expression >= 10.0]
    assert len(b_rows) == 5
    assert {(r.cell_idx, r.gene_idx, r.expression) for r in b_rows} == {
        (0, 0, 10.0), (0, 1, 11.0), (1, 1, 12.0), (2, 2, 13.0), (2, 3, 14.0),
    }


def test_layers_missing_key_in_one_file(dummy_h5ad_layers_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_layers_pair, layer_keys=['spliced'],
    )
    rows = sdata.layers.collect()
    assert {r.key for r in rows} == {'spliced'}
    assert len(rows) == 2
    assert {(r.cell_idx, r.gene_idx, r.expression) for r in rows} == {
        (0, 0, 1.5), (2, 3, 2.5),
    }


def test_layers_int_cast_to_float32(dummy_h5ad_layers_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_layers_pair, layer_keys=['umi'],
    )
    rows = sdata.layers.orderBy('cell_idx', 'gene_idx').collect()
    assert len(rows) == 2
    assert rows[0].expression == 1.0
    assert rows[1].expression == 2.0
    assert rows[1].cell_idx == 2 and rows[1].gene_idx == 3


def test_layers_requested_key_no_file_warns(dummy_h5ad_layers_pair, spark_collect):
    with pytest.warns(UserWarning, match='not found in any file'):
        sdata = _from_h5ads(
            spark_collect, dummy_h5ad_layers_pair, layer_keys=['no_such_key'],
        )
    assert sdata.layers.count() == 0


def test_layers_all_skips_guarded_keys(dummy_h5ad_layers_pair, spark_collect):
    sdata = _from_h5ads(spark_collect, dummy_h5ad_layers_pair, layer_keys='all')
    keys = {r.key for r in sdata.layers.select('key').distinct().collect()}
    assert keys == {'counts', 'spliced', 'umi'}
    assert 'skip_csc' not in keys
    assert 'skip_df' not in keys


@pytest.mark.parametrize('key', ['skip_csc', 'skip_df'])
def test_layers_named_guard_errors(dummy_h5ad_layers_pair, spark_collect, key):
    with pytest.raises(Exception, match='not a CSR or dense'):
        _from_h5ads(
            spark_collect, dummy_h5ad_layers_pair, layer_keys=[key],
        ).layers.count()


def test_layers_chunk_alignment(dummy_h5ad_layers_pair, spark_collect):
    sdata = _from_h5ads(
        spark_collect, dummy_h5ad_layers_pair[0],
        layer_keys=['counts'], metadata_chunk_size=2,
    )
    obs_idx = {r.cell_idx for r in sdata.obs.select('cell_idx').collect()}
    lay_idx = {r.cell_idx for r in sdata.layers.select('cell_idx').collect()}
    assert lay_idx <= obs_idx
    assert obs_idx == {0, 1, 2}
    assert sdata.layers.count() == 3
    assert {(r.cell_idx, r.gene_idx) for r in sdata.layers.collect()} == {
        (0, 0), (1, 1), (2, 2),
    }


def test_ingest_layers_default_off_no_table(
    dummy_h5ad_layers_pair, spark_collect, tmp_path,
):
    h5dir = tmp_path / 'h5ads'
    h5dir.mkdir()
    os.symlink(dummy_h5ad_layers_pair[0], h5dir / 'a.h5ad')
    tables = str(tmp_path / 'tables')
    ingest.run(
        spark_collect, path=str(h5dir), table_base=tables, join_char='/',
        mode='delta', from_raw=False, force_partitioning=2,
        create_if_not_exists=True,
    )
    assert not os.path.exists(os.path.join(tables, 'layers'))


def test_ingest_layers_replace_where_keeps_other(
    dummy_h5ad_layers_pair, spark_collect, tmp_path,
):
    h5dir = tmp_path / 'h5ads'
    h5dir.mkdir()
    a = str(h5dir / 'a.h5ad')
    b = str(h5dir / 'b.h5ad')
    os.symlink(dummy_h5ad_layers_pair[0], a)
    os.symlink(dummy_h5ad_layers_pair[1], b)
    tables = str(tmp_path / 'tables')
    kw = dict(
        spark=spark_collect, path=str(h5dir), table_base=tables, join_char='/',
        mode='delta', from_raw=False, force_partitioning=2,
        create_if_not_exists=True, layer_keys=['counts'],
    )
    ingest.run(**kw)
    lay = spark_collect.read.format('delta').load(tables + '/layers')
    b_n = lay.filter(F.col('expression') >= 10.0).count()
    assert b_n == 5
    ingest.run(**kw, force=a)
    lay2 = spark_collect.read.format('delta').load(tables + '/layers')
    assert lay2.filter(F.col('expression') >= 10.0).count() == b_n
    assert lay2.filter(F.col('expression') < 10.0).count() == 3
    assert lay2.count() == 8
