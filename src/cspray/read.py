from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window
import pyspark
from typing import Iterator,Tuple,Optional,Union,List
import h5py
import numpy as np
from scipy import sparse
import pandas as pd
import copy
import pyarrow as pa
import logging
import os


expstruct_wfile_intfn = T.StructType([
    T.StructField("fp_int", T.IntegerType(), False),
    T.StructField("row_idx", T.LongType(), False),
    T.StructField("col_idx", T.LongType(), False),
    T.StructField("expression", T.FloatType(), False),
])

pa_int_schema = pa.schema([
    ('fp_int',pa.int32()),
    ('row_idx',pa.int64()),
    ('col_idx',pa.int64()),
    ('expression',pa.float32())
])

pa_gene_schema = pa.schema([
    ('fp_int',pa.int32()),
    ('gene_idx',pa.int64()),
    ('gene_id',pa.string()),
    ('gene_name',pa.string())
])
genestruct = T.StructType([
    T.StructField("fp_int", T.IntegerType(), False),
    T.StructField("gene_idx", T.LongType(), False),
    T.StructField("gene_id", T.StringType(), False),
    T.StructField("gene_name", T.StringType(), False),
])

pa_cell_schema = pa.schema([
    ('fp_int',pa.int32()),
    ('cell_idx',pa.int64()),
    ('cell_barcode',pa.string()),
])
cellstruct = T.StructType([
    T.StructField("fp_int", T.IntegerType(), False),
    T.StructField("cell_idx", T.LongType(), False),
    T.StructField("cell_barcode", T.StringType(), False),
])


def _gene_pa_schema(include_meta: bool = False):
    """Arrow schema for the var (gene) mapper, optionally with a JSON metadata field."""
    fields = [
        ('fp_int', pa.int32()),
        ('gene_idx', pa.int64()),
        ('gene_id', pa.string()),
        ('gene_name', pa.string()),
    ]
    if include_meta:
        fields.append(('var_json', pa.string()))
    return pa.schema(fields)


def _gene_spark_schema(include_meta: bool = False):
    """Spark schema for the var (gene) mapper, optionally with a JSON metadata field."""
    fields = [
        T.StructField("fp_int", T.IntegerType(), False),
        T.StructField("gene_idx", T.LongType(), False),
        T.StructField("gene_id", T.StringType(), False),
        T.StructField("gene_name", T.StringType(), False),
    ]
    if include_meta:
        fields.append(T.StructField("var_json", T.StringType(), True))
    return T.StructType(fields)


def _cell_pa_schema(include_meta: bool = False):
    """Arrow schema for the obs (cell) mapper, optionally with a JSON metadata field."""
    fields = [
        ('fp_int', pa.int32()),
        ('cell_idx', pa.int64()),
        ('cell_barcode', pa.string()),
    ]
    if include_meta:
        fields.append(('obs_json', pa.string()))
    return pa.schema(fields)


def _cell_spark_schema(include_meta: bool = False):
    """Spark schema for the obs (cell) mapper, optionally with a JSON metadata field."""
    fields = [
        T.StructField("fp_int", T.IntegerType(), False),
        T.StructField("cell_idx", T.LongType(), False),
        T.StructField("cell_barcode", T.StringType(), False),
    ]
    if include_meta:
        fields.append(T.StructField("obs_json", T.StringType(), True))
    return T.StructType(fields)


def _resolve_wanted_keys(index_key, metadata_columns, always_keep=None):
    """Resolve which h5ad group columns to extract for a given metadata request.

    Parameters
    ----------
    index_key : str
        The group's `_index` column (cell barcode / gene id), always required.
    metadata_columns : None | 'all' | list[str]
        None  -> only the index (+ always_keep): today's behaviour, no metadata.
        'all' -> every column in the group (returns None to signal "all").
        list  -> the index (+ always_keep) plus the requested columns.
    always_keep : list[str], optional
        Extra columns that must be read regardless (e.g. the gene name column).

    Returns
    -------
    list[str] | None
        Ordered, de-duplicated list of keys to read, or None to read all.
    """
    if metadata_columns == 'all':
        return None
    wanted = [index_key]
    if always_keep:
        wanted += [c for c in always_keep if c is not None]
    if metadata_columns is not None:
        wanted += list(metadata_columns)
    # de-duplicate while preserving order
    return list(dict.fromkeys(wanted))


def _rows_to_json(df: pd.DataFrame, double_precision: int = 15):
    """Serialize each row of a DataFrame to a JSON string (one string per row).

    Uses pandas' JSON writer so categoricals, NaN -> null and numpy scalar
    types are handled correctly. `double_precision=15` avoids silently
    truncating float64 values. Columns are expected to be 1-D and aligned to
    the frame length.
    """
    n = len(df)
    if df.shape[1] == 0:
        return ['{}'] * n
    # pandas' to_json serializes category dtype as its values (not codes) and
    # maps NaN -> null, so we avoid an explicit astype(object)/copy here: on wide
    # heavily-categorical obs that copy+expansion is the dominant memory cost.
    json_lines = df.to_json(orient='records', lines=True, double_precision=double_precision)
    if json_lines == '':
        return ['{}'] * n
    parts = json_lines.split('\n')
    # some pandas versions emit a trailing newline
    if len(parts) == n + 1 and parts[-1] == '':
        parts = parts[:-1]
    return parts



def default_read_fn(spark, name: str):
    return spark.table(name)

def path_read_fn(spark, name: str):
    return spark.read.format("delta").load(name)

DEFAULT_READERS = {
    'databricks':default_read_fn,
    'delta':path_read_fn
}



def _index_n_rows(group):
    """Number of rows in an h5ad obs/var group, from its index element.

    The `_index` attribute names the element holding the axis index. Usually
    that's a flat dataset (string array) whose length is the row count. But when
    the index is a categorical-encoded column it's stored as a *group* (with
    `codes`/`categories` datasets and no `.shape`), so we fall back to the length
    of the `codes` array, which has one entry per row.
    """
    idx = group[group.attrs['_index']]
    if isinstance(idx, h5py.Dataset):
        return int(idx.shape[0])
    if isinstance(idx, h5py.Group) and 'codes' in idx:
        return int(idx['codes'].shape[0])
    raise ValueError(
        f"Unexpected index encoding for group {group.name!r}: {idx}"
    )

@F.udf(returnType=T.LongType())
def udf_get_n_obs(path):
    """Number of cells (obs rows). Reads only the index shape, no data."""
    file = h5py.File(path, 'r')
    group = file['obs']
    return _index_n_rows(group)

def make_n_var_udf(from_raw: bool, fallback_default: bool):
    """Factory for a UDF returning the number of genes (var rows).

    The var group depends on the raw/default selection, so the flags are baked
    into the closure. Returns -1 when raw is required but missing and no fallback
    is allowed (matching the mapper's error condition).
    """
    @F.udf(returnType=T.LongType())
    def _udf_get_n_var(path):
        file = h5py.File(path, 'r')
        if from_raw:
            if 'raw' in file:
                group = file['raw']['var']
            elif fallback_default:
                group = file['var']
            else:
                return -1
        else:
            group = file['var']
        return _index_n_rows(group)
    return _udf_get_n_var

def _explode_row_ranges(sdf, count_col: str, chunk_size: Optional[int], force_partitioning: Optional[int]):
    """Explode a per-file row count into (start_idx, end_idx) chunk ranges.

    Mirrors the expression-chunking pattern but on the row axis (cells/genes).
    end_idx is exclusive. When chunk_size is falsy a single whole-file range is
    produced (start_idx=0, end_idx=count). Optionally repartitions the exploded
    ranges so chunks of large files parallelize across tasks.
    """
    if chunk_size:
        sdf = sdf.withColumn('starts', F.sequence(F.lit(0), F.col(count_col) - 1, F.lit(chunk_size)))
        sdf = sdf.withColumn('start_idx', F.explode('starts')).drop('starts')
        sdf = sdf.withColumn('end_idx', F.least(F.col(count_col), F.col('start_idx') + F.lit(chunk_size)))
    else:
        sdf = sdf.withColumn('start_idx', F.lit(0)).withColumn('end_idx', F.col(count_col))
    if force_partitioning:
        sdf = sdf.withColumn('id', F.monotonically_increasing_id()).repartition(force_partitioning)
    return sdf

def _explode_nnz_ranges(sdf, count_col: str, chunk_size: int, force_partitioning: Optional[int]):
    """Explode per-file nnz into inclusive (start_idx, end_idx) CSR data ranges.

    Valid data indices are ``0 .. nnz-1``. Spark ``sequence`` is inclusive of
    stop, so stop must be ``nnz - 1``: ``sequence(0, nnz, chunk_size)`` emits a
    final chunk with ``start_idx == nnz`` whenever ``nnz % chunk_size == 0``,
    and ``get_csr_submatrix_from_raw`` then raises IndexError.

    Files with ``nnz == 0`` are dropped (no chunks) rather than sequencing to
    ``-1``.
    """
    sdf = sdf.filter(F.col(count_col) > 0)
    sdf = sdf.withColumn(
        'starts',
        F.sequence(F.lit(0), F.col(count_col) - 1, F.lit(chunk_size)),
    )
    sdf = sdf.withColumn('start_idx', F.explode('starts')).drop('starts')
    sdf = sdf.withColumn(
        'end_idx',
        F.least(F.col(count_col) - 1, F.col('start_idx') + F.lit(chunk_size) - 1),
    )
    if force_partitioning:
        sdf = sdf.withColumn('id', F.monotonically_increasing_id()).repartition(force_partitioning)
    return sdf

def coo_subarr_to_arrmap(coo_chunk):
    arr_out = [{
        'row_idx': int(coo_chunk.row[i]),
        'col_idx':int(coo_chunk.col[i]),
        'expression':float(coo_chunk.data[i])} 
        for i in range(coo_chunk.nnz)]
    return arr_out

def coo_subarr_to_arrmap_int(coo_chunk):
    arr_out = [{
        'row_idx': int(coo_chunk.row[i]),
        'col_idx':int(coo_chunk.col[i]),
        'expression':int(coo_chunk.data[i])} 
        for i in range(coo_chunk.nnz)]
    return arr_out

def get_csr_submatrix_from_raw(
    data:np.ndarray,
    indices:np.ndarray,
    indptr:np.ndarray,
    start_idx:int,
    end_idx:int,
    backed:Optional[bool]=True,
    tocoo:Optional[bool]=True,
    ):
    """ get a submatrix from a csr matrix
    parameters
    -------
    data: array of values, can be backed on disk (e.g h5file)
    indices: array of indices, can be backed on disk (e.g h5file)
    indptr: array of indices, can be backed on disk (e.g h5file)
    start_idx: int, start index of submatrix (within data)
    end_idx: int, end index of submatrix (within data)
    backed: bool, whether to use a backed array
    tocoo: bool, whether to return a coo matrix

    notes
    -----

    start and end indices are inclusive
    could parallelize over threads 
    """
    
    if backed:
        indptr = indptr[:] # need entire row for np operations (also is smallest data piece )

    # first row_pointer less than start_idx
    rowstart = np.argmin(indptr<=start_idx)-1

    # one prior to the first value greater than end_idx
    # this can be apointer to value equal to end_idx
    rowend = np.argmax(indptr>end_idx)-1
    if rowend==-1:
        # means did not find end_idx (ie no number that big)
        # WARN...?
        rowend = len(indptr)-2 # largest row index (recall last is just nnz number)
        end_idx = indptr[-1]-1

    # make a modifiable copy of row pointers
    # must correct for submatrix
    myrows = copy.deepcopy(indptr[rowstart:rowend+1])
    myrows[0] = start_idx
    myrows -= start_idx
    myrows = np.concatenate((myrows, np.array([end_idx-start_idx+1])))
    
    mm = sparse.csr_matrix( (
        data[start_idx:end_idx+1],
        indices[start_idx:end_idx+1],
        myrows 
        ) 
    )
    if tocoo:
        mm = mm.tocoo()
        mm = sparse.coo_array((
            mm.data,
            (mm.row+rowstart,mm.col)
        ))
    return mm

def mapinarrow_process_float_expression_h5ad(itr: Iterator, from_raw:bool=True, fallback_default:bool=False):
    """
    Processes batches of file paths and indices to extract expression data from h5ad files as Arrow RecordBatches.

    Parameters
    ----------
    itr : Iterator
        Iterator over batches containing file paths and index ranges.
    from_raw : bool, optional
        If True, attempts to read from the 'raw' group in the h5ad file.
    fallback_default : bool, optional
        If True and 'raw' group is missing, falls back to the default group.

    Yields
    ------
    pa.RecordBatch
        Arrow RecordBatch containing fp_int, row_idx, col_idx, and expression for each entry in the chunk.
    """
    for batch in itr:
        d = batch.to_pydict()
        for file_path,fp_int,start_idx,end_idx in zip(d['file_path'], d['fp_int'], d['start_idx'], d['end_idx']):
            file = h5py.File(file_path, 'r')
            coo_chunk = None
            if from_raw:       
                if 'raw' in file.keys():
                    coo_chunk = get_csr_submatrix_from_raw(
                        file['raw']['X']['data'],
                        file['raw']['X']['indices'],
                        file['raw']['X']['indptr'],
                        start_idx,
                        end_idx,
                        backed=True,
                        tocoo=True
                    ) 
                else: 
                    if fallback_default:
                        coo_chunk = get_csr_submatrix_from_raw(
                            file['X']['data'],
                            file['X']['indices'],
                            file['X']['indptr'],
                            start_idx,
                            end_idx,
                            backed=True,
                            tocoo=True
                        )  
            else:
                coo_chunk = get_csr_submatrix_from_raw(
                    file['X']['data'],
                    file['X']['indices'],
                    file['X']['indptr'],
                    start_idx,
                    end_idx,
                    backed=True,
                    tocoo=True
                )  
            yield pa.RecordBatch.from_pydict({
                'fp_int': [fp_int]*coo_chunk.nnz,
                'row_idx': coo_chunk.row,
                'col_idx': coo_chunk.col,
                'expression': coo_chunk.data
            }, schema=pa_int_schema)

def process_type(v, start : int = 0, end : Optional[int] = None):
    """
    Processes an H5AD dataset or array-like object, returning its contents as a NumPy array or string array.

    Only the row range ``[start:end)`` is read from the (possibly disk-backed)
    dataset, so callers can stream large columns in slices without materializing
    the whole thing.

    Parameters
    ----------
    v : h5py.Dataset or array-like
        The dataset or array to process.
    start : int, optional
        Inclusive start row of the slice to read. Defaults to 0.
    end : int, optional
        Exclusive end row of the slice to read. Defaults to None (read to the end).

    Returns
    -------
    np.ndarray or np.chararray
        The processed slice, either as a string array (if dtype is 'S' or 'O') or as a regular NumPy array.
    """
    sl = slice(start, end)
    if v.dtype.kind in ['S','O']:
        return v.asstr()[sl]
    else:
        return v[sl]
    
def _read_categorical_slice(group, start : int = 0, end : Optional[int] = None):
    """Decode a categorical-encoded h5ad element for the row range ``[start:end)``.

    An h5ad categorical is a group of ``codes`` (one int per row, -1 == missing)
    and ``categories`` (the distinct values). The naive decode reads the *entire*
    categories array per chunk, so per-chunk memory scales with the column's
    cardinality rather than the slice size — catastrophic for high-cardinality
    columns (e.g. a categorical index whose categories are all n_obs barcodes).

    Instead we slice the codes, then read only the categories actually referenced
    by that slice (a targeted h5py fancy read), and renumber the codes to index
    the reduced category list. The result is identical to the full decode but the
    categories read is bounded by the number of distinct values in the slice
    (<= chunk size), keeping per-chunk memory proportional to the chunk.
    """
    codes = process_type(group['codes'], start=start, end=end)
    codes = np.asarray(codes)
    mask = codes >= 0
    used = np.unique(codes[mask])  # sorted, unique, ascending -> valid h5py fancy index

    cats_ds = group['categories']
    if used.size == 0:
        cats = np.empty(0, dtype=object)
    elif cats_ds.dtype.kind in ('S', 'O'):
        cats = cats_ds.asstr()[used]
    else:
        cats = cats_ds[used]

    local = np.full(codes.shape, -1, dtype=np.int64)
    local[mask] = np.searchsorted(used, codes[mask])
    return pd.Series(pd.Categorical.from_codes(local, cats))

def h5_group_pdf_to_dict(group, keys : Optional[List[str]] = None, start : int = 0, end : Optional[int] = None):
    """
    Converts an H5AD group to a dictionary of arrays or Series. Useful for dataframe type extraction.

    Parameters
    ----------
    group : h5py.Group
        The HDF5(h5ad) group to convert.
    keys : list[str], optional
        If provided, only these keys are read (column pushdown). Keys not present
        in the group are skipped. Defaults to all keys in the group.
    start : int, optional
        Inclusive start row of the slice to read for each column. Defaults to 0.
    end : int, optional
        Exclusive end row of the slice to read for each column. Defaults to None
        (read to the end). For categoricals both the codes and the referenced
        categories are sliced, so per-chunk memory scales with the slice rather
        than the column's cardinality (see :func:`_read_categorical_slice`).

    Returns
    -------
    dict
        Dictionary mapping keys to arrays or pandas Series.
    """
    data_dict = {}

    if keys is None:
        keys = list(group.keys())

    for key in keys:
        if key not in group:
            continue
        try:
            data_dict[key] = process_type(group[key], start=start, end=end)
        except:
            try:
                data_dict[key] = _read_categorical_slice(group[key], start=start, end=end)
            except Exception as e:
                logging.warn(f"key: {key}, does not behave according to expected rules. Error: {e}")
    return data_dict


def mapinarrow_var_from_h5ad(itr: Iterator, gene_name_column:Optional[str]=None, from_raw:bool=True, fallback_default:bool=False, metadata_columns:Optional[Union[str,List[str]]]=None):
    """
    Extracts gene metadata from h5ad files as Arrow RecordBatches.

    Parameters
    ----------
    itr : Iterator
        Iterator over batches containing file paths and file integer identifiers.
    gene_name_column : str, optional
        Name of the column to use for gene names. If None, only gene IDs are extracted.
    from_raw : bool, optional
        If True, attempts to read from the 'raw' group in the h5ad file.
    fallback_default : bool, optional
        If True and 'raw' group is missing, falls back to the default group.
    metadata_columns : 'all' or list[str], optional
        If provided, the remaining var columns are serialized per-gene into a
        JSON string field (`var_json`). 'all' captures every column; a list
        captures the named columns (missing ones are simply skipped per file).
        If None (default), no metadata is captured (original behaviour).

    Notes
    -----
    Each input row carries a (start_idx, end_idx) gene range; only that slice of
    the var group is read, and gene_idx is emitted as a global index
    (start_idx + local offset) so it stays aligned with the expression matrix.

    Yields
    ------
    pa.RecordBatch
        Arrow RecordBatch containing fp_int, gene_idx, gene_id, gene_name, and
        (when metadata_columns is set) a var_json string per gene.
    """
    include_meta = metadata_columns is not None
    for batch in itr:
        d = batch.to_pydict()
        for file_path,fp_int,start_idx,end_idx in zip(d['file_path'], d['fp_int'], d['start_idx'], d['end_idx']):
            file = h5py.File(file_path, 'r')

            # choose the var group (raw vs default)
            if from_raw:
                if 'raw' in file:
                    group = file['raw']['var']
                elif fallback_default:
                    group = file['var']
                else:
                    raise Exception("No raw data found in h5ad file. Please set fallback_default=True to use the default data instead. Or ensure your h5ad files all have raw if using raw")
            else:
                group = file['var']

            index_key = group.attrs['_index']

            wanted = _resolve_wanted_keys(index_key, metadata_columns, always_keep=[gene_name_column])
            tmp_dict = h5_group_pdf_to_dict(group, keys=wanted, start=start_idx, end=end_idx)
            tmp_df = pd.DataFrame(tmp_dict)

            n = len(tmp_df)
            ensembl_ids = tmp_df[index_key].values
            if gene_name_column is not None:
                gene_names = tmp_df[gene_name_column].values
            else:
                gene_names = ensembl_ids
            logging.info(tmp_df.head())

            record = {
                'fp_int': [fp_int]*n,
                'gene_idx': np.arange(start_idx, start_idx + n),
                'gene_id': ensembl_ids,
                'gene_name': gene_names,
            }
            if include_meta:
                meta_df = tmp_df.drop(columns=[index_key])
                record['var_json'] = _rows_to_json(meta_df)

            yield pa.RecordBatch.from_pydict(record, schema=_gene_pa_schema(include_meta))

_H5AD_LISTING_SCHEMA = T.StructType([
    T.StructField('file_path', T.StringType(), False),
    T.StructField('source_length', T.LongType(), False),
    T.StructField('source_modified', T.DoubleType(), False),
])

def _h5ad_listing_row(file_path: str) -> dict:
    """One listing row from os.stat. Signature comes from the filesystem, not h5py."""
    st = os.stat(file_path)
    return {
        'file_path': file_path,
        'source_length': int(st.st_size),
        'source_modified': float(st.st_mtime),
    }

def _list_h5ad_dir(directory: str) -> List[dict]:
    """h5ad files in a directory via scandir (size + mtime in the same pass)."""
    rows = []
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith('.h5ad'):
                st = entry.stat()
                rows.append({
                    'file_path': entry.path,
                    'source_length': int(st.st_size),
                    'source_modified': float(st.st_mtime),
                })
    return rows

def construct_h5ad_path_df(
    path:Optional[Union[List,str]]=None, 
    df:Optional[pyspark.sql.DataFrame]=None, 
    spark:Optional[pyspark.sql.session.SparkSession]=None,
    ):
    """
    Constructs a Spark DataFrame of h5ad file paths for downstream processing.

    Parameters
    ----------
    path : str or list of str, optional
        Directory containing h5ad files, a single h5ad file path (could be globbed with *), or a list of h5ad file paths.
    df : pyspark.sql.DataFrame, optional
        Existing DataFrame containing file paths. If provided, 'path' must be None.
        Passed through unchanged so a caller can inject their own listing.
    spark : SparkSession, optional
        Spark session used to create DataFrame from file paths.

    Returns
    -------
    pyspark.sql.DataFrame
        When built from ``path``: ``file_path``, ``source_length`` (bytes),
        ``source_modified`` (unix mtime). When ``df`` is passed, that frame
        is returned as-is.
    """
    if path is not None:
        if df is not None:
            raise ValueError("provide only path or df, not both")
        if isinstance(path, str):
            if path.endswith('.h5ad'):
                rows = [_h5ad_listing_row(path)]
            else:
                rows = _list_h5ad_dir(path)
        elif isinstance(path, list):
            rows = [_h5ad_listing_row(p) for p in path]
        else:
            raise ValueError("path must be a string or a list of strings")
        return spark.createDataFrame(
            [(r['file_path'], r['source_length'], r['source_modified']) for r in rows],
            schema=_H5AD_LISTING_SCHEMA,
        )
    return df

def ensure_fp_int(df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
    """Add fp_int = hash(file_path) unless the listing already carries it.

    Not used by from_h5ads / assign_fp_int (those number 0, 1, …). Kept for
    callers that still want a path hash.
    """
    if 'fp_int' not in df.columns:
        df = df.withColumn('fp_int', F.hash('file_path'))
    return df

def assign_fp_int(
    listing: pyspark.sql.DataFrame,
    existing_sam: Optional[pyspark.sql.DataFrame] = None,
) -> pyspark.sql.DataFrame:
    """Put ``fp_int`` on the listing.

    * Listing already has ``fp_int`` → leave it (caller-injected).
    * ``existing_sam is None`` or empty → ``0, 1, …`` in path order.
    * Otherwise look up ``file_path`` in ``existing_sam``. Hits keep their id;
      new paths get ``max(fp_int)+1`` upward, sorted by path. Never renumber.

    The file list is small; ``max`` is one collect. New ids are a window over
    unseen paths only.
    """
    if 'fp_int' in listing.columns:
        return listing
    if existing_sam is None:
        existing_sam = listing.sparkSession.createDataFrame(
            [], 'file_path string, fp_int int'
        )

    known = (
        existing_sam
        .select('file_path', F.col('fp_int').cast('int').alias('fp_int'))
        .dropDuplicates(['file_path'])
    )
    max_id = known.agg(F.max('fp_int')).collect()[0][0]
    next_id = 0 if max_id is None else int(max_id) + 1

    attached = listing.join(F.broadcast(known), on='file_path', how='left')
    is_new = F.col('fp_int').isNull()
    kept = attached.filter(~is_new)
    unseen = attached.filter(is_new).drop('fp_int').select('file_path').distinct()
    w = Window.partitionBy(F.lit(0)).orderBy('file_path')
    minted = unseen.withColumn(
        'fp_int',
        (F.row_number().over(w) - F.lit(1) + F.lit(next_id)).cast('int'),
    )
    newly = attached.filter(is_new).drop('fp_int').join(minted, on='file_path', how='inner')
    return kept.unionByName(newly)

def _file_identity_df(df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
    """Skinny (file_path, fp_int) used by the readers. Drops listing extras."""
    return assign_fp_int(df).select('file_path', 'fp_int').distinct()

_INSPECT_SCHEMA = T.StructType([
    T.StructField('file_path', T.StringType(), False),
    T.StructField('has_raw', T.BooleanType(), False),
    T.StructField('main_csr', T.BooleanType(), False),
    T.StructField('raw_csr', T.BooleanType(), False),
    T.StructField('fallback_ok', T.BooleanType(), False),
    T.StructField('maxsize_main', T.LongType(), False),
    T.StructField('maxsize_raw', T.LongType(), False),
    T.StructField('dtype_main', T.StringType(), True),
    T.StructField('dtype_raw', T.StringType(), True),
    T.StructField('obsm_keys', T.ArrayType(T.StringType()), False),
])

def _csr_nnz_and_dtype(group):
    """nnz and numpy dtype string for a CSR X group; (0, None) if not CSR-shaped."""
    try:
        data = group['data']
        return int(data.shape[0]), str(data.dtype)
    except Exception:
        return 0, None

def _inspect_one(file_path: str) -> dict:
    """Open one h5ad once: format flags, nnz, dtype, obsm key names."""
    with h5py.File(file_path, 'r') as f:
        has_x = 'X' in f
        main_csr = bool(
            has_x and f['X'].attrs.get('encoding-type') == 'csr_matrix'
        )
        has_raw = 'raw' in f
        raw_csr = bool(
            has_raw and f['raw']['X'].attrs.get('encoding-type') == 'csr_matrix'
        )
        fallback_ok = raw_csr or ((not has_raw) and main_csr)
        maxsize_main, dtype_main = _csr_nnz_and_dtype(f['X']) if has_x else (0, None)
        maxsize_raw, dtype_raw = (
            _csr_nnz_and_dtype(f['raw']['X']) if has_raw else (0, None)
        )
        obsm_keys = [str(k) for k in f['obsm'].keys()] if 'obsm' in f else []
    return {
        'file_path': file_path,
        'has_raw': has_raw,
        'main_csr': main_csr,
        'raw_csr': raw_csr,
        'fallback_ok': fallback_ok,
        'maxsize_main': maxsize_main,
        'maxsize_raw': maxsize_raw,
        'dtype_main': dtype_main,
        'dtype_raw': dtype_raw,
        'obsm_keys': obsm_keys,
    }

def _empty_inspect_pdf():
    return pd.DataFrame({
        'file_path': pd.Series(dtype='object'),
        'has_raw': pd.Series(dtype='bool'),
        'main_csr': pd.Series(dtype='bool'),
        'raw_csr': pd.Series(dtype='bool'),
        'fallback_ok': pd.Series(dtype='bool'),
        'maxsize_main': pd.Series(dtype='int64'),
        'maxsize_raw': pd.Series(dtype='int64'),
        'dtype_main': pd.Series(dtype='object'),
        'dtype_raw': pd.Series(dtype='object'),
        'obsm_keys': pd.Series(dtype='object'),
    })

def _inspect_h5ad_partition(pdf_iter):
    cols = [f.name for f in _INSPECT_SCHEMA]
    for pdf in pdf_iter:
        records = [_inspect_one(p) for p in pdf['file_path'].tolist()]
        yield pd.DataFrame.from_records(records, columns=cols) if records else _empty_inspect_pdf()

def inspect_h5ads(
    df: pyspark.sql.DataFrame,
    spark: pyspark.sql.session.SparkSession,
    force_partitioning: Optional[int] = None,
) -> pyspark.sql.DataFrame:
    """Distributed per-file h5ad inspect. One open per path, not on the driver.

    Returns format flags, main/raw nnz and dtypes, and obsm key names.
    Repartitions first so a pandas-created listing is not a single fat task.
    """
    n = force_partitioning or spark.sparkContext.defaultParallelism
    return (
        df.select('file_path')
        .distinct()
        .repartition(n)
        .mapInPandas(_inspect_h5ad_partition, schema=_INSPECT_SCHEMA)
    )

def _assert_csr_format(inspected, from_raw: bool, fallback_default: bool) -> None:
    """Same raise/skip rules as the old driver-side format check."""
    if from_raw:
        if fallback_default:
            bad = inspected.filter(~F.col('fallback_ok'))
            prefix = (
                "at least one file has an X in main thats falling back to from raw "
                "without a CSR format (CSC on Roadmap) ;  bad files: "
            )
        else:
            bad = inspected.filter(~(F.col('has_raw') & F.col('raw_csr')))
            prefix = (
                "Not all h5ad files have a raw group with a CSR format (CSC on Roadmap). "
                "Can try fallback_default=False to use the raw data instead on files ; bad files: "
            )
    else:
        bad = inspected.filter(~F.col('main_csr'))
        prefix = (
            "Not all h5ad files have a default X with a CSR format (CSC on Roadmap). "
            "Can try from_raw=True to use the raw data instead on files ; bad files: "
        )
    paths = [r.file_path for r in bad.select('file_path').collect()]
    if paths:
        raise ValueError(prefix + str(paths))

def _with_read_maxsize(inspected, from_raw: bool, fallback_default: bool):
    """Pick nnz/dtype for the matrix this run will actually read."""
    if from_raw:
        if fallback_default:
            return inspected.withColumn(
                'maxsize',
                F.when(F.col('maxsize_raw') == 0, F.col('maxsize_main')).otherwise(F.col('maxsize_raw')),
            ).withColumn(
                'expr_dtype',
                F.when(F.col('maxsize_raw') == 0, F.col('dtype_main')).otherwise(F.col('dtype_raw')),
            )
        return inspected.withColumn('maxsize', F.col('maxsize_raw')).withColumn(
            'expr_dtype', F.col('dtype_raw')
        )
    return inspected.withColumn('maxsize', F.col('maxsize_main')).withColumn(
        'expr_dtype', F.col('dtype_main')
    )

def read_expression_from_h5ads(
    spark:pyspark.sql.session.SparkSession,
    path:Optional[Union[List,str]]=None, 
    df:Optional[pyspark.sql.DataFrame]=None, 
    force_partitioning: Optional[int]=None,
    chunk_size: Optional[int]=30_000_000,
    from_raw:bool=True,
    fallback_default:bool=False
    ):
    """
    Reads expression data from one or more h5ad files into a Spark DataFrame.

    Parameters
    ----------
    spark : SparkSession
        The Spark session to use for DataFrame operations.
    path : str or list of str, optional
        Directory containing h5ad files, a single h5ad file path, or a list of h5ad file paths.
    df : pyspark.sql.DataFrame, optional
        Existing DataFrame containing file paths. If provided, 'path' must be None.
    force_partitioning : int, optional
        If provided, repartitions the DataFrame to the specified number of partitions.
    chunk_size : int, optional
        Number of expression entries to read per chunk from each file.
    from_raw : bool, optional
        If True, reads expression data from the 'raw' group in the h5ad file.
    fallback_default : bool, optional
        If True and 'raw' group is missing, falls back to the default group.

    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame containing expression data with columns: file_path, fp_int, cell_idx, gene_idx, expression.
    """
    df = _file_identity_df(construct_h5ad_path_df(path,df,spark))
    inspected = inspect_h5ads(df, spark, force_partitioning).cache()
    _assert_csr_format(inspected, from_raw, fallback_default)
    sdf = df.join(inspected, on='file_path', how='left')
    sdf = _with_read_maxsize(sdf, from_raw, fallback_default)

    sdf = _explode_nnz_ranges(sdf, 'maxsize', chunk_size, force_partitioning)
    sdf = sdf.select('file_path','fp_int','start_idx','end_idx')\
        .mapInArrow(
            lambda x: mapinarrow_process_float_expression_h5ad(x, from_raw=from_raw, fallback_default=fallback_default),
            schema=expstruct_wfile_intfn
        )

    sdf = sdf.join(
        df,
        how='left',
        on='fp_int'
    )
    sdf = sdf.withColumnRenamed('col_idx', 'gene_idx')
    sdf = sdf.withColumnRenamed('row_idx', 'cell_idx')
    return sdf

def read_var_from_h5ads(
    spark:pyspark.sql.session.SparkSession,
    path:Optional[Union[List,str]]=None, 
    df:Optional[pyspark.sql.DataFrame]=None, 
    gene_name_column:Optional[str]=None,
    from_raw:bool=True,
    fallback_default:bool=False,
    force_partitioning: Optional[int]=None,
    metadata_columns:Optional[Union[str,List[str]]]=None,
    metadata_variant:bool=True,
    metadata_chunk_size:Optional[int]=None,
    ):
    """
    Reads gene metadata from one or more h5ad files into a Spark DataFrame.

    Parameters
    ----------
    spark : SparkSession
        The Spark session to use for DataFrame operations.
    path : str or list of str, optional
        Directory containing h5ad files, a single h5ad file path, or a list of h5ad file paths.
    df : pyspark.sql.DataFrame, optional
        Existing DataFrame containing file paths. If provided, 'path' must be None.
    gene_name_column : str, optional
        Name of the column to use for gene names. If None, only gene IDs are extracted.
    from_raw : bool, optional
        If True, reads gene metadata from the 'raw' group in the h5ad file.
    fallback_default : bool, optional
        If True and 'raw' group is missing, falls back to the default group.
    force_partitioning : int, optional
        If provided, repartitions the exploded gene-range chunks to the specified number of partitions.
    metadata_columns : 'all' or list[str], optional
        If provided, the remaining var columns are captured into a `var_data`
        metadata column (see metadata_variant). None (default) keeps the
        original behaviour of only extracting gene_id / gene_name.
    metadata_variant : bool, optional
        If True (default) the captured metadata is parsed into a VARIANT column
        (`parse_json`, requires Spark 3.5+/DBR 15.3+). If False the metadata is
        left as a JSON string column (portable to OSS Spark). Only relevant when
        metadata_columns is set.
    metadata_chunk_size : int, optional
        Number of genes (var rows) to read per chunk. Bounds per-worker memory
        independent of file size. None (default) reads each file whole.

    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame containing gene metadata with columns: file_path, fp_int,
        gene_idx, gene_id, gene_name, and (when metadata_columns is set) var_data.
    """
    df = _file_identity_df(construct_h5ad_path_df(path,df,spark))

    # explode each file into (start_idx, end_idx) gene ranges (whole-file when chunk size unset)
    ranged = df.withColumn('n_var', make_n_var_udf(from_raw, fallback_default)(F.col('file_path')))
    ranged = _explode_row_ranges(ranged, 'n_var', metadata_chunk_size, force_partitioning)

    include_meta = metadata_columns is not None
    sdf = ranged.select('file_path','fp_int','start_idx','end_idx')\
        .mapInArrow(
            lambda x: mapinarrow_var_from_h5ad(x, gene_name_column=gene_name_column, from_raw=from_raw, fallback_default=fallback_default, metadata_columns=metadata_columns),
            schema=_gene_spark_schema(include_meta)
        )

    sdf = sdf.join(
        df,
        how='left',
        on='fp_int'
    )
    if include_meta:
        if metadata_variant:
            sdf = sdf.withColumn('var_data', F.expr('parse_json(var_json)')).drop('var_json')
        else:
            sdf = sdf.withColumnRenamed('var_json', 'var_data')
    return sdf

def mapinarrow_obs_from_h5ad(itr: Iterator, metadata_columns:Optional[Union[str,List[str]]]=None):
    """
    Extracts cell metadata from h5ad files as Arrow RecordBatches.

    Parameters
    ----------
    itr : Iterator
        Iterator over batches containing file paths and file integer identifiers.
    metadata_columns : 'all' or list[str], optional
        If provided, the remaining obs columns are serialized per-cell into a
        JSON string field (`obs_json`). 'all' captures every column; a list
        captures the named columns (missing ones are simply skipped per file).
        If None (default), no metadata is captured (original behaviour).

    Notes
    -----
    Each input row carries a (start_idx, end_idx) cell range; only that slice of
    the obs group is read, and cell_idx is emitted as a global index
    (start_idx + local offset) so it stays aligned with the expression matrix.

    Yields
    ------
    pa.RecordBatch
        Arrow RecordBatch containing fp_int, cell_idx, cell_barcode, and
        (when metadata_columns is set) an obs_json string per cell.
    """
    include_meta = metadata_columns is not None
    for batch in itr:
        d = batch.to_pydict()
        for file_path,fp_int,start_idx,end_idx in zip(d['file_path'], d['fp_int'], d['start_idx'], d['end_idx']):
            file = h5py.File(file_path, 'r')

            index_key = file['obs'].attrs['_index']

            wanted = _resolve_wanted_keys(index_key, metadata_columns)
            tmp_dict = h5_group_pdf_to_dict(file['obs'], keys=wanted, start=start_idx, end=end_idx)
            tmp_df = pd.DataFrame(tmp_dict)

            n = len(tmp_df)
            logging.info(tmp_df.head())

            record = {
                'fp_int': [fp_int]*n,
                'cell_idx': np.arange(start_idx, start_idx + n),
                'cell_barcode': tmp_df[index_key].values,
            }
            if include_meta:
                meta_df = tmp_df.drop(columns=[index_key])
                record['obs_json'] = _rows_to_json(meta_df)

            yield pa.RecordBatch.from_pydict(record, schema=_cell_pa_schema(include_meta))

def read_obs_from_h5ads(
    spark:pyspark.sql.session.SparkSession,
    path:Optional[Union[List,str]]=None, 
    df:Optional[pyspark.sql.DataFrame]=None, 
    from_raw:bool=True,
    fallback_default:bool=False,
    force_partitioning: Optional[int]=None,
    metadata_columns:Optional[Union[str,List[str]]]=None,
    metadata_variant:bool=True,
    metadata_chunk_size:Optional[int]=None,
    ):
    """
    Reads cell metadata from one or more h5ad files into a Spark DataFrame.

    Parameters
    ----------
    spark : SparkSession
        The Spark session to use for DataFrame operations.
    path : str or list of str, optional
        Directory containing h5ad files, a single h5ad file path, or a list of h5ad file paths.
    df : pyspark.sql.DataFrame, optional
        Existing DataFrame containing file paths. If provided, 'path' must be None.
    from_raw : bool, optional
        If True, reads gene metadata from the 'raw' group in the h5ad file.
    fallback_default : bool, optional
        If True and 'raw' group is missing, falls back to the default group.
    force_partitioning : int, optional
        If provided, repartitions the exploded cell-range chunks to the specified number of partitions.
    metadata_columns : 'all' or list[str], optional
        If provided, the remaining obs columns are captured into an `obs_data`
        metadata column (see metadata_variant). None (default) keeps the
        original behaviour of only extracting the cell barcode.
    metadata_variant : bool, optional
        If True (default) the captured metadata is parsed into a VARIANT column
        (`parse_json`, requires Spark 3.5+/DBR 15.3+). If False the metadata is
        left as a JSON string column (portable to OSS Spark). Only relevant when
        metadata_columns is set.
    metadata_chunk_size : int, optional
        Number of cells (obs rows) to read per chunk. Bounds per-worker memory
        independent of file size. None (default) reads each file whole.

    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame containing cell metadata with columns: file_path, fp_int,
        cell_idx, cell_barcode, and (when metadata_columns is set) obs_data.
    """
    df = _file_identity_df(construct_h5ad_path_df(path,df,spark))

    # explode each file into (start_idx, end_idx) cell ranges (whole-file when chunk size unset)
    ranged = df.withColumn('n_obs', udf_get_n_obs(F.col('file_path')))
    ranged = _explode_row_ranges(ranged, 'n_obs', metadata_chunk_size, force_partitioning)

    include_meta = metadata_columns is not None
    sdf = ranged.select('file_path','fp_int','start_idx','end_idx')\
        .mapInArrow(
            lambda x: mapinarrow_obs_from_h5ad(x, metadata_columns=metadata_columns),
            schema=_cell_spark_schema(include_meta)
        )

    sdf = sdf.join(
        df,
        how='left',
        on='fp_int'
    )
    if include_meta:
        if metadata_variant:
            sdf = sdf.withColumn('obs_data', F.expr('parse_json(obs_json)')).drop('obs_json')
        else:
            sdf = sdf.withColumnRenamed('obs_json', 'obs_data')
    return sdf


# Dense embeddings only. Square (n_dims == n_obs) is treated as a graph.
# Over this width, 'all' skips and an explicit list errors.
OBSM_MAX_DIMS = 128
OBSM_SOURCE_H5AD = 'h5ad'


def _obsm_pa_schema():
    """Arrow schema for one long ``obsm`` row (mapper output).

    Returns
    -------
    pyarrow.Schema
        ``fp_int`` int32, ``cell_idx`` int64, ``key`` string,
        ``features`` list of float32, ``n_dims`` int32, ``source`` string.
    """
    return pa.schema([
        ('fp_int', pa.int32()),
        ('cell_idx', pa.int64()),
        ('key', pa.string()),
        ('features', pa.list_(pa.float32())),
        ('n_dims', pa.int32()),
        ('source', pa.string()),
    ])


def _obsm_spark_schema():
    """Spark schema matching ``_obsm_pa_schema`` for ``mapInArrow``.

    Returns
    -------
    pyspark.sql.types.StructType
        Same six fields. ``features`` is ``ArrayType(FloatType)`` (Spark
        float = float32).
    """
    return T.StructType([
        T.StructField('fp_int', T.IntegerType(), False),
        T.StructField('cell_idx', T.LongType(), False),
        T.StructField('key', T.StringType(), False),
        T.StructField('features', T.ArrayType(T.FloatType()), False),
        T.StructField('n_dims', T.IntegerType(), False),
        T.StructField('source', T.StringType(), False),
    ])


def _normalize_obsm_keys(obsm_keys):
    """Turn a caller value into ``None``, ``'all'``, or a list of names.

    Parameters
    ----------
    obsm_keys : None or str or list of str
        ``None`` or ``[]`` means do not read (``from_h5ads`` default).
        ``'all'`` means every dense 2-D key that passes the guard.
        A list is an allowlist (verbatim spellings). Any other string is an
        error (a single key must be ``['X_umap']``, not ``'X_umap'``).

    Returns
    -------
    None or str or list of str
        ``None`` if reading is off, ``'all'``, or a new list copy.

    Raises
    ------
    ValueError
        If ``obsm_keys`` is a string other than ``'all'``.
    """
    if obsm_keys is None or obsm_keys == []:
        return None
    if obsm_keys == 'all':
        return 'all'
    if isinstance(obsm_keys, str):
        raise ValueError("obsm_keys must be None, 'all', or a list of key names")
    return list(obsm_keys)


def _obsm_entry_action(obj, n_obs: int, cap: int):
    """Classify one ``/obsm`` member from HDF5 metadata only (no array read).

    Parameters
    ----------
    obj : h5py.Dataset or h5py.Group
        ``file['obsm'][key]``. Groups (CSR, DataFrame encoding) are not dense
        2-D arrays.
    n_obs : int
        Cell count from the file's ``obs`` index. Used for the square-graph
        test (``n_dims == n_obs``) and to reject arrays whose row count is
        not the cell axis.
    cap : int
        Max allowed ``shape[1]``. Wider arrays are ``over_cap``.

    Returns
    -------
    action : {'ok', 'skip', 'square', 'over_cap'}
        ``ok`` — dense 2-D, rows match ``n_obs``, width in ``(0, cap]`` and
        not equal to ``n_obs``.
        ``skip`` — not a 2-D dataset, or ``shape[0] != n_obs``.
        ``square`` — ``shape[1] == n_obs`` (treat as a graph).
        ``over_cap`` — ``shape[1] > cap``.
    n_dims : int or None
        ``shape[1]`` when the object is a 2-D dataset with the right number
        of rows; otherwise ``None``.
    """
    if not isinstance(obj, h5py.Dataset) or getattr(obj, 'ndim', 0) != 2:
        return 'skip', None
    if int(obj.shape[0]) != int(n_obs):
        return 'skip', None
    n_dims = int(obj.shape[1])
    if n_dims == int(n_obs):
        return 'square', n_dims
    if n_dims > cap:
        return 'over_cap', n_dims
    return 'ok', n_dims


def mapinarrow_obsm_from_h5ad(
    itr: Iterator,
    obsm_keys,
    cap: int = OBSM_MAX_DIMS,
):
    """Worker mapper: HDF5 ``/obsm`` slices → long Arrow batches.

    Each input row is one cell range of one file. Surviving keys emit one
    output row per cell in that range. Values are cast to float32. Missing
    keys in a file produce no rows. Guard failures under ``'all'`` are
    skipped; under an explicit list they raise.

    Parameters
    ----------
    itr : iterator of pyarrow.RecordBatch
        Batches with ``file_path``, ``fp_int``, ``start_idx``, ``end_idx``
        (``end_idx`` exclusive), same ranges as the obs reader.
    obsm_keys : {'all'} or list of str
        Already normalized. ``'all'`` walks ``/obsm``; a list is an
        allowlist (absent names are skipped per file).
    cap : int, optional
        Width cap passed to ``_obsm_entry_action``. Default ``OBSM_MAX_DIMS``.

    Yields
    ------
    pyarrow.RecordBatch
        Schema ``_obsm_pa_schema``. ``source`` is always ``'h5ad'``. Empty
        ranges / files with no surviving keys yield nothing.

    Raises
    ------
    ValueError
        Named key exists but is not dense 2-D, looks square, or is over
        ``cap``.
    """
    schema = _obsm_pa_schema()
    allow_all = obsm_keys == 'all'
    requested = None if allow_all else list(obsm_keys)
    for batch in itr:
        d = batch.to_pydict()
        for file_path, fp_int, start_idx, end_idx in zip(
            d['file_path'], d['fp_int'], d['start_idx'], d['end_idx'],
        ):
            with h5py.File(file_path, 'r') as file:
                if 'obsm' not in file or 'obs' not in file:
                    continue
                n_obs = _index_n_rows(file['obs'])
                present = list(file['obsm'].keys())
                keys = present if allow_all else [k for k in requested if k in present]
                fp_ints = []
                cell_idxs = []
                key_out = []
                features = []
                n_dims_out = []
                sources = []
                for key in keys:
                    obj = file['obsm'][key]
                    action, n_dims = _obsm_entry_action(obj, n_obs, cap)
                    if action != 'ok':
                        if allow_all:
                            continue
                        if action == 'square':
                            raise ValueError(
                                f"obsm key {key!r} looks square "
                                f"(n_dims == n_obs == {n_obs}); refusing graphs"
                            )
                        if action == 'over_cap':
                            raise ValueError(
                                f"obsm key {key!r} has n_dims={n_dims} over cap {cap}"
                            )
                        raise ValueError(
                            f"obsm key {key!r} is not a dense 2-D array"
                        )
                    sl = np.asarray(obj[start_idx:end_idx, :], dtype=np.float32)
                    n = sl.shape[0]
                    if n == 0:
                        continue
                    fp_ints.extend([int(fp_int)] * n)
                    cell_idxs.extend(range(int(start_idx), int(start_idx) + n))
                    key_out.extend([str(key)] * n)
                    features.extend(sl.tolist())
                    n_dims_out.extend([int(n_dims)] * n)
                    sources.extend([OBSM_SOURCE_H5AD] * n)
            if not fp_ints:
                continue
            yield pa.RecordBatch.from_pydict(
                {
                    'fp_int': fp_ints,
                    'cell_idx': cell_idxs,
                    'key': key_out,
                    'features': features,
                    'n_dims': n_dims_out,
                    'source': sources,
                },
                schema=schema,
            )


def read_obsm_from_h5ads(
    spark: pyspark.sql.session.SparkSession,
    path: Optional[Union[List, str]] = None,
    df: Optional[pyspark.sql.DataFrame] = None,
    force_partitioning: Optional[int] = None,
    metadata_chunk_size: Optional[int] = None,
    obsm_keys: Optional[Union[str, List[str]]] = 'all',
    cap: int = OBSM_MAX_DIMS,
):
    """Read h5ad ``/obsm`` embeddings into a long Spark DataFrame.

    Independent of ``from_raw`` (``/obsm`` is top-level). This function's
    default is ``obsm_keys='all'`` because the caller already opted in;
    ``SprayData.from_h5ads`` defaults to ``None`` (off) and only calls here
    when keys are set. Chunk ranges match ``read_obs_from_h5ads`` so
    ``cell_idx`` is the same integer as on ``obs``.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
        Session used to build the listing and run ``mapInArrow``.
    path : str or list of str, optional
        Directory of h5ads, one file, or a list of paths. Ignored if ``df``
        is set.
    df : pyspark.sql.DataFrame, optional
        Listing with at least ``file_path`` (and ``fp_int`` when already
        assigned). Provide ``path`` or ``df``, not both.
    force_partitioning : int, optional
        If set, repartition the exploded cell-range chunks to this many
        partitions (small-file tests). ``None`` leaves Spark's default.
    metadata_chunk_size : int, optional
        Cells per HDF5 slice, same knob as obs/var. ``None`` reads each
        file's ``obsm`` in one range (``0 .. n_obs``).
    obsm_keys : {'all'} or list of str, optional
        ``'all'`` (default here) — every dense 2-D key that passes the
        guard. List — verbatim allowlist; missing in one file is skipped;
        present-but-guarded raises. ``None`` / ``[]`` are rejected (use
        ``from_h5ads`` to stay off).
    cap : int, optional
        Max ``n_dims`` (``shape[1]``). Default ``OBSM_MAX_DIMS`` (128).
        Under ``'all'``, wider keys are skipped; under a list, they error.

    Returns
    -------
    pyspark.sql.DataFrame
        Long table, one row per ``(fp_int, cell_idx, key)``:

        - ``fp_int`` int — file id from the listing
        - ``cell_idx`` long — row in that file, aligned with ``obs``
        - ``key`` string — embedding name as stored (``X_umap``, …)
        - ``features`` array<float> — length ``n_dims``, float32 (narrower
          / float64 / ints are cast; NaN/inf kept)
        - ``n_dims`` int — ``len(features)``; may differ by file for the
          same key
        - ``source`` string — always ``'h5ad'`` for this reader

        No ``file_path`` column (join via ``fp_int``). Empty if no key
        survived.

    Raises
    ------
    ValueError
        ``obsm_keys`` is ``None`` or ``[]``, or a string other than
        ``'all'``. Guard failures on a named key raise from the workers.
    """
    keys = _normalize_obsm_keys(obsm_keys)
    if keys is None:
        raise ValueError("read_obsm_from_h5ads requires obsm_keys 'all' or a list")
    ident = _file_identity_df(construct_h5ad_path_df(path, df, spark))
    ranged = ident.withColumn('n_obs', udf_get_n_obs(F.col('file_path')))
    ranged = _explode_row_ranges(
        ranged, 'n_obs', metadata_chunk_size, force_partitioning,
    )
    return ranged.select('file_path', 'fp_int', 'start_idx', 'end_idx').mapInArrow(
        lambda x: mapinarrow_obsm_from_h5ad(x, obsm_keys=keys, cap=cap),
        schema=_obsm_spark_schema(),
    )


def _layers_pa_schema():
    """Arrow schema for one long ``layers`` nnz row (mapper output)."""
    return pa.schema([
        ('fp_int', pa.int32()),
        ('cell_idx', pa.int64()),
        ('gene_idx', pa.int64()),
        ('key', pa.string()),
        ('expression', pa.float32()),
    ])


def _layers_spark_schema():
    """Spark schema matching ``_layers_pa_schema`` for ``mapInArrow``."""
    return T.StructType([
        T.StructField('fp_int', T.IntegerType(), False),
        T.StructField('cell_idx', T.LongType(), False),
        T.StructField('gene_idx', T.LongType(), False),
        T.StructField('key', T.StringType(), False),
        T.StructField('expression', T.FloatType(), False),
    ])


def _normalize_layer_keys(layer_keys):
    """Turn a caller value into ``None``, ``'all'``, or a list of names."""
    if layer_keys is None or layer_keys == []:
        return None
    if layer_keys == 'all':
        return 'all'
    if isinstance(layer_keys, str):
        raise ValueError("layer_keys must be None, 'all', or a list of key names")
    return list(layer_keys)


def _layer_entry_action(obj, n_obs: int):
    """Classify one ``/layers`` member from HDF5 metadata only (no array read).

    CSR groups and dense 2-D datasets with ``shape[0] == n_obs`` are ok.
    CSC, DataFrame encoding, and other groups are skip. Square is **not**
    refused (cell × gene can have ``n_vars == n_obs``). No width cap.

    Returns
    -------
    action : {'ok_csr', 'ok_dense', 'skip'}
    """
    enc = None
    if hasattr(obj, 'attrs'):
        enc = obj.attrs.get('encoding-type')
        if isinstance(enc, bytes):
            enc = enc.decode()
    if isinstance(obj, h5py.Group):
        is_csr = (
            enc == 'csr_matrix'
            or (enc is None and 'data' in obj and 'indices' in obj and 'indptr' in obj)
        )
        if is_csr and 'indptr' in obj:
            shape = obj.attrs.get('shape')
            n_rows = (
                int(shape[0]) if shape is not None
                else int(obj['indptr'].shape[0]) - 1
            )
            if n_rows == int(n_obs):
                return 'ok_csr'
        return 'skip'
    if isinstance(obj, h5py.Dataset) and getattr(obj, 'ndim', 0) == 2:
        if int(obj.shape[0]) == int(n_obs):
            return 'ok_dense'
    return 'skip'


def _layer_nnz_n_cols(obj, action: str):
    """Stored length used for nnz-chunking, plus ``n_cols`` for dense ravel."""
    if action == 'ok_csr':
        shape = obj.attrs.get('shape')
        n_cols = int(shape[1]) if shape is not None else 0
        return int(obj['data'].shape[0]), n_cols
    n_cols = int(obj.shape[1])
    return int(obj.shape[0]) * n_cols, n_cols


_LAYER_NNZ_SCHEMA = T.StructType([
    T.StructField('file_path', T.StringType(), False),
    T.StructField('fp_int', T.IntegerType(), False),
    T.StructField('key', T.StringType(), False),
    T.StructField('kind', T.StringType(), False),
    T.StructField('nnz', T.LongType(), False),
    T.StructField('n_cols', T.IntegerType(), False),
])


def _inspect_layers_one(file_path, fp_int, allow_all, requested):
    """Per-file ``/layers`` inventory: key, csr/dense, nnz, n_cols."""
    rows = []
    with h5py.File(file_path, 'r') as f:
        if 'layers' not in f or 'obs' not in f:
            return rows
        n_obs = _index_n_rows(f['obs'])
        present = list(f['layers'].keys())
        keys = present if allow_all else [k for k in requested if k in present]
        for key in keys:
            obj = f['layers'][key]
            action = _layer_entry_action(obj, n_obs)
            if action == 'skip':
                if allow_all:
                    continue
                raise ValueError(
                    f"layer key {key!r} is not a CSR or dense 2-D matrix"
                )
            nnz, n_cols = _layer_nnz_n_cols(obj, action)
            if nnz <= 0:
                continue
            rows.append({
                'file_path': file_path,
                'fp_int': int(fp_int),
                'key': str(key),
                'kind': 'csr' if action == 'ok_csr' else 'dense',
                'nnz': int(nnz),
                'n_cols': int(n_cols),
            })
    return rows


def _empty_layer_nnz_pdf():
    return pd.DataFrame({
        'file_path': pd.Series(dtype='object'),
        'fp_int': pd.Series(dtype='int32'),
        'key': pd.Series(dtype='object'),
        'kind': pd.Series(dtype='object'),
        'nnz': pd.Series(dtype='int64'),
        'n_cols': pd.Series(dtype='int32'),
    })


def _inspect_layers_partition(pdf_iter, layer_keys):
    allow_all = layer_keys == 'all'
    requested = None if allow_all else list(layer_keys)
    cols = [f.name for f in _LAYER_NNZ_SCHEMA]
    for pdf in pdf_iter:
        records = []
        for file_path, fp_int in zip(pdf['file_path'].tolist(), pdf['fp_int'].tolist()):
            records.extend(
                _inspect_layers_one(file_path, fp_int, allow_all, requested)
            )
        yield (
            pd.DataFrame.from_records(records, columns=cols)
            if records else _empty_layer_nnz_pdf()
        )


def _bind_inspect_layers(layer_keys):
    def _fn(pdf_iter):
        yield from _inspect_layers_partition(pdf_iter, layer_keys)
    return _fn


def mapinarrow_layers_from_h5ad(itr: Iterator):
    """Worker mapper: nnz slices of one ``/layers`` key → long COO Arrow batches.

    ``start_idx`` / ``end_idx`` are inclusive data indices (CSR ``data``, or
    C-order flatten of a dense array), same convention as ``X``.
    """
    schema = _layers_pa_schema()
    for batch in itr:
        d = batch.to_pydict()
        for file_path, fp_int, key, kind, n_cols, start_idx, end_idx in zip(
            d['file_path'], d['fp_int'], d['key'], d['kind'],
            d['n_cols'], d['start_idx'], d['end_idx'],
        ):
            start_idx = int(start_idx)
            end_idx = int(end_idx)
            n_cols = int(n_cols)
            kind = kind.decode() if isinstance(kind, (bytes, bytearray)) else str(kind)
            key = key.decode() if isinstance(key, (bytes, bytearray)) else str(key)
            with h5py.File(file_path, 'r') as file:
                if 'layers' not in file or key not in file['layers']:
                    continue
                obj = file['layers'][key]
                if kind == 'csr':
                    coo = get_csr_submatrix_from_raw(
                        obj['data'], obj['indices'], obj['indptr'],
                        start_idx, end_idx, backed=True, tocoo=True,
                    )
                    if coo is None or coo.nnz == 0:
                        continue
                    n = int(coo.nnz)
                    cell_idxs = coo.row.astype(np.int64).tolist()
                    gene_idxs = coo.col.astype(np.int64).tolist()
                    exprs = np.asarray(coo.data, dtype=np.float32).tolist()
                else:
                    r0 = start_idx // n_cols
                    r1 = end_idx // n_cols
                    block = np.asarray(obj[r0:r1 + 1, :], dtype=np.float32)
                    flat = block.ravel()
                    local_start = start_idx - r0 * n_cols
                    local_end = end_idx - r0 * n_cols
                    sl = flat[local_start:local_end + 1]
                    ks = np.arange(start_idx, end_idx + 1, dtype=np.int64)
                    nz = sl != 0
                    if not np.any(nz):
                        continue
                    ks = ks[nz]
                    sl = sl[nz]
                    n = int(ks.size)
                    cell_idxs = (ks // n_cols).tolist()
                    gene_idxs = (ks % n_cols).tolist()
                    exprs = sl.tolist()
            fp_ints = [int(fp_int)] * n
            yield pa.RecordBatch.from_pydict(
                {
                    'fp_int': fp_ints,
                    'cell_idx': cell_idxs,
                    'gene_idx': gene_idxs,
                    'key': [key] * n,
                    'expression': exprs,
                },
                schema=schema,
            )


def read_layers_from_h5ads(
    spark: pyspark.sql.session.SparkSession,
    path: Optional[Union[List, str]] = None,
    df: Optional[pyspark.sql.DataFrame] = None,
    force_partitioning: Optional[int] = None,
    chunk_size: Optional[int] = 30_000_000,
    layer_keys: Optional[Union[str, List[str]]] = 'all',
):
    """Read h5ad ``/layers`` into a long Spark DataFrame (nnz rows + ``key``).

    Independent of ``from_raw`` (``/layers`` is top-level; ``gene_idx`` is
    the file's default var). This function's default is ``layer_keys='all'``
    because the caller already opted in; ``SprayData.from_h5ads`` defaults
    to ``None`` (off). Chunking matches ``X``: per-key nnz ranges of
    ``chunk_size``. Does not copy ``X`` or ``raw.X``.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
        Session used to build the listing and run ``mapInArrow``.
    path : str or list of str, optional
        Directory of h5ads, one file, or a list of paths. Ignored if ``df``
        is set.
    df : pyspark.sql.DataFrame, optional
        Listing with at least ``file_path`` (and ``fp_int`` when already
        assigned). Provide ``path`` or ``df``, not both.
    force_partitioning : int, optional
        If set, repartition exploded nnz chunks to this many partitions
        (small-file tests).
    chunk_size : int, optional
        Stored values per HDF5 slice, same knob as ``X`` (default 30M).
        Each ``(file, key)`` has its own nnz (CSR ``data`` length, or
        ``n_obs * n_cols`` for dense).
    layer_keys : {'all'} or list of str, optional
        ``'all'`` (default here) — every CSR / dense 2-D key that passes
        the guard. List — verbatim allowlist; missing in one file is
        skipped; present-but-guarded raises. ``None`` / ``[]`` are
        rejected (use ``from_h5ads`` to stay off).

    Returns
    -------
    pyspark.sql.DataFrame
        Long table, one row per stored nonzero ``(fp_int, cell_idx, gene_idx, key)``:

        - ``fp_int`` int — file id from the listing
        - ``cell_idx`` long — row in that file, aligned with ``obs``
        - ``gene_idx`` long — column on the file's top-level var
        - ``key`` string — layer name as stored (``counts``, …)
        - ``expression`` float — float32 (ints / float64 cast)
        - ``file_path`` string — joined from the listing

        Empty if no key survived.

    Raises
    ------
    ValueError
        ``layer_keys`` is ``None`` or ``[]``, or a string other than
        ``'all'``. Guard failures on a named key raise from the workers.
    """
    keys = _normalize_layer_keys(layer_keys)
    if keys is None:
        raise ValueError("read_layers_from_h5ads requires layer_keys 'all' or a list")
    ident = _file_identity_df(construct_h5ad_path_df(path, df, spark))
    n = force_partitioning or spark.sparkContext.defaultParallelism
    inspected = (
        ident.select('file_path', 'fp_int')
        .repartition(n)
        .mapInPandas(
            _bind_inspect_layers(keys),
            schema=_LAYER_NNZ_SCHEMA,
        )
    )
    ranged = _explode_nnz_ranges(
        inspected, 'nnz', chunk_size, force_partitioning,
    )
    sdf = ranged.select(
        'file_path', 'fp_int', 'key', 'kind', 'n_cols', 'start_idx', 'end_idx',
    ).mapInArrow(
        mapinarrow_layers_from_h5ad,
        schema=_layers_spark_schema(),
    )
    return sdf.join(ident, on='fp_int', how='left')