"""
Metadata profiling and promotion for SprayData obs/var payloads, plus the
sample table (``sam``) that sample-grain metadata is collected onto.

When h5ad files are read with ``obs_metadata_columns`` / ``var_metadata_columns``
the flexible, cross-file-heterogeneous obs/var columns are carried through as a
single semi-structured column (``obs_data`` on obs, ``var_data`` on var) — either
a VARIANT (Databricks / Spark 4) or a JSON string (portable / OSS Spark).

This module lets users *understand* that payload — which keys exist, how
consistently they appear across rows/files, their cardinality and value types —
so they can decide what to harmonize and what to ``promote`` into typed
top-level columns for filtering.

Public API (exposed as ``cs.md``):
- ``profile(sdata, which='obs'|'var', per_file=..., ...)`` -> pandas report
- ``profile_obs`` / ``profile_var`` -> thin convenience wrappers
- ``promote(sdata, keys, which='obs'|'var', ...)`` -> materialize given keys
- ``promote(sdata, plan=plan)`` -> apply a dry_run plan (obs/var/sample)
- ``run(spark, source, dest, ...)`` -> ingest-style dest ``obs`` / ``var`` /
  ``sam`` (never ``X``): same call every day
- ``promote_suggested(sdata, which='obs'|'var'|'both', promote_sam=...)`` ->
  profile + promote the recommended keys (typed) in one call, optionally
  routing sample-constant keys to ``sam``
- ``add_sample_metadata(sdata, df, on=...)`` -> attach a one-row-per-sample
  table (study design, donor tables) to ``sam``
- ``profile_sample(sdata)`` -> pandas report of which obs keys are constant
  within each input file (the sample grain)
- ``promote_sample(sdata, keys, ...)`` -> attach one typed value per file to
  ``sam`` instead of repeating it on every cell
- ``promote_sample_suggested(sdata, ...)`` -> profile_sample + promote_sample

Promotion offers three in-memory paths depending on how much control you want:

1. Automatic  -> ``promote_suggested(sdata, which='both')`` profiles and
   promotes the recommended keys with inferred types in one call.
2. Review-then-apply -> ``promote_suggested(..., dry_run=True)`` returns the
   plan (``which, key, dtype, suggested_action``) to edit, then
   ``promote(sdata, plan=plan)``.
3. Full manual -> use ``profile`` + ``promote`` directly with your own key list
   and ``dtypes``.

``run`` is the lake job, parallel to ``ingest.run``. Tables are named
``table_base + join_char + slot``, same as ingest. ``join_char`` is how
source (ingest) tables were named; ``dest_join_char`` is how dest
``obs`` / ``var`` / ``sam`` are named (defaults to ``join_char``). Source
and dest prefixes may be the same string when the joiners differ.
Dest missing and ``create_if_not_exists=True`` builds dest from
``suggested=True`` or ``plan=``. Dest already there: those flags are
ignored and dest's current columns are filled for ``fp_ints`` (or a
no-op if ingest wrote nothing). Drop dest ``obs`` / ``var`` / ``sam``
for a full metadata refresh; bronze, including ``X``, stays. You do
not reingest.

Dest column names are Spark/UC-safe identifiers, not the raw payload keys.
``_safe_column_name`` replaces non-alphanumeric characters with ``_``
(``orig.ident`` → ``orig_ident``) and prefixes a leading digit. Spark
(``spark.sql.caseSensitive`` off, Databricks default) then treats names
that differ only by case as **one** identifier, so
``Intron_inclusion`` and ``intron_inclusion`` cannot both be columns
(``AMBIGUOUS_REFERENCE`` on write). Auto-promote
(``promote_suggested``, ``run(..., suggested=True)``) keeps **one** key
per Spark name (first in the plan: higher coverage, then name) and prints
``promote: skipping ... collides ignoring case``. The other spelling stays
in the JSON payload; its values are **not** copied into dest. A later file
that only has the skipped spelling gets null on that dest column. Daily
matching is exact ``_safe_column_name`` only — dest is not filled from a
different case spelling. ``profile`` still lists both keys
(``possible_alias``); use ``dry_run=True`` and edit the plan to pick the
other spelling as the dest name. Explicit ``promote(keys=...)`` of both
spellings suffixes the second dest name with ``_2`` via
``_unique_column_name`` (still no merge). ``cell_type`` vs ``CellType``
are different Spark names (underscore) and can both land. ``age`` vs
``donor_age`` is not this rule and is not merged. Coalescing case-only
aliases into one dest column, and reporting when those keys disagree on
type or value, is not in 2.0.0; provisionally planned after that release
(with the dest type-conflict report; the job should still not fail).
Daily updates fill existing dest columns; they do not rename them. If you
upgrade to a version where sanitise / uniquify changed, drop dest
metadata tables and let the next ``run`` recreate them.

The sample functions mirror those paths (``promote_sample_suggested`` supports
``dry_run``), or ride along with the obs/var pass via
``promote_suggested(..., promote_sam=True)``. All promotion is a post-read step:
read captures the payload, then you decide what to materialize and where it
belongs.

The implementation is axis-agnostic (obs and var differ only in the source
DataFrame, the payload column, and the row-key) and works on both VARIANT and
JSON-string columns by normalizing everything to JSON text before profiling.
"""
import json
import re
from typing import List, Optional, Tuple, Union

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from .data import SAM_REGISTRY_COLUMNS, SprayData
from .ingest import _table_exists, _table_name
from .write import fp_int_predicate

_PLAN_COLUMNS = ("which", "key", "dtype")
_PLAN_WHICH = frozenset({"obs", "var", "sample"})
_DEST_TABLES = ["obs", "var", "sam"]
_OBS_SKINNY = frozenset({"fp_int", "cell_idx", "cell_barcode", "file_path", "obs_data"})
_VAR_SKINNY = frozenset({"fp_int", "gene_idx", "gene_id", "gene_name", "file_path", "var_data"})
_SAM_SKINNY = frozenset(SAM_REGISTRY_COLUMNS)

# which -> (SprayData attribute, default payload column, row-key column)
_AXES = {
    "obs": ("obs", "obs_data", "cell_idx"),
    "var": ("var", "var_data", "gene_idx"),
}

_EXPLODE_SCHEMA = T.StructType(
    [
        T.StructField("g", T.StringType()),
        T.StructField("key", T.StringType()),
        T.StructField("val", T.StringType()),
        T.StructField("vtype", T.StringType()),
    ]
)

# Maps the JSON value types reported by profile() (in the `value_types` column)
# to the Spark type promote() should cast to. Nested / mixed types fall back to
# string. Editable by callers that want different defaults.
DEFAULT_VARIANT_TYPE_MAP = {
    "int": "bigint",
    "float": "double",
    "bool": "boolean",
    "str": "string",
    "object": "string",
    "array": "string",
}


def _spark_type_from_value_types(value_types, type_map=None) -> str:
    """Pick a Spark type for a key from the JSON value types profile() observed.

    Returns the mapped type only when a single (non-null) JSON type was seen;
    mixed types (a type conflict across rows/files) fall back to 'string'.
    """
    tm = type_map or DEFAULT_VARIANT_TYPE_MAP
    non_null = [t for t in (value_types if value_types is not None else []) if t != "null"]
    if len(set(non_null)) == 1:
        return tm.get(non_null[0], "string")
    return "string"


def _resolve_axis(sdata, which: str):
    """Return (df, payload_column, row_key) for the requested axis."""
    if which not in _AXES:
        raise ValueError(f"which must be one of {list(_AXES)}, got {which!r}")
    attr, default_col, row_key = _AXES[which]
    df = getattr(sdata, attr)
    if df is None:
        raise ValueError(
            f"sdata.{attr} is None — nothing to profile. "
            f"Read with {which}_metadata_columns=... to capture metadata."
        )
    return df, default_col, row_key


def _payload_as_json_expr(df: DataFrame, col: str):
    """Column expression that yields the payload as a JSON string, regardless of
    whether it is stored as VARIANT, a JSON string, or a struct/map."""
    if col not in df.columns:
        raise ValueError(
            f"column {col!r} not found on the DataFrame (columns: {df.columns}). "
            "Was the metadata captured at read time?"
        )
    dtype = df.schema[col].dataType.simpleString()
    if dtype == "string":
        return F.col(col)
    if dtype == "variant":
        # cast(variant as string) renders JSON text on Databricks / Spark 4
        return F.expr(f"cast(`{col}` as string)")
    # struct / map / other -> serialize to JSON
    return F.to_json(F.col(col))


def _json_path(key: str) -> Optional[str]:
    """JSONPath that treats ``key`` as one literal field, including dots.

    Returns None when the key cannot be quoted (both quote types, or ``?``
    combined with a quote that blocks the remaining bracket form). Callers
    skip those keys rather than failing the whole promotion.
    """
    if not isinstance(key, str) or not key:
        return None
    has_single = "'" in key
    has_double = '"' in key
    has_q = "?" in key
    if has_single and has_double:
        return None
    # get_json_object's ['name'] form rejects ``?``; use ["name"] instead.
    if has_q and (has_single or has_double):
        return None
    if has_single or has_q:
        return f'$["{key}"]'
    return f"$['{key}']"


def _safe_column_name(name: str) -> str:
    """Spark/UC-safe unquoted identifier: ``orig.ident`` -> ``orig_ident``."""
    out = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def _unique_column_name(name: str, taken: set) -> str:
    """Sanitise ``name`` and suffix ``_2``, ``_3``, ... on collision.

    Collision is case-insensitive. Spark's analyzer (``spark.sql.caseSensitive``
    off) treats ``Intron_inclusion`` and ``intron_inclusion`` as one identifier,
    so an exact-string ``taken`` check is not enough to keep ``select`` / write
    from failing with ``AMBIGUOUS_REFERENCE``.
    """
    base = _safe_column_name(name)
    taken_l = {t.lower() for t in taken}
    out = base
    i = 2
    while out.lower() in taken_l:
        out = f"{base}_{i}"
        i += 1
    taken.add(out)
    return out


def _drop_spark_case_collisions(plan, prefix: str = ""):
    """Keep the first key per Spark identifier ignoring case.

    Later keys stay in the payload; their values are not coalesced into the
    kept column. Explicit ``promote(keys=...)`` still uniquifies with ``_2``
    so a write does not emit two aliases Spark treats as one name.
    """
    if plan is None or plan.empty:
        return plan
    parts = []
    for _, group in plan.groupby("which", sort=False):
        seen = {}
        keep = []
        for idx, row in group.iterrows():
            ident = _safe_column_name(f"{prefix}{row['key']}").lower()
            if ident in seen:
                _warn_skip_promote(
                    row["key"],
                    f"Spark name collides ignoring case with {seen[ident]!r}",
                )
                continue
            seen[ident] = row["key"]
            keep.append(idx)
        parts.append(group.loc[keep])
    return pd.concat(parts).reset_index(drop=True)


def _warn_skip_promote(key: str, reason: str) -> None:
    print(f"promote: skipping {key!r} ({reason})")


def _variant_get_expr(col: str, path: str, dtype: Optional[str]):
    """Extract from a VARIANT column without interpolating ``path`` as SQL."""
    target = dtype or "string"
    if hasattr(F, "variant_get"):
        return F.variant_get(F.col(col), path, target)
    path_sql = path.replace("'", "''")
    target_sql = target.replace("'", "''")
    return F.expr(f"variant_get(`{col}`, '{path_sql}', '{target_sql}')")


def _metadata_value_expr(df: DataFrame, col: str, key: str, dtype: Optional[str] = None):
    """Extract one top-level metadata value from VARIANT or JSON.

    Returns None when ``key`` cannot be expressed as a JSONPath; callers skip.
    """
    path = _json_path(key)
    if path is None:
        return None
    if df.schema[col].dataType.simpleString() == "variant":
        return _variant_get_expr(col, path, dtype)
    value = F.get_json_object(F.col(col), path)
    return value.cast(dtype) if dtype else value


def _py_type(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "other"


def _explode_partition(itr):
    """mapInPandas UDF: parse each row's JSON object and emit one
    (group, key, value_string, value_type) record per top-level key present."""
    for pdf in itr:
        gs = pdf["g"].tolist()
        vs = pdf["v"].tolist()
        out_g: List = []
        out_k: List = []
        out_v: List = []
        out_t: List = []
        for i, s in enumerate(vs):
            if s is None:
                continue
            try:
                obj = json.loads(s)
            except (TypeError, ValueError):
                continue
            if not isinstance(obj, dict):
                continue
            g = gs[i]
            for k, val in obj.items():
                t = _py_type(val)
                if t in ("array", "object"):
                    sval = json.dumps(val, sort_keys=True)
                elif t == "null":
                    sval = None
                else:
                    sval = str(val)
                out_g.append(g)
                out_k.append(k)
                out_v.append(sval)
                out_t.append(t)
        yield pd.DataFrame(
            {"g": out_g, "key": out_k, "val": out_v, "vtype": out_t},
            columns=["g", "key", "val", "vtype"],
        )


def _coverage_tag(pct: float) -> str:
    if pct >= 100.0:
        return "consistent"
    if pct >= 90.0:
        return "mostly"
    if pct >= 50.0:
        return "partial"
    return "sparse"


def _normalize_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", k.lower())


def profile(
    sdata,
    which: str = "obs",
    column: Optional[str] = None,
    per_file: bool = False,
    examples: int = 0,
    sample: Optional[float] = None,
    max_categorical: int = 1000,
    promote_min_coverage: float = 90.0,
    id_like_frac: float = 0.9,
    examples_max_card: int = 50,
    seed: int = 0,
    verbose: bool = True,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Profile the semi-structured obs/var metadata payload.

    Reports, per top-level key: coverage across rows (present / missing /
    percentage / tag), approximate cardinality, the JSON value types observed,
    whether the types conflict, whether the key looks like an alias of another
    key (name collision after normalization), and a ``suggested_action`` to help
    decide what to promote, keep in the payload, harmonize, or drop.

    Parameters
    ----------
    sdata : SprayData
        Object whose obs/var carries the metadata payload.
    which : str
        'obs' (profiles ``obs_data``) or 'var' (profiles ``var_data``).
    column : str, optional
        Override the payload column name (defaults to obs_data / var_data).
    per_file : bool
        If True, also compute a key x file coverage matrix (harmonization view)
        and return it as a second DataFrame. Requires a ``file_path`` column.
    examples : int
        If > 0, include up to this many most-frequent example values per key
        (only for keys with cardinality <= ``examples_max_card``).
    sample : float, optional
        Fraction (0-1) to sample before profiling for speed on huge tables.
        Coverage/cardinality become approximate.
    max_categorical : int
        Cardinality at or below which a key is considered a usable categorical
        (candidate for promotion). Above it the key is treated as id-like / free
        text and suggested to stay in the payload.
    promote_min_coverage : float
        Minimum coverage percentage for a low-cardinality key to be suggested
        for promotion (below it, and >=50%, it is 'promote_sparse').
    id_like_frac : float
        A key is treated as id-like if its cardinality >= this fraction of the
        rows in which it appears (e.g. per-cell UUIDs, barcodes).
    examples_max_card : int
        Only collect example values for keys with cardinality <= this.
    seed : int
        Seed used when ``sample`` is set.
    verbose : bool
        Pretty-print a human-readable report in addition to returning the frame.

    Returns
    -------
    pandas.DataFrame
        The per-key summary, sorted by coverage descending then key. If
        ``per_file`` is True, returns a tuple ``(summary, per_file_matrix)``.
    """
    df, default_col, _ = _resolve_axis(sdata, which)
    col = column or default_col
    vexpr = _payload_as_json_expr(df, col)

    have_files = "file_path" in df.columns
    if per_file and not have_files:
        raise ValueError("per_file=True requires a 'file_path' column on the axis DataFrame")

    if sample is not None:
        df = df.sample(withReplacement=False, fraction=sample, seed=seed)

    group_col = F.col("file_path") if (per_file and have_files) else F.lit(None).cast("string")
    payload = df.select(group_col.alias("g"), vexpr.alias("v"))

    exploded = payload.mapInPandas(_explode_partition, schema=_EXPLODE_SCHEMA)

    exploded = sdata.persist_df(exploded)

    try:
        total = df.count()

        agg = exploded.groupBy("key").agg(
            F.count(F.lit(1)).alias("present"),
            F.approx_count_distinct("val").alias("n_distinct"),
            F.array_sort(F.collect_set("vtype")).alias("types"),
        )
        pdf = agg.toPandas()

        if pdf.empty:
            summary = pd.DataFrame(
                columns=[
                    "key", "present", "missing", "coverage_pct", "tag",
                    "n_distinct", "value_types", "type_conflict",
                    "possible_alias", "suggested_action",
                ]
            )
        else:
            pdf["missing"] = total - pdf["present"]
            pdf["coverage_pct"] = (pdf["present"] / total * 100).round(1) if total else 0.0
            pdf["tag"] = pdf["coverage_pct"].apply(_coverage_tag)
            pdf["value_types"] = pdf["types"].apply(
                lambda ts: [t for t in ([] if ts is None else ts) if t != "null"]
            )
            pdf["type_conflict"] = pdf["value_types"].apply(lambda ts: len(set(ts)) > 1)

            norm = pdf["key"].map(_normalize_key)
            norm_counts = norm.value_counts()
            pdf["possible_alias"] = norm.map(norm_counts).fillna(1).astype(int) > 1

            pdf["suggested_action"] = pdf.apply(
                lambda r: _suggest_action(
                    r, max_categorical, promote_min_coverage, id_like_frac
                ),
                axis=1,
            )

            summary = pdf[
                [
                    "key", "present", "missing", "coverage_pct", "tag",
                    "n_distinct", "value_types", "type_conflict",
                    "possible_alias", "suggested_action",
                ]
            ].sort_values(["coverage_pct", "key"], ascending=[False, True]).reset_index(drop=True)

            if examples > 0:
                summary = _attach_examples(
                    summary, exploded, examples, examples_max_card, seed
                )

        per_file_matrix = None
        if per_file:
            per_file_matrix = _per_file_matrix(exploded, df)

        if verbose:
            _print_report(summary, total, which, col, per_file_matrix)

        if per_file:
            return summary, per_file_matrix
        return summary
    finally:
        sdata.unpersist_df(exploded)


def _suggest_action(row, max_categorical, promote_min_coverage, id_like_frac) -> str:
    present = int(row["present"])
    nd = int(row["n_distinct"])
    cov = float(row["coverage_pct"])
    if present == 0:
        return "empty"
    if nd <= 1:
        return "drop_constant" if cov >= 100.0 else "low_signal"
    id_like = nd > max_categorical or (present > 50 and nd >= id_like_frac * present)
    if id_like:
        return "keep_in_variant"
    if cov >= promote_min_coverage:
        return "promote"
    if cov >= 50.0:
        return "promote_sparse"
    return "review_sparse"


def _attach_examples(summary, exploded, examples, examples_max_card, seed):
    low_keys = summary.loc[
        summary["n_distinct"] <= examples_max_card, "key"
    ].tolist()
    if not low_keys:
        summary["examples"] = [[] for _ in range(len(summary))]
        return summary

    counts = (
        exploded.filter(F.col("key").isin(low_keys) & F.col("val").isNotNull())
        .groupBy("key", "val")
        .agg(F.count(F.lit(1)).alias("c"))
    )
    w = Window.partitionBy("key").orderBy(F.desc("c"), F.asc("val"))
    top = (
        counts.withColumn("r", F.row_number().over(w))
        .filter(F.col("r") <= examples)
        .groupBy("key")
        .agg(F.collect_list("val").alias("examples"))
        .toPandas()
    )
    ex_map = dict(zip(top["key"], top["examples"]))
    summary["examples"] = summary["key"].map(lambda k: ex_map.get(k, []))
    return summary


def _per_file_matrix(exploded, df) -> pd.DataFrame:
    file_counts = df.groupBy("file_path").agg(F.count(F.lit(1)).alias("n_rows"))
    pf = (
        exploded.groupBy("g", "key")
        .agg(F.count(F.lit(1)).alias("present"))
        .join(file_counts.withColumnRenamed("file_path", "g"), on="g", how="inner")
        .withColumn("coverage_pct", F.round(F.col("present") / F.col("n_rows") * 100, 1))
        .select(F.col("g").alias("file_path"), "key", "coverage_pct")
        .toPandas()
    )
    if pf.empty:
        return pf
    matrix = (
        pf.pivot(index="key", columns="file_path", values="coverage_pct")
        .fillna(0.0)
    )
    matrix = matrix.reindex(
        matrix.mean(axis=1).sort_values(ascending=False).index
    )
    return matrix


def _print_report(summary, total, which, col, per_file_matrix):
    print(f"\n=== {which} metadata profile: '{col}' over {total:,} rows ===")
    if summary.empty:
        print("  No metadata keys found (payload empty or not captured).")
        return

    consistent = sorted(summary.loc[summary["coverage_pct"] >= 100.0, "key"].tolist())
    sparse = summary.loc[summary["coverage_pct"] < 100.0]

    print(f"\n  Consistent keys — present in ALL {total:,} rows ({len(consistent)}):")
    print(f"    {consistent}")

    print(f"\n  Sparse keys — missing from some rows ({len(sparse)}):")
    for _, r in sparse.sort_values("coverage_pct", ascending=False).iterrows():
        print(
            f"    {r['key']:<40} {r['coverage_pct']:>6.1f}%  "
            f"(missing {int(r['missing']):,} rows)  [{r['tag']}]"
        )

    action_counts = summary["suggested_action"].value_counts().to_dict()
    print(f"\n  Suggested actions: {action_counts}")
    promote = sorted(summary.loc[summary["suggested_action"] == "promote", "key"].tolist())
    if promote:
        print(f"    promote ({len(promote)}): {promote}")
    aliases = sorted(summary.loc[summary["possible_alias"], "key"].tolist())
    if aliases:
        print(f"    possible aliases (name collisions to harmonize): {aliases}")
    conflicts = sorted(summary.loc[summary["type_conflict"], "key"].tolist())
    if conflicts:
        print(f"    type conflicts across rows/files: {conflicts}")

    if per_file_matrix is not None and not per_file_matrix.empty:
        print(f"\n  Per-file coverage matrix ({per_file_matrix.shape[1]} files):")
        print(per_file_matrix.to_string())


def profile_obs(sdata, **kwargs):
    """Convenience wrapper for ``profile(sdata, which='obs', ...)``."""
    return profile(sdata, which="obs", **kwargs)


def profile_var(sdata, **kwargs):
    """Convenience wrapper for ``profile(sdata, which='var', ...)``."""
    return profile(sdata, which="var", **kwargs)


def _merge_sample_metadata(sdata, metadata: DataFrame, on, if_exists: str):
    """Left-join sample-grain columns onto ``sam``, enforcing its invariants.

    Skips the one-row-per-key check, so internal callers passing an
    already-grouped DataFrame avoid an extra Spark action.
    """
    if sdata.sam is None:
        raise ValueError("sdata.sam is None; sample identities must exist before adding metadata")

    keys = [on] if isinstance(on, str) else list(on)
    new_columns = [c for c in metadata.columns if c not in keys]

    # Replacing these would rewrite sample identity or the ingest signature.
    reserved = [c for c in new_columns if c in SAM_REGISTRY_COLUMNS]
    if reserved:
        raise ValueError(
            f"sample registry columns cannot be joined as metadata: {reserved}"
        )

    base = sdata.sam
    conflicts = [c for c in new_columns if c in base.columns]
    if conflicts:
        if if_exists != "replace":
            raise ValueError(
                f"sample metadata columns already exist on sam: {conflicts}; "
                "pass if_exists='replace' to update them"
            )
        base = base.drop(*conflicts)

    sdata.sam = base.join(metadata.select(*keys, *new_columns), on=keys, how="left")
    return sdata


def add_sample_metadata(
    sdata,
    metadata: DataFrame,
    on: Union[str, List[str]] = "file_path",
    if_exists: str = "error",
):
    """Attach a one-row-per-sample DataFrame to ``sam``.

    The entry point for sample annotations that do not come from the h5ad files
    (study design, donor tables, external QC). ``sam`` is seeded at read time
    with one row per input file, so this can be called at any point in a
    workflow, before or after QC and obs metadata promotion.

    Parameters
    ----------
    metadata : pyspark.sql.DataFrame
        Sample-grain DataFrame containing the join key(s) and new columns.
    on : str or list of str
        Column(s) identifying a sample. Defaults to ``file_path``.
    if_exists : str
        ``"error"`` (default) or ``"replace"`` for columns already on ``sam``.

    Returns
    -------
    SprayData
    """
    keys = [on] if isinstance(on, str) else list(on)
    duplicate = (
        metadata.groupBy(*keys).count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    )
    if duplicate:
        raise ValueError(f"sample metadata must have at most one row per {keys}")
    return _merge_sample_metadata(sdata, metadata, on=on, if_exists=if_exists)


def profile_sample(
    sdata,
    column: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Classify obs metadata keys by whether they are sample-constant.

    An input file is the current sample grain. A key is suggested for sample
    promotion when it has at most one distinct non-null value within every
    ``file_path`` where it is present. Values may differ across files.

    Parameters
    ----------
    column : str, optional
        Override the payload column name (defaults to obs_data).
    verbose : bool
        Print a short summary in addition to returning the frame.

    Returns
    -------
    pandas.DataFrame
        One row per key with ``n_samples_present``, ``n_samples_total``,
        ``max_values_per_sample``, ``value_types``, ``type_conflict`` and a
        ``suggested_action`` of ``promote_sample`` or ``keep_on_obs``.
    """
    df, default_col, _ = _resolve_axis(sdata, "obs")
    col = column or default_col
    if "file_path" not in df.columns:
        raise ValueError("sample metadata profiling requires file_path on sdata.obs")

    payload = df.select(
        F.col("file_path").alias("g"),
        _payload_as_json_expr(df, col).alias("v"),
    )
    exploded = payload.mapInPandas(_explode_partition, schema=_EXPLODE_SCHEMA)
    exploded = sdata.persist_df(exploded)

    columns = [
        "key", "n_samples_present", "n_samples_total",
        "max_values_per_sample", "value_types", "type_conflict",
        "suggested_action",
    ]
    try:
        total_samples = (
            sdata.sam.select("file_path").distinct().count()
            if sdata.sam is not None
            else df.select("file_path").distinct().count()
        )
        non_null = exploded.filter(F.col("val").isNotNull())
        per_sample = non_null.groupBy("g", "key").agg(
            F.countDistinct("val").alias("n_values")
        )
        summary = per_sample.groupBy("key").agg(
            F.countDistinct("g").alias("n_samples_present"),
            F.max("n_values").alias("max_values_per_sample"),
        ).join(
            non_null.groupBy("key").agg(
                F.array_sort(F.collect_set("vtype")).alias("types")
            ),
            on="key",
            how="left",
        ).toPandas()

        if summary.empty:
            return pd.DataFrame(columns=columns)

        summary["n_samples_total"] = total_samples
        summary["value_types"] = summary["types"].apply(
            lambda ts: [t for t in ([] if ts is None else ts) if t != "null"]
        )
        summary["type_conflict"] = summary["value_types"].apply(
            lambda ts: len(set(ts)) > 1
        )
        summary["suggested_action"] = summary["max_values_per_sample"].apply(
            lambda n: "promote_sample" if int(n) <= 1 else "keep_on_obs"
        )
        result = summary[columns].sort_values(
            ["suggested_action", "key"], ascending=[False, True]
        ).reset_index(drop=True)

        if verbose:
            counts = result["suggested_action"].value_counts().to_dict()
            print(f"sample metadata profile ({total_samples} files): {counts}")
            promote_keys = result.loc[
                result["suggested_action"] == "promote_sample", "key"
            ].tolist()
            if promote_keys:
                print(f"  promote_sample: {promote_keys}")
        return result
    finally:
        sdata.unpersist_df(exploded)


def promote_sample(
    sdata,
    keys: Union[str, List[str]],
    column: Optional[str] = None,
    prefix: str = "",
    dtypes: Optional[Union[str, dict]] = None,
    strict: bool = True,
    if_exists: str = "replace",
    drop_from_obs: bool = True,
):
    """Attach selected sample-constant obs metadata keys to ``sam``.

    The original semi-structured ``obs_data`` payload is retained. By default,
    an already-promoted top-level obs column with the same name is removed so a
    sample-level value is not duplicated on every cell.

    Parameters
    ----------
    keys : str or list of str
        Top-level obs payload keys to move onto ``sam``.
    column : str, optional
        Override the payload column name (defaults to obs_data).
    prefix : str
        Optional prefix for the created ``sam`` column names. The prefix and
        key are sanitised to a Spark-safe identifier (non-alphanumeric -> ``_``).
    dtypes : str or dict, optional
        Single Spark type for all keys, or per-key mapping. None keeps strings.
    strict : bool
        If True (default) raise when a key has more than one distinct value
        within a file rather than silently taking the first.
    if_exists : str
        ``"replace"`` (default) or ``"error"`` for columns already on ``sam``.
    drop_from_obs : bool
        If True (default) drop a same-named top-level obs column so the value
        is not duplicated per cell.

    Returns
    -------
    SprayData
    """
    if isinstance(keys, str):
        keys = [keys]
    keys = list(keys)
    if not keys:
        return sdata

    obs, default_col, _ = _resolve_axis(sdata, "obs")
    col = column or default_col
    if col not in obs.columns:
        raise ValueError(f"column {col!r} not found on sdata.obs")

    def _dtype_for(key):
        if isinstance(dtypes, str):
            return dtypes
        if isinstance(dtypes, dict):
            return dtypes.get(key)
        return None

    extract = []
    for key in keys:
        expr = _metadata_value_expr(obs, col, key, _dtype_for(key))
        if expr is None:
            _warn_skip_promote(key, "cannot build a JSONPath")
            continue
        extract.append((key, expr))
    if not extract:
        return sdata

    aliases = [f"__sample_value_{i}" for i in range(len(extract))]
    values = obs.select(
        "file_path",
        *[expr.alias(alias) for (_, expr), alias in zip(extract, aliases)],
    )

    aggregations = []
    for alias in aliases:
        aggregations.extend([
            F.first(F.col(alias), ignorenulls=True).alias(alias),
            F.countDistinct(F.col(alias)).alias(f"{alias}__n_distinct"),
        ])
    by_sample = values.groupBy("file_path").agg(*aggregations)

    if strict:
        conflict_expr = None
        for alias in aliases:
            current = F.col(f"{alias}__n_distinct") > 1
            conflict_expr = current if conflict_expr is None else (conflict_expr | current)
        conflicts = by_sample.filter(conflict_expr).select("file_path").limit(10).collect()
        if conflicts:
            paths = [row["file_path"] for row in conflicts]
            raise ValueError(
                "metadata is not constant within every sample; "
                f"conflicting file paths include {paths}"
            )

    # Uniquify within this batch and against identity columns; existing sam
    # names are handled by if_exists (replace vs error) in the merge.
    taken = set(SAM_REGISTRY_COLUMNS)
    output_names = [
        _unique_column_name(f"{prefix}{key}", taken) for key, _ in extract
    ]
    sample_metadata = by_sample.select(
        "file_path",
        *[
            F.col(alias).alias(output_name)
            for alias, output_name in zip(aliases, output_names)
        ],
    )
    _merge_sample_metadata(sdata, sample_metadata, on="file_path", if_exists=if_exists)

    if drop_from_obs:
        existing = [name for name in output_names if name in sdata.obs.columns]
        if existing:
            sdata.obs = sdata.obs.drop(*existing)
    return sdata


def promote_sample_suggested(
    sdata,
    keys: Optional[List[str]] = None,
    infer_types: bool = True,
    dtypes: Optional[Union[str, dict]] = None,
    type_map: Optional[dict] = None,
    prefix: str = "",
    dry_run: bool = False,
    verbose: bool = True,
    drop_from_obs: bool = True,
):
    """Profile obs metadata and promote sample-constant keys onto ``sam``.

    The sample-level counterpart of :func:`promote_suggested`: runs
    :func:`profile_sample`, keeps the keys whose ``suggested_action`` is
    ``promote_sample`` (or the explicit ``keys`` given), infers a Spark type for
    each, and calls :func:`promote_sample`.

    Parameters
    ----------
    keys : list of str, optional
        Explicit keys to promote, bypassing the suggestion filter.
    infer_types : bool
        Infer a Spark type per key from the profiled value types.
    dtypes : str or dict, optional
        Override the inferred types for all / selected keys.
    type_map : dict, optional
        Custom JSON-type to Spark-type mapping (see DEFAULT_VARIANT_TYPE_MAP).
    prefix : str
        Optional prefix for the created ``sam`` column names.
    dry_run : bool
        If True, return the plan (``which, key, dtype, suggested_action``) and
        do NOT modify ``sdata``.
    verbose : bool
        If True (default) print the plan before applying.
    drop_from_obs : bool
        Passed through to :func:`promote_sample`.

    Returns
    -------
    SprayData or pandas.DataFrame
        ``sdata``, or the plan when ``dry_run=True``.

    Notes
    -----
    Same case-fold rule as :func:`promote_suggested`: one ``sam`` column per
    Spark identifier ignoring case; skipped keys stay on obs payload.
    """
    report = profile_sample(sdata, verbose=False)
    if keys is None:
        selected = report[report["suggested_action"] == "promote_sample"].copy()
    else:
        selected = report[report["key"].isin(keys)].copy()

    def _resolve(row):
        key = row["key"]
        if isinstance(dtypes, str):
            return dtypes
        if isinstance(dtypes, dict) and key in dtypes:
            return dtypes[key]
        if infer_types:
            return _spark_type_from_value_types(row["value_types"], type_map)
        return "string"

    plan = selected[["key", "suggested_action", "value_types"]].copy()
    plan["dtype"] = plan.apply(_resolve, axis=1) if not plan.empty else []
    plan.insert(0, "which", "sample")
    plan = plan[["which", "key", "dtype", "suggested_action"]]
    plan = _drop_spark_case_collisions(plan, prefix=prefix)

    if verbose or dry_run:
        if plan.empty:
            print("promote_sample_suggested: no keys matched — nothing to promote.")
        else:
            print(f"promote_sample_suggested plan ({len(plan)} columns):")
            print(plan.to_string(index=False))
    if dry_run:
        return plan

    if not plan.empty:
        promote_sample(
            sdata,
            plan["key"].tolist(),
            prefix=prefix,
            dtypes=dict(zip(plan["key"], plan["dtype"])),
            drop_from_obs=drop_from_obs,
        )
    return sdata


def _coerce_plan(plan):
    """Validate a dry_run plan DataFrame (``which, key, dtype``)."""
    if not isinstance(plan, pd.DataFrame):
        raise TypeError(
            "plan= must be a pandas DataFrame from "
            "promote_suggested(..., dry_run=True)"
        )
    missing = [c for c in _PLAN_COLUMNS if c not in plan.columns]
    if missing:
        raise ValueError(
            f"plan is missing columns {missing}; expected which, key, dtype"
        )
    unknown = set(plan["which"].dropna().unique()) - _PLAN_WHICH
    if unknown:
        raise ValueError(
            "plan which values must be obs, var, or sample; "
            f"got {sorted(unknown)}"
        )
    return plan


def _promote_columns(
    sdata,
    keys: Union[str, List[str]],
    which: str = "obs",
    column: Optional[str] = None,
    prefix: str = "",
    dtypes: Optional[Union[str, dict]] = None,
    inplace: bool = True,
):
    """Materialize selected payload keys as columns on obs or var."""
    if isinstance(keys, str):
        keys = [keys]
    df, default_col, _ = _resolve_axis(sdata, which)
    col = column or default_col
    if col not in df.columns:
        raise ValueError(f"column {col!r} not found on sdata.{which}")

    def _dtype_for(k):
        if dtypes is None:
            return None
        if isinstance(dtypes, str):
            return dtypes
        return dtypes.get(k)

    taken = set(df.columns)
    exprs = []
    for k in keys:
        expr = _metadata_value_expr(df, col, k, _dtype_for(k))
        if expr is None:
            _warn_skip_promote(k, "cannot build a JSONPath")
            continue
        exprs.append(expr.alias(_unique_column_name(f"{prefix}{k}", taken)))
    if not exprs:
        return sdata if inplace else df

    out = df.select("*", *exprs)
    if inplace:
        setattr(sdata, which, out)
        return sdata
    return out


def _apply_promotion_plan(sdata, plan, prefix: str = ""):
    """Apply a dry_run plan: sample keys to sam, others to obs/var."""
    plan = _coerce_plan(plan)
    sam_rows = plan[plan["which"] == "sample"]
    if not sam_rows.empty:
        promote_sample(
            sdata,
            sam_rows["key"].tolist(),
            prefix=prefix,
            dtypes=dict(zip(sam_rows["key"], sam_rows["dtype"])),
        )
    for ax in ("obs", "var"):
        ax_plan = plan[plan["which"] == ax]
        keys = ax_plan["key"].tolist()
        if keys:
            _promote_columns(
                sdata,
                keys,
                which=ax,
                prefix=prefix,
                dtypes=dict(zip(ax_plan["key"], ax_plan["dtype"])),
            )
    return sdata


def _fp_ints_or_none(fp_ints):
    """None or [] → no-op. A single id or list → ids. ``bool`` is rejected."""
    if fp_ints is None:
        return None
    if isinstance(fp_ints, bool):
        raise ValueError("fp_ints= must be ids, not bool")
    if isinstance(fp_ints, int):
        return [int(fp_ints)]
    try:
        ids = [int(x) for x in fp_ints]
    except (TypeError, ValueError) as e:
        raise ValueError("fp_ints= must be an id or a list of ids") from e
    return ids or None


def _payload_keys(sdata, which):
    """Payload key names on this axis (``obs`` / ``var`` / ``sample``)."""
    if which == "sample":
        report = profile_sample(sdata, verbose=False)
    else:
        report = profile(sdata, which=which, verbose=False)
        if isinstance(report, tuple):
            report = report[0]
    if report is None or report.empty:
        return []
    return report["key"].tolist()


def _dest_plan_from_schema(sdata, dest, prefix=""):
    """Match dest extra columns to payload keys via ``_safe_column_name``."""
    rows = []
    for which, dest_df, identity in (
        ("obs", dest.obs, _OBS_SKINNY),
        ("var", dest.var, _VAR_SKINNY),
        ("sample", dest.sam, _SAM_SKINNY),
    ):
        dest_cols = [c for c in dest_df.columns if c not in identity]
        if not dest_cols:
            continue
        by_col = {}
        for key in _payload_keys(sdata, which):
            col = _safe_column_name(f"{prefix}{key}")
            by_col.setdefault(col, []).append(key)
        for col in dest_cols:
            matches = by_col.get(col, [])
            if len(matches) > 1:
                raise ValueError(
                    f"dest column {col!r} matches multiple payload keys {matches}"
                )
            if not matches:
                continue
            rows.append({
                "which": which,
                "key": matches[0],
                # extract as string; dest types are applied in _align_frame_to_dest
                "dtype": None,
                "suggested_action": "dest",
            })
    return pd.DataFrame(rows, columns=["which", "key", "dtype", "suggested_action"])


def _align_frame_to_dest(df, dest_df):
    """Project ``df`` onto dest columns and types; extra dest cols are null.

    Values that cannot cast to the dest type (a later file's string in an
    int column from the first load) become null rather than failing the write.
    """
    for field in dest_df.schema.fields:
        if field.name not in df.columns:
            df = df.withColumn(field.name, F.lit(None).cast(field.dataType))
        else:
            df = df.withColumn(
                field.name,
                F.expr(
                    f"try_cast(`{field.name}` AS {field.dataType.simpleString()})"
                ),
            )
    extra = [c for c in df.columns if c not in dest_df.columns]
    if extra:
        df = df.drop(*extra)
    return df.select(*dest_df.columns)


def _filter_to_fp_ints(sdata, ids):
    pred = F.col("fp_int").isin(ids)
    for name in _DEST_TABLES:
        df = getattr(sdata, name, None)
        if isinstance(df, DataFrame):
            setattr(sdata, name, df.filter(pred))
    return sdata


def _load_source(spark, source, join_char, mode):
    sdata = SprayData.from_tables(spark, source, join_char=join_char, mode=mode)
    sdata.set_intermediary_persistance(False)
    if sdata.obs is None and sdata.var is None:
        raise ValueError(f"no obs/var tables found at {source!r}")
    if sdata.sam is None:
        raise ValueError(f"no sam table found at {source!r}")
    return sdata


def _assert_dest_distinct(source, dest, join_char, dest_join_char):
    """Reject dest names that would overwrite ingest obs/var/sam."""
    overlap = [
        name for name in _DEST_TABLES
        if _table_name(source, join_char, name)
        == _table_name(dest, dest_join_char, name)
    ]
    if overlap:
        names = ", ".join(
            _table_name(source, join_char, name) for name in overlap
        )
        raise ValueError(
            f"dest tables would overwrite source ({names}). "
            "Pass dest_join_char= so metadata tables are not the ingest tables."
        )


def _resolve_dest(spark, dest, join_char, mode, create_if_not_exists):
    """Whether dest obs/var/sam already exist (ingest-style first vs later)."""
    present = [
        name for name in _DEST_TABLES
        if _table_exists(spark, _table_name(dest, join_char, name), mode)
    ]
    if len(present) == len(_DEST_TABLES):
        return False
    if present:
        raise ValueError(
            f"dest is incomplete ({', '.join(present)} exist, others missing). "
            "Drop dest obs/var/sam for a first load, or restore the missing tables."
        )
    if create_if_not_exists:
        return True
    raise ValueError(
        f"dest tables do not exist at {dest!r}. For a first load pass "
        "create_if_not_exists=True. Check source/dest if you expected tables already."
    )


def promote(
    sdata,
    keys: Optional[Union[str, List[str]]] = None,
    which: str = "obs",
    column: Optional[str] = None,
    prefix: str = "",
    dtypes: Optional[Union[str, dict]] = None,
    inplace: bool = True,
    *,
    plan: Optional[pd.DataFrame] = None,
):
    """Materialize selected metadata keys into typed top-level columns.

    Extracts the given keys from the semi-structured payload into their own
    columns on obs/var so they can be used for filtering/joins. This is the
    in-memory primitive: you supply the exact keys and (optionally) their types,
    or a dry_run ``plan``. For dest tables after ingest, see :func:`run`.

        plan = cs.md.promote_suggested(sdata, which='both', promote_sam=True,
                                       dry_run=True)
        cs.md.promote(sdata, plan=plan)

    Parameters
    ----------
    sdata : SprayData
    keys : str or list of str, optional
        Top-level key(s) to promote. Ignored when ``plan=`` is set.
    which : str
        'obs' or 'var'. Ignored when ``plan=`` is set (the plan has ``which``).
    column : str, optional
        Override payload column name (defaults to obs_data / var_data).
    prefix : str
        Prefix for the new column names (default '' -> sanitised key). Dots and
        other non-alphanumeric characters in the key become ``_``.
    dtypes : str or dict, optional
        Target Spark type for extracted columns. A single string applies to all
        keys; a dict maps key -> type. Defaults to string. For VARIANT payloads
        the type is applied via ``variant_get``; for JSON strings the extracted
        string is cast.
    inplace : bool
        If True (default) update ``sdata.<which>`` in place and return sdata;
        otherwise return the new DataFrame. ``plan=`` always updates sdata.
    plan : pandas.DataFrame, optional
        Output of ``promote_suggested(..., dry_run=True)`` (columns
        ``which, key, dtype``). Applies obs/var/sample rows.

    Returns
    -------
    SprayData or pyspark.sql.DataFrame
    """
    if plan is not None:
        if keys is not None:
            raise ValueError("pass keys= or plan=, not both")
        return _apply_promotion_plan(sdata, plan, prefix=prefix)
    if keys is None:
        raise TypeError("promote() requires keys or plan=")
    return _promote_columns(
        sdata,
        keys,
        which=which,
        column=column,
        prefix=prefix,
        dtypes=dtypes,
        inplace=inplace,
    )


def _plan_for_axis(sdata, which, actions, keys, infer_types, dtypes, type_map, profile_kwargs):
    """Build the promotion plan (key -> dtype) for one axis from a profile run."""
    pk = dict(profile_kwargs or {})
    pk["verbose"] = False
    pk.pop("per_file", None)  # a plan needs the flat summary, not the (summary, matrix) tuple
    report = profile(sdata, which=which, **pk)
    if isinstance(report, tuple):  # defensive: per_file slipped through
        report = report[0]

    if keys is not None:
        sel = report[report["key"].isin(list(keys))]
    else:
        sel = report[report["suggested_action"].isin(list(actions))]

    plan = sel[["key", "suggested_action", "value_types"]].copy()

    def _resolve(row):
        if isinstance(dtypes, str):
            return dtypes
        if isinstance(dtypes, dict) and row["key"] in dtypes:
            return dtypes[row["key"]]
        if infer_types:
            return _spark_type_from_value_types(row["value_types"], type_map)
        return "string"

    plan["dtype"] = plan.apply(_resolve, axis=1) if not plan.empty else []
    plan.insert(0, "which", which)
    return plan[["which", "key", "dtype", "suggested_action"]]


def promote_suggested(
    sdata,
    which: str = "obs",
    actions: Tuple[str, ...] = ("promote",),
    keys: Optional[List[str]] = None,
    infer_types: bool = True,
    dtypes: Optional[Union[str, dict]] = None,
    type_map: Optional[dict] = None,
    prefix: str = "",
    profile_kwargs: Optional[dict] = None,
    promote_sam: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
):
    """Profile, then promote the recommended keys as typed columns — in one call.

    This is the high-level convenience path for the common workflow of
    "materialize the metadata keys worth filtering on, with sensible types".
    It runs :func:`profile`, selects the keys whose ``suggested_action`` is in
    ``actions``, infers a Spark type for each from the profiled ``value_types``
    (via :data:`DEFAULT_VARIANT_TYPE_MAP`), and calls :func:`promote`.

    There are three paths, in increasing order of control — pick the one that
    matches how much you want to intervene:

    1. One call, fully automatic (types inferred, both axes if desired, and
       ``promote_sam=True`` to also collect sample-constant keys onto ``sam``)::

        cs.md.promote_suggested(sdata, which='both', promote_sam=True)

    2. Review-then-apply: get the plan, edit it, apply it yourself. Use
       ``dry_run=True`` to return the plan (key -> dtype -> action) WITHOUT
       mutating ``sdata``, then hand your edited selection to :func:`promote`::

        plan = cs.md.promote_suggested(sdata, which='obs', dry_run=True)
        plan = plan[plan.key != 'unwanted_key']
        cs.md.promote(sdata, plan=plan)

    3. Full manual control: skip this function and use :func:`profile` +
       :func:`promote` directly, supplying your own key list and ``dtypes``.

    Parameters
    ----------
    sdata : SprayData
    which : str
        'obs', 'var', or 'both' (loops obs then var). ``keys`` is not allowed
        with 'both'.
    actions : tuple of str
        Which ``suggested_action`` values to promote. Defaults to
        ``('promote',)``; pass ``('promote', 'promote_sparse')`` to also include
        partial-coverage categoricals. Applies to the obs/var report only - the
        sample side has its own vocabulary and is always taken as suggested.
    keys : list of str, optional
        Explicit keys to promote, bypassing the ``actions`` filter. Only valid
        for a single axis (not 'both').
    infer_types : bool
        If True (default) infer each column's Spark type from the profiled
        value types; if False everything is promoted as string (unless
        overridden by ``dtypes``).
    dtypes : str or dict, optional
        Explicit type override(s): a single string for all keys, or a
        ``key -> type`` dict (takes precedence over inference for those keys).
    type_map : dict, optional
        Override the JSON-type -> Spark-type mapping (defaults to
        :data:`DEFAULT_VARIANT_TYPE_MAP`).
    prefix : str
        Prefix for the promoted column names (guards against collisions with
        existing columns). Combined with the key and sanitised to a Spark-safe
        identifier (non-alphanumeric -> ``_``).
    profile_kwargs : dict, optional
        Extra keyword args forwarded to :func:`profile` (e.g. ``max_categorical``,
        ``sample``). ``verbose`` and ``per_file`` are managed internally.
    promote_sam : bool
        If True, also run :func:`promote_sample_suggested`: keys that are
        constant within each input file go to ``sam`` instead of being repeated
        as an obs column. Those keys are dropped from the obs plan, so a key
        only ever lands in one place. Off by default; adds a second profiling
        pass over the obs payload.
    dry_run : bool
        If True, return the promotion plan (a pandas DataFrame with columns
        ``which, key, dtype, suggested_action``) and do NOT modify ``sdata``.
    verbose : bool
        If True (default) print the plan before applying.

    Returns
    -------
    SprayData or pandas.DataFrame
        The updated ``sdata`` (when applied), or the plan DataFrame (when
        ``dry_run=True``).

    Notes
    -----
    Spark (``spark.sql.caseSensitive`` off) treats dest names that differ
    only by case as one identifier. This function keeps the first such key
    in plan order and skips the rest (printed as ``promote: skipping ...``).
    Skipped values stay in the payload; they are not merged into dest.
    ``cell_type`` / ``CellType`` are different Spark names and can both
    land. Pass both case spellings to :func:`promote` if you want two
    columns (the second is suffixed ``_2``).

    See Also
    --------
    profile : the read-only report this builds on.
    promote : the low-level, full-control materialization primitive.
    """
    if which not in ("obs", "var", "both"):
        raise ValueError(f"which must be 'obs', 'var', or 'both', got {which!r}")
    if keys is not None and which == "both":
        raise ValueError("keys= is only supported for a single axis, not which='both'")
    if keys is not None and promote_sam:
        raise ValueError(
            "keys= is not supported with promote_sam=True; promote explicit sample "
            "keys with promote_sample(sdata, keys)"
        )

    axes = ["obs", "var"] if which == "both" else [which]
    plans = [
        _plan_for_axis(sdata, ax, actions, keys, infer_types, dtypes, type_map, profile_kwargs)
        for ax in axes
    ]
    if promote_sam:
        sam_plan = promote_sample_suggested(
            sdata,
            infer_types=infer_types,
            dtypes=dtypes,
            type_map=type_map,
            prefix=prefix,
            dry_run=True,
            verbose=False,
        )
        # A sample-constant key is also a low-cardinality obs candidate, so keep
        # it out of the obs plan rather than materializing it on every cell.
        sam_keys = set(sam_plan["key"])
        plans = [
            p[~(p["key"].isin(sam_keys) & (p["which"] == "obs"))] for p in plans
        ]
        plans.append(sam_plan)

    plan = pd.concat(plans, ignore_index=True) if plans else pd.DataFrame(
        columns=["which", "key", "dtype", "suggested_action"]
    )
    plan = _drop_spark_case_collisions(plan, prefix=prefix)

    if verbose or dry_run:
        if plan.empty:
            print("promote_suggested: no keys matched — nothing to promote.")
        else:
            print(f"promote_suggested plan ({len(plan)} columns):")
            print(plan.to_string(index=False))

    if dry_run:
        return plan

    return _apply_promotion_plan(sdata, plan, prefix=prefix)


def run(
    spark,
    source: str,
    dest: str,
    *,
    plan: Optional[pd.DataFrame] = None,
    suggested: bool = False,
    fp_ints: Optional[Union[int, List[int]]] = None,
    create_if_not_exists: bool = False,
    join_char: str = ".",
    dest_join_char: Optional[str] = None,
    mode: Optional[str] = None,
    profile_kwargs: Optional[dict] = None,
    prefix: str = "",
):
    """Promote bronze payloads onto dest ``obs`` / ``var`` / ``sam``.

    Same call every day, like :func:`cspray.ingest.run`. Bronze, including
    ``X``, is never rewritten. Table names are ``table_base + join_char +
    slot``, same as ingest. ``join_char`` finds the source tables;
    ``dest_join_char`` names dest (default: ``join_char``). Prefixes may
    be the same when the joiners differ.

        base = f'{catalog}.{schema}'
        stats = cs.ingest.run(spark, path, table_base=base,
                              join_char='.bronze_', create_if_not_exists=True, ...)
        cs.md.run(spark, base, base, join_char='.bronze_', dest_join_char='.md_',
                  create_if_not_exists=True, suggested=True,
                  fp_ints=stats.get('fp_ints'))

    * Dest missing and ``create_if_not_exists=True``: first load. Uses
      ``suggested=True`` or ``plan=`` (leave ``suggested=True`` on the job;
      it is ignored once dest exists). Writes every bronze file.
    * Dest already there: dest's current columns, ``replaceWhere`` for
      ``fp_ints``. No ``fp_ints`` (ingest wrote nothing) is a no-op.
      ``suggested`` / ``plan`` are ignored.
    * Full metadata refresh: drop dest ``obs`` / ``var`` / ``sam`` and call
      again with ``create_if_not_exists=True``. You do not reingest.

    Daily updates match dest columns to payload keys with
    ``_safe_column_name`` (``orig.ident`` → ``orig_ident``), exact name
    only. A dest column ``Intron_inclusion`` is not filled from payload
    ``intron_inclusion``. If you upgrade to a version where
    ``_safe_column_name`` or ``_unique_column_name`` changed how keys
    become dest columns, drop dest metadata tables and let the next run
    recreate them — bronze stays put.

    Parameters
    ----------
    spark : SparkSession
    source, dest : str
        Table prefixes (``table_base`` in ingest / ``to_tables``). May be
        the same string when ``dest_join_char`` differs from ``join_char``.
    plan : pandas.DataFrame, optional
        First-load schema (``which, key, dtype``). Ignored when dest exists.
        Do not pass with ``suggested=True`` on a first load.
    suggested : bool
        First-load recipe: profile bronze and promote recommended keys
        (obs/var plus sample-constant keys onto ``sam``). Ignored when dest
        exists. Default False so an interactive call cannot create dest
        by accident; leave True on a scheduled job with
        ``create_if_not_exists=True``.
    fp_ints : int or list of int, optional
        Files to update when dest exists. Ignored on first load (all bronze
        files are written). None or [] is a no-op if dest already exists.
    create_if_not_exists : bool
        If True and dest obs/var/sam are missing, this run is the first load.
        If dest already exists, the flag is ignored. Default False: missing
        dest is an error.
    join_char : str
        Joiner for **source** table names (same as ingest). Defaults to ``'.'``.
    dest_join_char : str, optional
        Joiner for dest ``obs`` / ``var`` / ``sam``. Defaults to ``join_char``.
        Pass this when source and dest share a prefix (one schema, two stages).
    mode : str, optional
        ``databricks`` or ``delta``. Default databricks.
    profile_kwargs : dict, optional
        Forwarded to :func:`promote_suggested` on first load with
        ``suggested=True``.
    prefix : str
        Prefix used when dest was (or will be) built. Daily matching uses
        the same prefix. Column names, not table names.

    Returns
    -------
    dict
        ``wrote``, ``fp_ints``, ``first_write``.
    """
    if mode is None:
        mode = "databricks"
    if not isinstance(source, str) or not isinstance(dest, str):
        raise TypeError("source and dest must be table-prefix strings")
    if dest_join_char is None:
        dest_join_char = join_char
    _assert_dest_distinct(source, dest, join_char, dest_join_char)

    first_write = _resolve_dest(spark, dest, dest_join_char, mode, create_if_not_exists)
    if first_write and suggested and plan is not None:
        raise ValueError("pass plan= or suggested=True, not both")
    if first_write and not suggested and plan is None:
        raise ValueError(
            "first dest load needs suggested=True or plan= "
            "(create_if_not_exists=True only creates tables)"
        )

    if not first_write:
        ids = _fp_ints_or_none(fp_ints)
        if ids is None:
            return {"wrote": False, "fp_ints": [], "first_write": False}
        dest_sdata = SprayData.from_tables(
            spark, dest, join_char=dest_join_char, mode=mode,
        )
        sdata = _load_source(spark, source, join_char, mode)
        have = {int(r.fp_int) for r in sdata.sam.select("fp_int").collect()}
        unseen = [i for i in ids if i not in have]
        if unseen:
            raise ValueError(f"fp_ints not in source sam: {unseen}")
        _filter_to_fp_ints(sdata, ids)
        _apply_promotion_plan(
            sdata, _dest_plan_from_schema(sdata, dest_sdata, prefix=prefix),
            prefix=prefix,
        )
        for name in _DEST_TABLES:
            setattr(
                sdata,
                name,
                _align_frame_to_dest(getattr(sdata, name), getattr(dest_sdata, name)),
            )
        sdata.to_tables(
            spark,
            table_base=dest,
            join_char=dest_join_char,
            subset=_DEST_TABLES,
            replace_where=fp_int_predicate(ids),
        )
        return {"wrote": True, "fp_ints": ids, "first_write": False}

    sdata = _load_source(spark, source, join_char, mode)
    if suggested:
        promote_suggested(
            sdata,
            which="both",
            promote_sam=True,
            verbose=False,
            profile_kwargs=profile_kwargs,
            prefix=prefix,
        )
    else:
        _apply_promotion_plan(sdata, plan, prefix=prefix)
    sdata.to_tables(
        spark, table_base=dest, join_char=dest_join_char, subset=_DEST_TABLES,
    )
    ids = [int(r.fp_int) for r in sdata.sam.select("fp_int").collect()]
    return {"wrote": True, "fp_ints": ids, "first_write": True}
