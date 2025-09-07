# backend/api_server.py  (robust percentile-intersection backend, fixed to_pandas)
import os
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import pyarrow.dataset as ds
import pyarrow.parquet as pq

# ---------- Config ----------
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "lcor_web.parquet")
LAT_FIELD = "latitude"
LON_FIELD = "longitude"
ID_FIELDS = ["pointid"]
# Add/adjust to match your numeric columns
NUMERIC_FIELDS = ["technical_average", "environmental_average", "LCOR-B"]
KEEP_COLUMNS = [LAT_FIELD, LON_FIELD] + ID_FIELDS + NUMERIC_FIELDS

# ---------- Models ----------
class SchemaOut(BaseModel):
    fields: List[str]
    latitude_field: str
    longitude_field: str
    numeric_fields: List[str]
    count: int
    data_path: str

class VarFilter(BaseModel):
    name: str
    top_pct: int            # e.g. 20 (Top 20%)
    higher_is_better: bool  # True => keep >= threshold, else <= threshold

class FilterRequest(BaseModel):
    variables: List[VarFilter]
    min_lat: Optional[float] = None
    max_lat: Optional[float] = None
    min_lon: Optional[float] = None
    max_lon: Optional[float] = None
    limit: int = 20000
    sample: int = 100

# ---------- App ----------
app = FastAPI(title="Points API", version="3.2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in prod
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Helpers ----------
def _ensure_file():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Parquet not found at: {DATA_PATH}")

def _dataset() -> ds.Dataset:
    _ensure_file()
    return ds.dataset(DATA_PATH, format="parquet")

def _schema_and_count():
    _ensure_file()
    pqf = pq.ParquetFile(DATA_PATH)
    fields = list(pqf.schema.names)
    total_rows = sum(pqf.metadata.row_group(i).num_rows for i in range(pqf.metadata.num_row_groups))
    return fields, int(total_rows)

def _json_safe(df: pd.DataFrame) -> JSONResponse:
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.astype(object).where(pd.notnull(df), None)
    return JSONResponse(content=jsonable_encoder(df.to_dict(orient="records")))

def _coerce_numeric(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return s[np.isfinite(s)]

def _compute_threshold(series: pd.Series, top_pct: int, higher_is_better: bool) -> float:
    vals = _coerce_numeric(series)
    if vals.empty:
        raise HTTPException(400, detail="Selected column has no numeric values after coercion.")
    q = 100 - top_pct if higher_is_better else top_pct
    return float(np.percentile(vals, q))

# ---------- Endpoints ----------
@app.get("/health")
def health():
    try:
        _ensure_file()
        return {"status": "ok", "data_path": DATA_PATH}
    except Exception as e:
        return {"status": "error", "detail": str(e), "data_path": DATA_PATH}

@app.get("/schema", response_model=SchemaOut)
def schema():
    try:
        fields, total = _schema_and_count()
    except Exception as e:
        raise HTTPException(500, detail=f"Failed to read parquet metadata: {e}")
    if LAT_FIELD not in fields or LON_FIELD not in fields:
        raise HTTPException(400, detail=f"Data must have '{LAT_FIELD}' and '{LON_FIELD}'. Columns: {fields}")
    numeric_in_data = [c for c in NUMERIC_FIELDS if c in fields]
    return SchemaOut(
        fields=fields,
        latitude_field=LAT_FIELD,
        longitude_field=LON_FIELD,
        numeric_fields=numeric_in_data,
        count=total,
        data_path=DATA_PATH,
    )

@app.post("/filter_points")
def filter_points(req: FilterRequest):
    """
    Return only points that pass ALL percentile filters (AND intersection).
    Robust: reads only needed columns, coerces numerics, filters in pandas.
    """
    if not req.variables:
        return JSONResponse(content=[])

    try:
        dataset = _dataset()
        names = set(dataset.schema.names)
        for col in (LAT_FIELD, LON_FIELD):
            if col not in names:
                raise HTTPException(400, detail=f"Missing '{col}' in data.")

        # Build columns to read (lat/lon + id + all variables requested)
        requested_vars = [vf.name for vf in req.variables if vf.name in names]
        if len(requested_vars) != len(req.variables):
            missing = [vf.name for vf in req.variables if vf.name not in names]
            raise HTTPException(400, detail=f"Missing columns: {missing}")

        keep = [c for c in set([LAT_FIELD, LON_FIELD] + ID_FIELDS + requested_vars) if c in names]

        # Optional bbox first (Arrow filter) to shrink what we read
        expr = None
        if None not in (req.min_lat, req.max_lat, req.min_lon, req.max_lon):
            expr = (
                (ds.field(LAT_FIELD) >= req.min_lat) &
                (ds.field(LAT_FIELD) <= req.max_lat) &
                (ds.field(LON_FIELD) >= req.min_lon) &
                (ds.field(LON_FIELD) <= req.max_lon)
            )

        table = dataset.to_table(columns=keep, filter=expr)
        df = table.to_pandas()  # <-- FIXED: no types_mapper

        if df.empty:
            return JSONResponse(content=[])

        # Coerce lat/lon and drop invalid rows
        df[LAT_FIELD] = pd.to_numeric(df[LAT_FIELD], errors="coerce")
        df[LON_FIELD] = pd.to_numeric(df[LON_FIELD], errors="coerce")
        df = df[df[LAT_FIELD].between(-90, 90) & df[LON_FIELD].between(-180, 180)]
        if df.empty:
            return JSONResponse(content=[])

        # Compute thresholds from values (after coercion)
        thresholds = {}
        for vf in req.variables:
            col = vf.name
            thr = _compute_threshold(df[col], vf.top_pct, vf.higher_is_better)
            thresholds[col] = (thr, vf.higher_is_better)

        # Apply intersection (AND)
        mask = pd.Series(True, index=df.index)
        for col, (thr, hib) in thresholds.items():
            col_vals = _coerce_numeric(df[col])
            cond = (col_vals >= thr) if hib else (col_vals <= thr)
            cond = cond.reindex(df.index, fill_value=False)  # non-numeric -> False
            mask &= cond

        df = df[mask]
        if df.empty:
            return JSONResponse(content=[])

        # Downsample then cap
        if req.sample > 1 and len(df) > 0:
            df = df.iloc[::req.sample, :]
        if req.limit and len(df) > req.limit:
            df = df.head(req.limit)

        return _json_safe(df)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, detail=f"Server error: {e}")
