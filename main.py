import asyncio
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import duckdb
import gradio as gr
import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel

# ── Config ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

HF_BUCKET_BASE = os.environ.get(
    "ICMR_HF_BUCKET_BASE",
    "https://huggingface.co/buckets/Zadosint556/Inddatainonefile-bucket/resolve",
).rstrip("/")
DATA_FILE = os.environ.get("ICMR_DATA_FILE", f"{HF_BUCKET_BASE}/users_data.parquet")

PARALLELISM = int(os.environ.get("ICMR_PARALLEL", "2"))
THREADS_PER_CONN = int(os.environ.get("ICMR_THREADS_PER_CONN", "2"))
DUPLICATE_CAP = 2

# Real schema from the bucket
REAL_COLUMNS = ["mobile", "name", "fname", "address", "alt", "circle", "id", "email"]

# Derived columns we expose from `address` (bang-delimited):
#   address = house!street!area!city!state!pincode
DERIVED_COLUMNS = ["state", "pincode", "city"]

# Searchable fields: real + derived
SEARCH_FIELDS = REAL_COLUMNS + DERIVED_COLUMNS

# Number-like fields (used for exact number search + dedup)
NUMBER_FIELDS = ["mobile", "alt"]

# ── DuckDB Connection Pool ──────────────────────────────────────────────────
_conns: list[duckdb.DuckDBPyConnection] = []
_conns_lock = threading.Lock()
_thread_local = threading.local()
pool = ThreadPoolExecutor(max_workers=PARALLELISM, thread_name_prefix="duck")

_COLUMNS: list[str] = list(REAL_COLUMNS)


def _new_conn() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET home_directory='/tmp'")
    con.execute("SET extension_directory='/tmp/duckdb_extensions'")
    con.execute("INSTALL parquet; LOAD parquet;")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET http_timeout=300000")
    con.execute("SET http_keep_alive=true")
    con.execute("SET enable_http_metadata_cache=true")
    con.execute(f"SET threads = {THREADS_PER_CONN}")
    # The view exposes derived address fields via SQL
    con.execute(f"""
        CREATE OR REPLACE VIEW people AS
        SELECT
            mobile,
            name,
            fname,
            address,
            alt,
            circle,
            id,
            email,
            TRY_CAST(split_part(address, '!', 5) AS VARCHAR) AS state,
            TRY_CAST(split_part(address, '!', 6) AS VARCHAR) AS pincode,
            TRY_CAST(split_part(address, '!', 4) AS VARCHAR) AS city
        FROM read_parquet('{DATA_FILE}')
    """)
    return con


def _thread_id() -> int:
    tid = getattr(_thread_local, "id", None)
    if tid is None:
        with _conns_lock:
            tid = len(_conns)
            _thread_local.id = tid
    return tid


def _get_conn() -> duckdb.DuckDBPyConnection:
    ident = _thread_id()
    with _conns_lock:
        while len(_conns) <= ident:
            _conns.append(_new_conn())
    return _conns[ident]


def _discover_columns() -> list[str]:
    global _COLUMNS
    try:
        con = _get_conn()
        rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{DATA_FILE}')").fetchall()
        cols = [r[0] for r in rows]
        if cols:
            _COLUMNS = cols
        return _COLUMNS
    except Exception as e:
        print(f"[discover] failed: {e}")
        return _COLUMNS


# ── Dedup & Connected Records ───────────────────────────────────────────────
def _person_key(row: dict) -> tuple:
    for f in NUMBER_FIELDS:
        v = str(row.get(f) or "").strip()
        if v:
            return (f, v)
    return (str(row.get("name") or "").strip(), str(row.get("fname") or "").strip())


def _connected_numbers(row: dict) -> list[dict]:
    connected, seen = [], set()
    for field in NUMBER_FIELDS:
        raw = row.get(field)
        if raw is None:
            continue
        value = str(raw).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        connected.append({"field": field, "value": value})
    return connected


def _cap_duplicates(rows: list[dict]) -> list[dict]:
    seen: dict[tuple, int] = {}
    out = []
    for r in rows:
        k = _person_key(r)
        n = seen.get(k, 0)
        if n < DUPLICATE_CAP:
            seen[k] = n + 1
            record = dict(r)
            record["connected_numbers"] = _connected_numbers(record)
            out.append(record)
    return out


# ── Search Logic ────────────────────────────────────────────────────────────
def _run_field_search(field: str, value: str, mode: str, limit: int) -> dict:
    if field not in SEARCH_FIELDS:
        raise ValueError(f"Unknown field: {field}")
    v = value.replace("'", "''")

    if mode == "exact":
        sql = f"SELECT * FROM people WHERE {field} = '{v}' LIMIT {limit * DUPLICATE_CAP + 20}"
    elif mode == "contains":
        v2 = v.replace("%", r"\%").replace("_", r"\_")
        sql = (
            f"SELECT * FROM people WHERE {field} ILIKE '%{v2}%' ESCAPE '\\' "
            f"LIMIT {limit * DUPLICATE_CAP + 20}"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    con = _get_conn()
    rows = con.execute(sql).fetchall()
    cols = [d[0] for d in con.description]
    results = _cap_duplicates([dict(zip(cols, r)) for r in rows])[:limit]
    return {"field": field, "value": value, "mode": mode, "count": len(results), "results": results}


def _unified_search(q: str, limit: int = 10) -> dict:
    q = q.strip()
    if not q:
        return {"query": q, "searched_fields": [], "count": 0, "results": []}

    is_num = q.isdigit() and len(q) >= 10
    all_rows, searched = [], []

    if is_num:
        for field in NUMBER_FIELDS:
            r = _run_field_search(field, q, "exact", limit)
            if r["results"]:
                all_rows.extend(r["results"])
                searched.append(field)
                if len(all_rows) >= limit:
                    break
    else:
        # Name search — partial, on name and fname
        for field in ("name", "fname"):
            r = _run_field_search(field, q, "contains", limit)
            if r["results"]:
                all_rows.extend(r["results"])
                searched.append(field)
                if len(all_rows) >= limit:
                    break

    all_rows = _cap_duplicates(all_rows)[:limit]
    return {"query": q, "searched_fields": searched, "count": len(all_rows), "results": all_rows}


# ── FastAPI ─────────────────────────────────────────────────────────────────
fastapi_app = FastAPI(title="ICMR + HITEK Search API")


@fastapi_app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    return Response(
        content=json.dumps({"error": repr(exc)}, indent=2),
        status_code=500,
        media_type="application/json",
    )


class BatchRequest(BaseModel):
    queries: list[dict[str, Any]]
    limit: int = 10


@fastapi_app.get("/")
def root():
    return {
        "app": "ICMR + HITEK Search API",
        "data_file": DATA_FILE,
        "columns": _COLUMNS,
        "derived_columns": DERIVED_COLUMNS,
        "docs": "/docs",
        "developer": "@maybealive | @techno_telex",
    }


@fastapi_app.get("/health")
def health():
    return {"status": "ok", "data_file": DATA_FILE, "columns": _COLUMNS}


@fastapi_app.get("/debug")
def debug():
    out = {"data_file": DATA_FILE, "columns": _COLUMNS, "derived": DERIVED_COLUMNS}
    try:
        con = _get_conn()
        out["conn"] = "ok"
    except Exception as e:
        out["conn_error"] = repr(e)
        return out
    try:
        out["schema"] = con.execute(f"DESCRIBE SELECT * FROM people").fetchall()
    except Exception as e:
        out["schema_error"] = repr(e)
    try:
        out["sample"] = con.execute("SELECT * FROM people LIMIT 1").fetchall()
        out["sample_columns"] = [d[0] for d in con.description]
    except Exception as e:
        out["sample_error"] = repr(e)
    return out


@fastapi_app.get("/search")
async def search(
    q: str | None = Query(None),
    mobile: str | None = Query(None),
    field: str | None = Query(None),
    mode: str = Query("exact"),
    limit: int = Query(10, ge=1, le=1000),
    pretty: bool = Query(True),
):
    q_val = (q or mobile or "").strip()
    if not q_val:
        raise HTTPException(422, "Provide q or mobile")
    loop = asyncio.get_running_loop()
    if field:
        data = await loop.run_in_executor(pool, _run_field_search, field, q_val, mode, limit)
    else:
        data = await loop.run_in_executor(pool, _unified_search, q_val, limit)
    result = {"success": bool(data["count"]), **data, "number": q_val, "total": data["count"]}
    content = json.dumps(result, indent=2 if pretty else None, ensure_ascii=False)
    return Response(content=content, media_type="application/json")


@fastapi_app.post("/search/parallel")
async def search_parallel(req: BatchRequest):
    if not req.queries:
        raise HTTPException(400, "queries must not be empty")
    if len(req.queries) > 50:
        raise HTTPException(400, "max 50 queries per batch")
    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(
            pool, _run_field_search,
            item.get("field", "mobile"),
            item.get("value", ""),
            item.get("mode", "exact"),
            max(1, min(int(item.get("limit", req.limit)), 1000)),
        )
        for item in req.queries
    ]
    results = await asyncio.gather(*tasks)
    return Response(
        content=json.dumps({"searches": len(req.queries), "results": list(results)},
                           indent=2, ensure_ascii=False),
        media_type="application/json",
    )


# ── Pinger ──────────────────────────────────────────────────────────────────
async def pinger():
    port = os.getenv("PORT", "8000")
    url = f"http://localhost:{port}/health"
    async with httpx.AsyncClient(timeout=10) as client:
        while True:
            await asyncio.sleep(120)
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    print(f"[Pinger] Unexpected status: {resp.status_code}")
            except Exception as e:
                print(f"[Pinger] Error: {e}")


@fastapi_app.on_event("startup")
async def startup_event():
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(pool, lambda: _get_conn().execute("SELECT 1").fetchall())
        print("[startup] DuckDB connection warmed")
        cols = await loop.run_in_executor(pool, _discover_columns)
        print(f"[startup] columns: {cols}")
    except Exception as e:
        print(f"[startup] warmup failed: {e}")
    asyncio.create_task(pinger())


# ── Gradio UI ───────────────────────────────────────────────────────────────
def format_result(row: dict) -> str:
    lines = []
    for field in SEARCH_FIELDS:
        val = row.get(field, "")
        if val:
            lines.append(f"**{field}:** {val}")
    cn = row.get("connected_numbers", [])
    if cn:
        nums = ", ".join(f"{c['field']}={c['value']}" for c in cn)
        lines.append(f"**connected:** {nums}")
    return "\n\n".join(lines)


def search_ui(query: str, limit: int) -> str:
    if not query or not query.strip():
        return "⚠️ Kuch toh search karo — phone, name, ya address daalo."
    q = query.strip()
    try:
        data = _unified_search(q, int(limit))
    except Exception as e:
        return f"❌ Error: {str(e)}"

    count, results = data["count"], data["results"]
    searched = ", ".join(data.get("searched_fields", []))
    if not results:
        return f"🔍 **Query:** `{q}`\n**Searched:** {searched}\n\n❌ **No data found**."

    header = f"🔍 **Query:** `{q}`  |  **Found:** {count} results  |  **Searched:** {searched}\n\n---\n\n"
    parts = [f"### Result {i}\n{format_result(row)}" for i, row in enumerate(results, 1)]
    return header + "\n\n---\n\n".join(parts)


def build_ui():
    with gr.Blocks(title="ICMR Search API") as demo:
        gr.Markdown("# 🔍 ICMR + HITEK Search API", elem_classes="main-title")
        gr.Markdown("Search records — mobile, name, alternate, address fields", elem_classes="subtitle")

        with gr.Row():
            with gr.Column(scale=3):
                query_input = gr.Textbox(
                    label="Search Query",
                    placeholder="Mobile number (10 digit) or name daalo...",
                    lines=1,
                )
            with gr.Column(scale=1):
                limit_slider = gr.Slider(minimum=1, maximum=50, value=10, step=1, label="Max Results")

        search_btn = gr.Button("🔍 Search", variant="primary", size="lg")
        output = gr.Markdown(label="Results")

        search_btn.click(fn=search_ui, inputs=[query_input, limit_slider], outputs=output)
        query_input.submit(fn=search_ui, inputs=[query_input, limit_slider], outputs=output)

        gr.Markdown("---")
        with gr.Accordion("📡 API Info", open=False):
            gr.Markdown(f"""
**Endpoints** (via FastAPI):
- `GET /search?q=<number or name>` — Unified search
- `GET /search?q=<value>&field=mobile&mode=exact` — Field-specific
- `GET /search?q=<part>&field=name&mode=contains` — Partial name
- `GET /health` — Health check
- `GET /debug` — Schema diagnostic
- `GET /docs` — Swagger UI

**Columns:** {', '.join(SEARCH_FIELDS)}

**Data file:** `{DATA_FILE}`

**Source:** [HF Bucket](https://huggingface.co/buckets/Zadosint556/Inddatainonefile-bucket)
            """)

        gr.Markdown(
            "---\n"
            "<div class='footer'>"
            "👨‍💻 **Developer:** @maybealive  |  📢 **VPS:** @techno_telex"
            "</div>",
            elem_classes="footer",
        )

    return demo


demo = build_ui()
app = gr.mount_gradio_app(fastapi_app, demo, path="/")