from __future__ import annotations

import csv
import gc
import io
import json
import math
import os
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Optional, Tuple

from flask import Flask, Response, jsonify, request, send_file

# Local imports (same folder)
from tree import api_feasible_test_tree
from graph import api_feasible_test_graph


# ============================================================
# Flask app
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)


# ============================================================
# Shared state (initialized in __main__)
#
# IMPORTANT (macOS / Windows): multiprocessing uses "spawn".
# Never create Manager/Process at import time.
# ============================================================

CTX = None
MANAGER = None

STATUS = None           # Manager.dict
PUBLIC_POINTS = None    # Manager.list
FULL_POINTS = None      # Manager.list
STOP_EVENT = None       # multiprocessing.Event
SHARED_LOCK = None      # Manager.RLock

JOB_PROCESS = None      # multiprocessing.Process


def _make_status_dict() -> Dict[str, Any]:
    return {
        "running": False,
        "done": False,
        "error": None,
        "started_at": None,
        "ended_at": None,
        "mode": None,
    }


def init_shared_state() -> None:
    """Initialize multiprocessing shared objects (safe to call multiple times)."""
    global CTX, MANAGER, STATUS, PUBLIC_POINTS, FULL_POINTS, STOP_EVENT, SHARED_LOCK

    if STATUS is not None:
        return

    from multiprocessing import get_context

    CTX = get_context("spawn")
    MANAGER = CTX.Manager()
    SHARED_LOCK = MANAGER.RLock()

    STATUS = MANAGER.dict(_make_status_dict())
    PUBLIC_POINTS = MANAGER.list()
    FULL_POINTS = MANAGER.list()
    STOP_EVENT = CTX.Event()


def require_shared() -> Tuple[Any, Any, Any, Any, Any]:
    """Return shared objects; initialize if needed."""
    if STATUS is None:
        init_shared_state()
    return STATUS, PUBLIC_POINTS, FULL_POINTS, STOP_EVENT, SHARED_LOCK


# ============================================================
# Utilities
# ============================================================

def _reset_job_state() -> None:
    status, pub, full, stop_event, lock = require_shared()
    with lock:
        pub[:] = []
        full[:] = []
        status.update(_make_status_dict())


def to_jsonable(obj: Any) -> Any:
    """Convert arbitrary objects to JSON-serializable structures."""
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    try:
        return to_jsonable(vars(obj))
    except Exception:
        return str(obj)


def _json_str(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), ensure_ascii=False)


def _normalize_time(mode: str, n: int, m: int, elapsed_ms: Optional[float]) -> Optional[float]:
    """Normalized time helps verify the complexity curve visually."""
    if elapsed_ms is None:
        return None
    if n <= 0:
        return None
    if mode == "tree":
        # Expected O(n): elapsed_ms / n should be ~ constant
        return elapsed_ms / float(n)
    # Expected O(m^2 * n * log n)
    if m <= 0:
        return None
    ln = math.log2(max(2, n))
    denom = (float(m) ** 2) * float(n) * ln
    if denom <= 0:
        return None
    return elapsed_ms / denom


# ============================================================
# Background worker (separate process)
# ============================================================

def _runner(
    params: Dict[str, Any],
    status_proxy,
    public_points_proxy,
    full_points_proxy,
    stop_event,
    lock_proxy,
) -> None:
    """Benchmark loop executed in a separate process (reduces UI/polling noise)."""
    try:
        mode = str(params.get("mode", "tree")).lower().strip()
        if mode not in ("tree", "graph"):
            raise ValueError("mode must be 'tree' or 'graph'")

        # Toggle: record heavy witness/instance fields for ALL points (can be huge)
        # Accept both UI names: Record_ALL_INFO (requested) and record_all_info.
        record_all_info = bool(params.get("Record_ALL_INFO", False) or params.get("record_all_info", False))

        # "Complexity verification" presets: dlam=0 is strongly recommended.
        n0 = int(params.get("n0", 2000 if mode == "tree" else 30))
        lam0 = float(params.get("lam0", 8.0))
        dn = int(params.get("dn", 1000 if mode == "tree" else 10))
        dlam = float(params.get("dlam", 0.0))

        iters = int(params.get("iters", 20))
        repeats = int(params.get("repeats", 100))
        statistic = str(params.get("statistic", "median")).lower().strip()
        seed_base = int(params.get("seed_base", 0))

        # Graph-only
        extra_edges = int(params.get("extra_edges", 10))
        early_stop = bool(params.get("early_stop", False))  # False => scan all edge pairs (worst-case)

        # Instance generation parameters
        min_weight = int(params.get("min_weight", 1))
        max_weight = int(params.get("max_weight", 1))
        min_edge_len = int(params.get("min_edge_len", 1))
        max_edge_len = int(params.get("max_edge_len", 3))

        # Optional UI pacing
        sleep_ms = int(params.get("sleep_ms", 0))

        with lock_proxy:
            status_proxy.update({
                "running": True,
                "done": False,
                "error": None,
                "started_at": time.time(),
                "ended_at": None,
                "mode": mode,
            })

        # Make GC behavior more predictable between points.
        # (Timing wrappers already disable GC inside the measured window.)
        if hasattr(gc, "freeze"):
            try:
                gc.freeze()
            except Exception:
                pass

        for i in range(iters):
            if stop_event.is_set():
                break

            n = n0 + i * dn
            lam = lam0 + i * dlam
            seed = seed_base + i

            if mode == "tree":
                res = api_feasible_test_tree(
                    n=n,
                    lam=lam,
                    min_weight=min_weight,
                    max_weight=max_weight,
                    min_edge_len=min_edge_len,
                    max_edge_len=max_edge_len,
                    seed=seed,
                    repeats=repeats,
                    statistic=statistic,
                )
                m = int(res.get("n", n)) - 1
            else:
                # Keep m ~ n for complexity verification
                max_edges = n + max(0, extra_edges)
                res = api_feasible_test_graph(
                    n=n,
                    MAX_EDGES=max_edges,
                    lam=lam,
                    min_weight=min_weight,
                    max_weight=max_weight,
                    min_edge_len=min_edge_len,
                    max_edge_len=max_edge_len,
                    seed=seed,
                    repeats=repeats,
                    statistic=statistic,
                    early_stop=early_stop,
                )
                m = int(res.get("m", max_edges))

            elapsed_ms = res.get("elapsed_ms", None)
            if isinstance(elapsed_ms, float) and math.isnan(elapsed_ms):
                elapsed_ms = None
            if elapsed_ms is not None:
                elapsed_ms = float(elapsed_ms)

            nn = int(res.get("n", n))
            norm = _normalize_time(mode, nn, m, elapsed_ms)

            # --- Full point (stored for export / debugging)
            full_point: Dict[str, Any] = {
                "i": i,
                "mode": mode,
                "n": nn,
                "m": m,
                "lambda": float(res.get("lambda", lam)),
                "feasible": bool(res.get("feasible", False)),
                "elapsed_ms": elapsed_ms,
                "normalized": norm,
                "statistic": statistic,
                "repeats": repeats,
                "seed": seed,
                "early_stop": early_stop if mode == "graph" else None,
                "Record_ALL_INFO": record_all_info,
            }

            # Only record these heavy fields when the toggle is enabled.
            if record_all_info:
                full_point.update({
                    "edges": res.get("edges", []),
                    "pairs": res.get("pairs", []),
                    "q1": res.get("q1", None),
                    "q2": res.get("q2", None),
                    "cover1": res.get("cover1", []),
                    "cover2": res.get("cover2", []),
                })

            # Public point (lightweight, for live chart)
            public_point = {
                "i": i,
                "n": nn,
                "lambda": full_point["lambda"],
                "elapsed_ms": elapsed_ms,
                "normalized": norm,
                "feasible": full_point["feasible"],
            }

            with lock_proxy:
                full_points_proxy.append(full_point)
                public_points_proxy.append(public_point)

            if sleep_ms > 0:
                time.sleep(sleep_ms / 1000.0)

        with lock_proxy:
            status_proxy["running"] = False
            status_proxy["done"] = True
            status_proxy["ended_at"] = time.time()

    except Exception as e:
        with lock_proxy:
            status_proxy["running"] = False
            status_proxy["done"] = True
            status_proxy["ended_at"] = time.time()
            status_proxy["error"] = f"{type(e).__name__}: {e}"


# ============================================================
# Routes
# ============================================================

@app.get("/")
def index() -> Response:
    # Static HTML (no Jinja needed)
    return send_file(os.path.join(BASE_DIR, "index.html"))


@app.post("/start")
def start() -> Response:
    global JOB_PROCESS
    status, pub, full, stop_event, lock = require_shared()
    payload = request.get_json(silent=True) or {}

    with lock:
        if bool(status.get("running")):
            return jsonify({"ok": False, "error": "A job is already running"}), 400
        _reset_job_state()
        stop_event.clear()
        status["mode"] = str(payload.get("mode", "tree")).lower().strip()

        from multiprocessing import Process

        JOB_PROCESS = Process(
            target=_runner,
            args=(payload, status, pub, full, stop_event, lock),
            daemon=True,
        )
        JOB_PROCESS.start()

    return jsonify({"ok": True})


@app.post("/stop")
def stop() -> Response:
    status, pub, full, stop_event, lock = require_shared()
    stop_event.set()
    return jsonify({"ok": True})


@app.get("/status")
def status() -> Response:
    status, pub, full, stop_event, lock = require_shared()
    with lock:
        st = dict(status)
        cnt = len(pub)
    return jsonify({"ok": True, "status": st, "count": cnt})


@app.get("/points")
def points() -> Response:
    """Incremental points fetch: /points?from=<cursor>"""
    status, pub, full, stop_event, lock = require_shared()
    start = int(request.args.get("from", "0"))
    with lock:
        total = len(pub)
        pts = list(pub)[start:]
    return jsonify({"ok": True, "total": total, "points": pts})


@app.get("/export.csv")
def export_csv() -> Response:
    """Export all points as CSV.

    Columns required by user:
      mode, n, m, lambda, feasible, elapsed_ms, edges, pairs, q1, q2, cover1, cover2

    Note: edges/pairs/cover* are stored only when Record_ALL_INFO is enabled.
          If disabled, they will export as [] / null defaults.
    """
    status, pub, full, stop_event, lock = require_shared()
    output = io.StringIO()
    writer = csv.writer(output)

    header = [
        "mode",
        "n",
        "m",
        "lambda",
        "feasible",
        "elapsed_ms",

        "repeats",
        "statistic",
        "seed",
        "early_stop",

        "edges",
        "pairs",
        "q1",
        "q2",
        "cover1",
        "cover2",
    ]
    writer.writerow(header)

    with lock:
        rows = list(full)

    for p in rows:
        writer.writerow([
            p.get("mode"),
            p.get("n"),
            p.get("m"),
            p.get("lambda"),
            p.get("feasible"),
            p.get("elapsed_ms"),

            p.get("repeats"),
            p.get("statistic"),
            p.get("seed"),
            p.get("early_stop"),

            _json_str(p.get("edges", [])),
            _json_str(p.get("pairs", [])),
            _json_str(p.get("q1", None)),
            _json_str(p.get("q2", None)),
            _json_str(p.get("cover1", [])),
            _json_str(p.get("cover2", [])),
        ])

    csv_text = output.getvalue()
    output.close()

    # UTF-8 BOM helps Excel/macOS Numbers display UTF-8 cleanly.
    bom = "\ufeff"
    resp = Response(bom + csv_text, mimetype="text/csv; charset=utf-8")
    resp.headers["Content-Disposition"] = "attachment; filename=results.csv"
    return resp


def main() -> None:
    init_shared_state()
    # Important: avoid Flask reloader spawning extra processes
    app.run(host="0.0.0.0", port=5008, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    from multiprocessing import freeze_support, set_start_method

    freeze_support()
    try:
        set_start_method("spawn")
    except RuntimeError:
        # start method already set
        pass

    main()
