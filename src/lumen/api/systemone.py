"""Pure Project LUMEN /systemone API Endpoints & Standalone Handler.

Provides high-throughput, pure deterministic invariant execution of `/systemone` payloads:
- Single-Question MCQ (JevBench & Decision Index format)
- Multi-Question Batched Invariants
- Context-Free & Counterfactual Mutation Evaluation
- Pluggable FastAPI APIRouter or zero-dependency ASGI Application for upstream deployment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from ..core.decision_engine import LumenDecisionEngine, normalize_systemone_payload

# Global shared or lazily initialized decision engine instance
_GLOBAL_ENGINE: LumenDecisionEngine | None = None


def get_global_engine() -> LumenDecisionEngine | None:
    """Return the active global LumenDecisionEngine instance if initialized."""
    return _GLOBAL_ENGINE


def set_global_engine(engine: LumenDecisionEngine) -> None:
    """Set the active global LumenDecisionEngine instance."""
    global _GLOBAL_ENGINE
    _GLOBAL_ENGINE = engine


def execute_systemone(
    payload: dict[str, Any],
    engine: LumenDecisionEngine | None = None,
) -> dict[str, Any]:
    """Execute a pure `/systemone` invariant reasoning request.

    Args:
        payload: Dictionary containing `context`, `question`, and `options` (or structured battery item).
        engine: Optional explicit LumenDecisionEngine. If None, uses active global engine.

    Returns:
        JSON-serializable dictionary with decision, winner hypothesis, confidence, and telemetry.
    """
    eng = engine or _GLOBAL_ENGINE
    if eng is None:
        raise RuntimeError(
            "LumenDecisionEngine is not initialized. Pass `engine=...` to `execute_systemone` "
            "or initialize one via `lumen.api.systemone.set_global_engine(engine)`."
        )
    return eng.execute_systemone(payload)


# ---------------------------------------------------------------------------
# FastAPI Router (if FastAPI is available in the environment)
# ---------------------------------------------------------------------------
try:
    from fastapi import APIRouter, HTTPException, Request, Response
    from fastapi.responses import JSONResponse

    router = APIRouter(tags=["LUMEN SystemOne"])

    @router.post("/systemone")
    @router.post("/api/systemone")
    async def post_systemone(request: Request) -> JSONResponse:
        """Execute a System 1 invariant decision over candidate hypotheses."""
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}")

        try:
            result = execute_systemone(body)
            return JSONResponse(content=result, status_code=200)
        except RuntimeError as rerr:
            raise HTTPException(status_code=503, detail=str(rerr))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/systemone/health")
    @router.get("/api/systemone/health")
    async def get_systemone_health() -> dict[str, Any]:
        """Health and readiness check for the LUMEN /systemone engine."""
        ready = _GLOBAL_ENGINE is not None
        return {
            "status": "ready" if ready else "uninitialized",
            "device": _GLOBAL_ENGINE.device if ready else None,
            "pous_count": _GLOBAL_ENGINE.bank1000.num_probes if (ready and _GLOBAL_ENGINE.bank1000) else 0,
            "loaded_cartridges": [c["id"] for c in _GLOBAL_ENGINE.get_loaded_cartridges()] if ready else [],
        }

    @router.get("/systemone/cartridges")
    @router.get("/api/systemone/cartridges")
    async def get_systemone_cartridges() -> dict[str, Any]:
        """List all available and loaded LUMEN domain cartridges."""
        if _GLOBAL_ENGINE is None:
            raise HTTPException(status_code=503, detail="LumenDecisionEngine is not initialized.")
        return {
            "available": _GLOBAL_ENGINE.list_cartridges(),
            "loaded": _GLOBAL_ENGINE.get_loaded_cartridges(),
        }

    @router.post("/systemone/cartridges/load")
    @router.post("/api/systemone/cartridges/load")
    async def post_load_cartridge(request: Request) -> dict[str, Any]:
        """Dynamically load a LUMEN domain cartridge by `cartridge_id` or `path`."""
        if _GLOBAL_ENGINE is None:
            raise HTTPException(status_code=503, detail="LumenDecisionEngine is not initialized.")
        body = await request.json()
        cid = body.get("cartridge_id") or body.get("id") or body.get("path")
        if not cid:
            raise HTTPException(status_code=400, detail="Missing 'cartridge_id' or 'path' in request body.")
        try:
            status = _GLOBAL_ENGINE.load_cartridge(cid)
            return {"status": "loaded", "cartridge": status, "loaded_cartridges": _GLOBAL_ENGINE.get_loaded_cartridges()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/systemone/cartridges/unload")
    @router.post("/api/systemone/cartridges/unload")
    async def post_unload_cartridge(request: Request) -> dict[str, Any]:
        """Dynamically unload a LUMEN domain cartridge by `cartridge_id` (or `all=True`)."""
        if _GLOBAL_ENGINE is None:
            raise HTTPException(status_code=503, detail="LumenDecisionEngine is not initialized.")
        body = await request.json()
        if body.get("all"):
            return _GLOBAL_ENGINE.unload_all_cartridges()
        cid = body.get("cartridge_id") or body.get("id")
        if not cid:
            raise HTTPException(status_code=400, detail="Missing 'cartridge_id' in request body.")
        return _GLOBAL_ENGINE.unload_cartridge(str(cid))

    HAS_FASTAPI = True

except ImportError:
    router = None  # type: ignore[assignment]
    HAS_FASTAPI = False


# ---------------------------------------------------------------------------
# Pure Standard ASGI Application (Zero framework dependencies)
# ---------------------------------------------------------------------------
async def systemone_asgi_app(scope: dict[str, Any], receive: Callable, send: Callable) -> None:
    """Lightweight ASGI application for mounting `/systemone` directly without web frameworks."""
    if scope["type"] != "http":
        return

    path = scope.get("path", "")
    method = scope.get("method", "GET").upper()

    if method == "GET" and path in ("/health", "/systemone/health", "/api/systemone/health"):
        ready = _GLOBAL_ENGINE is not None
        body = json.dumps({
            "status": "ready" if ready else "uninitialized",
            "device": _GLOBAL_ENGINE.device if ready else None,
        }).encode("utf-8")
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})
        return

    if method == "POST" and path in ("/systemone", "/api/systemone"):
        chunks = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        raw_body = b"".join(chunks).decode("utf-8")
        try:
            data = json.loads(raw_body) if raw_body else {}
            result = execute_systemone(data)
            status_code = 200
        except Exception as exc:
            result = {"error": str(exc)}
            status_code = 400

        body = json.dumps(result).encode("utf-8")
        await send({"type": "http.response.start", "status": status_code, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})
        return

    # Not found
    await send({"type": "http.response.start", "status": 404, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": b"Not Found"})


def create_systemone_app(engine: LumenDecisionEngine | None = None) -> Any:
    """Create and return an ASGI/FastAPI application for `/systemone`."""
    if engine is not None:
        set_global_engine(engine)

    if HAS_FASTAPI:
        from fastapi import FastAPI
        app = FastAPI(
            title="Project LUMEN SystemOne API",
            description="Pure Deterministic Invariant Reasoning & Batched Hypothesis Engine",
            version="0.2.0",
        )
        if router:
            app.include_router(router)
        return app

    return systemone_asgi_app


__all__ = [
    "execute_systemone",
    "get_global_engine",
    "set_global_engine",
    "create_systemone_app",
    "systemone_asgi_app",
    "router",
    "HAS_FASTAPI",
]
