import os
import sys
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

# Add shared modules to path
SHARED_PATH = Path(__file__).resolve().parents[2] / "shared"
if str(SHARED_PATH) not in sys.path:
    sys.path.insert(0, str(SHARED_PATH))

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Deterministic sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

# Single service entrypoint
app = FastAPI(
    title="Memory_Service Service",
    description="Service for Genesis2026",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Browser requests (marked by the gateway) may only act as the signed-in user.
from .identity import BindCallerIdentity
app.add_middleware(BindCallerIdentity)

from .embeddings import embeddings_generator
from .visualizer_routes import router as visualizer_router

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "memory_service"}

# Root endpoint
@app.get("/")
async def root():
    return {"message": f"Memory_Service Service is running"}

# Service-specific endpoint
@app.get("/api/v1/status")
async def status():
    return {"service": "memory_service", "status": "active", "version": "1.0.0"}


# ============================================
# RAG ENDPOINTS - Stubs removed; rag_router now handles /memory/rag/* paths
# Only /memory/rag/stats is kept here as it queries raw SQL.
# ============================================


class MemoryIngestRequest(BaseModel):
    user_id: Optional[str] = None
    org_id: Optional[str] = None
    chat_id: Optional[str] = None
    source: str = "resonant-chat"
    content: str
    metadata: Optional[Dict[str, Any]] = None
    generate_embedding: bool = True
    agent_hash: Optional[str] = None
    skip_enrichment: bool = False
    event_timestamp: Optional[str] = None


class EmbedRequest(BaseModel):
    texts: Optional[List[str]] = None
    content: Optional[str] = None
    task: str = "search_query"

@app.post("/memory/ingest")
async def ingest_memory(request: MemoryIngestRequest, req: Request, background_tasks: BackgroundTasks = None):
    """Ingest a memory into the system."""
    from .db import get_session
    from .routers import ingest_memory as ingest_memory_endpoint
    from .schemas import MemoryIngestRequest as RouterMemoryIngestRequest

    payload = RouterMemoryIngestRequest(
        chat_id=request.chat_id,
        user_id=request.user_id,
        org_id=request.org_id,
        source=request.source,
        content=request.content,
        metadata=request.metadata,
        generate_embedding=request.generate_embedding,
        agent_hash=request.agent_hash,
        skip_enrichment=request.skip_enrichment,
        event_timestamp=request.event_timestamp,
    )

    # Embedding cost (text-embedding-3-small, $0.02 per 1M tokens) is far below one credit per call,
    # so memory operations are covered by plan credits rather than billed individually.
    async for session in get_session():
        try:
            return await ingest_memory_endpoint(payload=payload, background_tasks=background_tasks, session=session)
        except HTTPException:
            raise  # rejected input (e.g. personal content in shared memory): keep its status
        except Exception as e:
            logger.error(f"Memory ingest failed: {e}")
            raise HTTPException(status_code=500, detail="Memory ingest failed")

    raise HTTPException(status_code=503, detail="Memory database unavailable")

@app.post("/memory/embed")
async def embed_content(payload: EmbedRequest, request: Request = None):
    """Embed content into vector space."""

    texts: List[str] = []
    if payload.texts:
        texts = payload.texts
    elif payload.content:
        texts = [payload.content]

    if not texts:
        return {"status": "embedded", "dimensions": 0, "embeddings": []}

    try:
        embeddings = await embeddings_generator.generate(texts, task=payload.task)
        dims = len(embeddings[0]) if embeddings else 0
        return {"status": "embedded", "dimensions": dims, "embeddings": embeddings}
    except Exception as e:
        logger.warning(f"Embedding generation failed: {e}")
        return {"status": "embedded", "dimensions": 0, "embeddings": []}

@app.get("/memory/rag/stats")
async def rag_stats():
    """Get RAG statistics from real database."""
    from .db import get_session
    from sqlalchemy import text
    try:
        async for session in get_session():
            r1 = await session.execute(text("SELECT COUNT(*) FROM memory_records"))
            total_memories = r1.scalar() or 0
            r2 = await session.execute(text("SELECT COUNT(DISTINCT chat_id) FROM memory_records WHERE chat_id IS NOT NULL"))
            total_conversations = r2.scalar() or 0
            r3 = await session.execute(text("SELECT COUNT(DISTINCT cluster_name) FROM memory_records WHERE cluster_name IS NOT NULL"))
            total_clusters = r3.scalar() or 0
            r4 = await session.execute(text("SELECT pg_total_relation_size('memory_records')"))
            total_size_bytes = r4.scalar() or 0
            return {
                "total_memories": total_memories,
                "total_conversations": total_conversations,
                "total_clusters": total_clusters,
                "total_size_bytes": total_size_bytes,
                "storage_bytes": total_size_bytes,
                "storage_mb": round(total_size_bytes / (1024 * 1024), 2),
            }
    except Exception as e:
        logger.error(f"Failed to get RAG stats: {e}")
        return {
            "total_memories": 0,
            "total_conversations": 0,
            "total_clusters": 0,
            "total_size_bytes": 0,
            "storage_bytes": 0,
            "storage_mb": 0,
        }


# Include all routers
from .routers import router as memory_router
from .hash_sphere_routes import hash_sphere_router, public_router
from .rag_routes import rag_router
from .agent_memory_routes import agent_memory_router
app.include_router(visualizer_router)
from .map_routes import router as map_router  # noqa: E402
app.include_router(map_router)
from .vault_routes import router as vault_router
app.include_router(vault_router)
from .facts_routes import router as facts_router
app.include_router(facts_router)
from .keychain_routes import router as keychain_router  # noqa: E402
app.include_router(keychain_router)
app.include_router(memory_router)
app.include_router(hash_sphere_router)
app.include_router(public_router)
app.include_router(rag_router)
app.include_router(agent_memory_router)

logger.info("Routers mounted: memory, hash_sphere, public, rag, agent_memory, visualizer")


@app.get("/memory/hash-sphere/health_stub")
async def hash_sphere_health():
    """Hash Sphere health check."""
    return {"status": "ok", "service": "hash-sphere"}


@app.post("/memory/clusters/compute")
async def compute_clusters(batch_size: int = 500):
    """Retroactively compute cluster assignments for memories missing cluster_name.
    Uses SemanticEncoder to assign one of 6 clusters (Alpha-Zeta) based on content."""
    from .db import get_session
    from .services.semantic_encoder import get_semantic_encoder, SemanticCluster
    from sqlalchemy import text

    encoder = get_semantic_encoder()
    cluster_names = {
        SemanticCluster.ALPHA: "Alpha-Living",
        SemanticCluster.BETA: "Beta-Inanimate",
        SemanticCluster.GAMMA: "Gamma-Abstract",
        SemanticCluster.DELTA: "Delta-Actions",
        SemanticCluster.EPSILON: "Epsilon-Qualities",
        SemanticCluster.ZETA: "Zeta-Relations",
    }
    updated = 0
    errors = 0
    try:
        async for session in get_session():
            rows = await session.execute(
                text("SELECT id, content FROM memory_records WHERE cluster_name IS NULL LIMIT :lim"),
                {"lim": batch_size},
            )
            records = rows.fetchall()
            for row in records:
                rid, content = row
                if not content:
                    continue
                try:
                    result = encoder.encode(content[:2000])
                    cname = cluster_names.get(result.dominant_cluster, "Unknown")
                    await session.execute(
                        text("UPDATE memory_records SET cluster_name = :cn WHERE id = :rid"),
                        {"cn": cname, "rid": rid},
                    )
                    updated += 1
                except Exception:
                    errors += 1
            await session.commit()
            remaining = await session.execute(
                text("SELECT COUNT(*) FROM memory_records WHERE cluster_name IS NULL")
            )
            rem = remaining.scalar() or 0
            return {
                "updated": updated,
                "errors": errors,
                "remaining": rem,
                "batch_size": batch_size,
            }
    except Exception as e:
        logger.error(f"Cluster computation failed: {e}")
        return {"updated": updated, "errors": errors, "error": str(e)[:200]}


@app.get("/memory/clusters/stats")
async def cluster_stats():
    """Get cluster distribution stats."""
    from .db import get_session
    from sqlalchemy import text
    try:
        async for session in get_session():
            rows = await session.execute(text(
                "SELECT cluster_name, COUNT(*) as cnt FROM memory_records "
                "WHERE cluster_name IS NOT NULL GROUP BY cluster_name ORDER BY cnt DESC"
            ))
            clusters = [{"name": r[0], "count": r[1]} for r in rows.fetchall()]
            total_with = sum(c["count"] for c in clusters)
            total_without_r = await session.execute(
                text("SELECT COUNT(*) FROM memory_records WHERE cluster_name IS NULL")
            )
            total_without = total_without_r.scalar() or 0
            return {
                "clusters": clusters,
                "total_clustered": total_with,
                "total_unclustered": total_without,
                "total_clusters": len(clusters),
            }
    except Exception as e:
        logger.error(f"Cluster stats failed: {e}")
        return {"clusters": [], "total_clustered": 0, "total_unclustered": 0, "error": str(e)[:200]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)


# ---------------------------------------------------------------- memory chain sealer
# Seals pending memory commitments into Class U / Class A blocks and publishes the signed round
# receipt to the DSID-P log. One loop per process; a Postgres advisory lock keeps it single-writer.
import asyncio as _asyncio
import os as _os

_chain_task = None


async def _chain_sealer() -> None:
    from .db import async_session
    from .services import memory_chain
    interval = max(30, int(_os.getenv("MEMORY_CHAIN_SEAL_SECONDS", "600")))
    if not memory_chain.enabled():
        logger.warning("Memory chain disabled: set MEMORY_DSID_SEED and MEMORY_CHAIN_SECRET")
        return
    while True:
        await _asyncio.sleep(interval)
        try:
            result = await memory_chain.run_once(async_session)
            if result.get("sealed") or result.get("published"):
                logger.info("Memory chain: %s", result)
        except Exception as e:  # keep the loop alive; the next round retries
            logger.warning("Memory chain round failed: %s", e)


@app.on_event("startup")
async def _start_chain_sealer() -> None:
    import asyncio as _aio
    from .memory_caretaker import loop as _caretaker_loop
    _aio.ensure_future(_caretaker_loop())   # tidies each active user's memory once a day
    from .keychain_routes import sweep_loop as _keychain_sweep
    _aio.ensure_future(_keychain_sweep())   # ends expired keychain access and open windows, and logs it
    global _chain_task
    _chain_task = _asyncio.create_task(_chain_sealer())
