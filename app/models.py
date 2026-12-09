"""Memory Service Models - Full old backend compatibility.

Includes:
- MemoryRecord: Basic memory storage
- MemoryEmbedding: Vector embeddings for similarity search
- MemoryChunk: Chunked memory for long documents
- MemoryAnchor: Key memory points with Hash Sphere coordinates
- ResonanceCluster: Grouped memories by resonance
"""
from datetime import datetime
import uuid

from sqlalchemy import Boolean, Column, DateTime, Float, Index, Integer, String, Text, JSON
from sqlalchemy.dialects.postgresql import UUID, ARRAY, TSVECTOR
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector

from .db import Base

# Native embedding dimension (MiniLM-L6-v2). All embeddings are normalized to
# this dimension so pgvector's <=> cosine operator works on a fixed-width column.
EMBEDDING_DIM = 384


class MemoryRecord(Base):
    """Basic memory storage with full Hash Sphere coordinate system."""
    __tablename__ = "memory_records"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=True)  # Multi-tenant
    source = Column(String(64), nullable=False)  # chat, workflow, cognitive, etc.
    content = Column(Text, nullable=False)
    content_hash = Column(String(64), index=True, nullable=True)
    
    # ========== HASH SPHERE COORDINATE SYSTEM ==========
    
    # Layer 2: Hash Generation
    hash = Column(String(255), index=True, nullable=True)  # Unique resonance hash
    meaning_hash = Column(String(64), nullable=True)  # Semantic meaning hash
    energy_hash = Column(String(64), nullable=True)  # Emotional intensity hash
    spin_hash = Column(String(64), nullable=True)  # Direction/intent hash
    
    # Layer 3: Universe ID
    universe_id = Column(String(64), index=True, nullable=True)  # SHA-256 universe ID
    
    # Layer 5: Cartesian Coordinates (3D semantic space)
    xyz_x = Column(Float, nullable=True)  # X coordinate
    xyz_y = Column(Float, nullable=True)  # Y coordinate
    xyz_z = Column(Float, nullable=True)  # Z coordinate
    
    # Hyperspherical Coordinates
    sphere_r = Column(Float, nullable=True)  # Radius (should be ~1 for unit sphere)
    sphere_phi = Column(Float, nullable=True)  # Latitude in radians
    sphere_theta = Column(Float, nullable=True)  # Longitude in radians
    
    # Layer 6: Resonance Scoring
    resonance_score = Column(Float, nullable=True)  # R(h) = sin(a·x) + cos(b·y) + tan(c·z)
    normalized_resonance = Column(Float, nullable=True)  # Normalized to 0-1
    
    # Anchor Energy
    anchor_energy = Column(Float, nullable=True)  # E_j(s) = exp(-β·||s - A_j||²)
    
    # Spin Vector (semantic rotation)
    spin_x = Column(Float, nullable=True)
    spin_y = Column(Float, nullable=True)
    spin_z = Column(Float, nullable=True)
    spin_magnitude = Column(Float, nullable=True)
    
    # Semantic Components
    meaning_score = Column(Float, nullable=True)  # Content richness score
    intensity_score = Column(Float, nullable=True)  # Emotional intensity
    sentiment_score = Column(Float, nullable=True)  # Positive/negative sentiment
    
    # Cluster Assignment
    cluster_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    cluster_name = Column(String(255), nullable=True)
    cluster_distance = Column(Float, nullable=True)
    
    # ========== END HASH SPHERE FIELDS ==========
    
    # Shared agent support
    agent_hash = Column(String(64), index=True, nullable=True)
    
    # Full coordinates as JSON (for backward compatibility)
    hash_sphere_coords = Column(JSON, nullable=True)  # Full HashSphereCoordinates dict
    
    # BM25 full-text search
    search_tsv = Column(TSVECTOR, nullable=True)

    extra_metadata = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    __table_args__ = (
        Index("ix_memory_records_search_tsv", "search_tsv", postgresql_using="gin"),
    )


class MemoryFact(Base):
    """Atomic facts extracted from memories by an LLM at ingest (Tier 2).

    A fact is a subject-attribute-value triple ("user | name | Louie") with a
    natural-language form, a confidence, and a lifecycle status. Contradiction
    detection supersedes an older fact when a newer one asserts a different
    value for the same (user, entity, attribute).
    """
    __tablename__ = "memory_facts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    memory_id = Column(UUID(as_uuid=True), index=True, nullable=True)  # source memory
    user_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    agent_hash = Column(String(64), index=True, nullable=True)

    fact = Column(Text, nullable=False)            # natural-language statement
    entity = Column(String(255), index=True, nullable=True)   # subject, e.g. "user"
    attribute = Column(String(255), index=True, nullable=True)  # predicate, e.g. "name"
    value = Column(Text, nullable=True)            # object, e.g. "Louie"
    confidence = Column(Float, default=0.5)

    status = Column(String(16), default="active", index=True)  # active | superseded | unconfirmed | rejected
    # Time: when the fact was SAID (the message's time) vs when it is TRUE in the world (from the words, e.g. "since
    # March", "until 2023"). A fact replaced by a newer one gets valid_to = the newer one's valid_from (or said_at).
    said_at = Column(DateTime(timezone=True), nullable=True)
    valid_from = Column(DateTime(timezone=True), nullable=True)
    valid_to = Column(DateTime(timezone=True), nullable=True)
    source_quote = Column(Text, nullable=True)   # the exact words the fact comes from (checked against the message)
    superseded_by = Column(UUID(as_uuid=True), nullable=True)   # fact that replaced this

    fact_hash = Column(String(64), index=True, nullable=True)   # dedup key
    extra_metadata = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    __table_args__ = (
        Index("ix_memory_facts_user_entity_attr", "user_id", "entity", "attribute"),
    )


class MemoryEdge(Base):
    """Self-organizing mesh edge (RFC-0002 Wave 3c) — associative link between two
    memories. "Fire together, wire together": co-retrieved memories reinforce their
    edge; edges decay with age; strong edges enable associative recall.

    Undirected — stored with src_id < dst_id (string order) for dedup.
    """
    __tablename__ = "memory_edges"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    agent_hash = Column(String(64), index=True, nullable=True)

    src_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    dst_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    weight = Column(Float, default=0.1)
    coretrieval_count = Column(Integer, default=1)
    last_reinforced = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ix_memory_edges_pair", "user_id", "src_id", "dst_id", unique=True),
    )


class MemoryEmbedding(Base):
    """Store embeddings for vector similarity search."""
    __tablename__ = "memory_embeddings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    memory_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    embedding = Column(Vector(EMBEDDING_DIM), nullable=False)  # native pgvector column
    model = Column(String(64), default="all-MiniLM-L6-v2")
    dimensions = Column(Integer, default=EMBEDDING_DIM)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class MemoryChunk(Base):
    """Chunked memory for long documents."""
    __tablename__ = "memory_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    memory_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class MemoryAnchor(Base):
    """Memory anchor - key memory points extracted from conversations and code.
    
    Ported from old backend: ResonantGraphAIV0.1/backend/fastapi_app/models/governance/resonant_chat.py
    
    Note: Hash Sphere is immutable - data cannot be deleted once hashed.
    Use is_archived to hide anchors instead of deleting them.
    """
    __tablename__ = "memory_anchors"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    chat_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    message_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    
    # Anchor content
    anchor_text = Column(Text, nullable=False)  # The anchor text/key phrase
    anchor_hash = Column(String(255), index=True, nullable=False)  # Hash of anchor
    context = Column(Text, default="")  # Context around the anchor
    importance_score = Column(Float, default=0.5)  # Importance (0-1)
    
    # Hash Sphere 3D coordinates
    xyz_x = Column(Float, nullable=True)
    xyz_y = Column(Float, nullable=True)
    xyz_z = Column(Float, nullable=True)
    
    # Type discrimination
    anchor_type = Column(String(50), index=True, default="chat")  # chat, code, function, pattern
    
    # Archive flag - Hash Sphere is immutable, use this to hide anchors
    is_archived = Column(Boolean, default=False, index=True)  # Archived anchors won't be loaded
    archived_at = Column(DateTime(timezone=True), nullable=True)  # When it was archived
    
    # Code-specific fields (optional, NULL for chat anchors)
    file_path = Column(String(500), index=True, nullable=True)
    function_name = Column(String(255), index=True, nullable=True)
    language = Column(String(50), nullable=True)  # python, typescript, etc.
    line_range = Column(JSON, nullable=True)  # {start: int, end: int}
    code_snippet = Column(Text, nullable=True)  # Full code snippet
    
    # Deterministic Anchor Universes (Phase 2)
    universe_id = Column(String(32), index=True, nullable=True)
    deterministic = Column(Boolean, default=False)
    seed_hash = Column(String(64), nullable=True)  # Hash of seed (not the seed itself)
    
    # Shared agent support
    agent_hash = Column(String(64), index=True, nullable=True)
    
    extra_metadata = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class ResonanceCluster(Base):
    """Resonance cluster - grouped memories by resonance.
    
    Ported from old backend: ResonantGraphAIV0.1/backend/fastapi_app/models/governance/resonant_chat.py
    """
    __tablename__ = "resonance_clusters"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    
    cluster_name = Column(String(255), nullable=False)
    cluster_hash = Column(String(255), index=True, nullable=False)
    anchor_ids = Column(JSON, default=list)  # List of anchor IDs
    resonance_score = Column(Float, default=0.0)  # Overall cluster resonance
    personality_traits = Column(JSON, default=dict)  # Personality traits
    
    extra_metadata = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


# ---------------------------------------------------------------- memory chain (RFC-0002 Wave 4)
# Dual-class, append-only commitment chains. Class U: one chain per user. Class A: one chain per
# agent (its shared, collective memory). Commitments hold hashes only; chain keys are HMACs of the
# owner id, so nothing here or in the public log identifies a person. See services/memory_chain.py.

class MemoryChainEntry(Base):
    """One memory's commitment, waiting for (or sealed into) a block of its chain."""
    __tablename__ = "memory_chain_entries"

    memory_id = Column(UUID(as_uuid=True), primary_key=True)
    chain_class = Column(String(1), nullable=False)          # "U" or "A"
    chain_key = Column(String(64), nullable=False)           # HMAC(secret, class:owner id), hex
    commitment = Column(JSON, nullable=False)                # canonical fields the leaf hashes
    leaf = Column(String(64), nullable=False)                # RFC 6962 leaf hash, hex
    block_id = Column(Integer, nullable=True, index=True)    # NULL until sealed
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (Index("ix_memory_chain_entries_pending", "chain_class", "chain_key", "block_id"),)


class MemoryChainBlock(Base):
    """A hash-linked block of one chain: Merkle root over its entries' leaves."""
    __tablename__ = "memory_chain_blocks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    chain_class = Column(String(1), nullable=False)
    chain_key = Column(String(64), nullable=False)
    height = Column(Integer, nullable=False)
    prev_hash = Column(String(64), nullable=True)            # previous block of the same chain
    merkle_root = Column(String(64), nullable=False)
    size = Column(Integer, nullable=False)
    block_hash = Column(String(64), nullable=False, unique=True)
    batch_id = Column(Integer, nullable=True, index=True)
    sealed_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (Index("ux_memory_chain_blocks_chain_height", "chain_class", "chain_key", "height", unique=True),)


class MemoryChainBatch(Base):
    """One sealing round: Merkle root over its blocks, signed as a DSID-P receipt and published."""
    __tablename__ = "memory_chain_batches"

    id = Column(Integer, primary_key=True, autoincrement=True)
    merkle_root = Column(String(64), nullable=False)
    block_count = Column(Integer, nullable=False)
    entry_count = Column(Integer, nullable=False)
    receipt_seq = Column(Integer, nullable=False, unique=True)
    receipt_id = Column(String(128), nullable=False)
    statement = Column(JSON, nullable=False)                 # the signed receipt
    log_index = Column(Integer, nullable=True)               # position in the DSID-P log once published
    published_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
