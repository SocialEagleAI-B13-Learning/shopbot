"""ShopBot product knowledge graph (Neo4j, with in-memory fallback)."""
from app.knowledge_graph.service import KnowledgeGraph, make_backend, open_graph

__all__ = ["KnowledgeGraph", "make_backend", "open_graph"]
