"""
mm-rag-toolkit: multimodal retrieval-augmented generation utilities.
"""

__version__ = "0.2.1"

from .retriever import ImageRetriever, TextRetriever, HybridRetriever
from .generator import VLMGenerator
from .indexing import FaissIndex
