"""
Text-based retrieval using dense embeddings (BGE, E5, etc.).

Meant to complement image retrieval — sometimes you want to pull in
relevant text passages (e.g. figure captions, document sections) that
go with the retrieved images.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class TextRetriever:
    """
    Dense text retrieval using sentence transformers or similar models.

    Default model is BGE-small for a good speed/quality tradeoff.
    """

    def __init__(
        self,
        encoder_name: str = "BAAI/bge-small-en-v1.5",
        index=None,
        device: str = "cpu",
        normalize: bool = True,
    ):
        self.encoder_name = encoder_name
        self.device = device
        self.normalize = normalize
        self._index = index
        self._model = None

    def _load_encoder(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.encoder_name, device=self.device)
            logger.info(f"Loaded SentenceTransformer: {self.encoder_name}")
        except ImportError:
            # fallback to transformers
            logger.info("sentence-transformers not found, using transformers directly")
            from transformers import AutoTokenizer, AutoModel
            import torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.encoder_name)
            self._hf_model = AutoModel.from_pretrained(self.encoder_name).to(self.device).eval()
            self._model = "hf_fallback"

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode a list of texts into dense vectors."""
        self._load_encoder()

        if self._model == "hf_fallback":
            return self._encode_hf(texts, batch_size)

        # SentenceTransformer path
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > 100,  # show progress for large corpora
        )
        return np.array(embeddings, dtype=np.float32)

    def _encode_hf(self, texts: List[str], batch_size: int) -> np.ndarray:
        import torch
        all_embeds = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = self._tokenizer(
                batch, padding=True, truncation=True,
                max_length=512, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                out = self._hf_model(**enc)
            # mean pooling
            mask = enc["attention_mask"].unsqueeze(-1).float()
            embeds = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
            if self.normalize:
                embeds = embeds / embeds.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            all_embeds.append(embeds.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)

    def build_index(
        self,
        texts: List[str],
        metadata: Optional[List[Dict]] = None,
        batch_size: int = 64,
    ):
        """Build a retrieval index from a corpus of texts."""
        from ..indexing import FaissIndex

        logger.info(f"Encoding {len(texts)} texts...")
        embeddings = self.encode(texts, batch_size=batch_size)

        if metadata is None:
            metadata = [{"text": t} for t in texts]

        self._index = FaissIndex(dim=embeddings.shape[1])
        self._index.add(embeddings, metadata)
        logger.info(f"Built text index with {len(self._index)} entries")

    def retrieve(
        self,
        query: str,
        k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict]:
        if self._index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        query_embed = self.encode([query])[0]
        return self._index.search(query_embed, k=k, score_threshold=score_threshold)

    def save_index(self, path: Union[str, Path]):
        if self._index is None:
            raise RuntimeError("No index to save.")
        self._index.save(path)

    def load_index(self, path: Union[str, Path]):
        from ..indexing import FaissIndex
        self._index = FaissIndex.load(path)
