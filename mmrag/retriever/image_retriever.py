"""
Image-based retrieval using CLIP or SigLIP visual encoders.

Given a query (image or text), retrieve the most relevant images from the index.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class ImageRetriever:
    """
    Retrieve images using dense visual embeddings.

    Supports query-by-image and query-by-text (using a CLIP-style model).

    Args:
        encoder_name: CLIP/SigLIP model to use for encoding.
        index: Pre-built FaissIndex, or None to build lazily.
        device: 'cpu' or 'cuda'.
    """

    SUPPORTED_ENCODERS = [
        "openai/clip-vit-base-patch32",
        "openai/clip-vit-large-patch14",
        "google/siglip-base-patch16-224",
        "google/siglip-so400m-patch14-384",
    ]

    def __init__(
        self,
        encoder_name: str = "openai/clip-vit-base-patch32",
        index=None,
        device: str = "cpu",
    ):
        self.encoder_name = encoder_name
        self.device = device
        self._index = index
        self._model = None
        self._processor = None

    def _load_encoder(self):
        if self._model is not None:
            return
        try:
            from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoProcessor
        except ImportError:
            raise ImportError("transformers is required: pip install transformers")

        import torch
        logger.info(f"Loading encoder: {self.encoder_name}")

        if "siglip" in self.encoder_name.lower():
            self._model = AutoModel.from_pretrained(self.encoder_name).to(self.device)
            self._processor = AutoProcessor.from_pretrained(self.encoder_name)
        else:
            self._model = CLIPModel.from_pretrained(self.encoder_name).to(self.device)
            self._processor = CLIPProcessor.from_pretrained(self.encoder_name)
        self._model.eval()

    def encode_images(self, images: List) -> np.ndarray:
        """
        Encode a list of PIL images into L2-normalized embeddings.

        Returns:
            [N, D] float32 array
        """
        self._load_encoder()
        import torch

        inputs = self._processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            if hasattr(self._model, "get_image_features"):
                feats = self._model.get_image_features(**inputs)
            else:
                feats = self._model.vision_model(**inputs).pooler_output

        feats = feats.cpu().float().numpy()
        norms = np.linalg.norm(feats, axis=-1, keepdims=True)
        return feats / np.where(norms == 0, 1.0, norms)

    def encode_text(self, texts: List[str]) -> np.ndarray:
        """
        Encode text queries into the same embedding space as images.
        """
        self._load_encoder()
        import torch

        inputs = self._processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            if hasattr(self._model, "get_text_features"):
                feats = self._model.get_text_features(**inputs)
            else:
                feats = self._model.text_model(**inputs).pooler_output

        feats = feats.cpu().float().numpy()
        norms = np.linalg.norm(feats, axis=-1, keepdims=True)
        return feats / np.where(norms == 0, 1.0, norms)

    def build_index(
        self,
        images: List,
        metadata: Optional[List[Dict]] = None,
        batch_size: int = 32,
    ):
        """Build the retrieval index from a list of images."""
        from ..indexing import FaissIndex

        all_embeds = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            embeds = self.encode_images(batch)
            all_embeds.append(embeds)
            if i % (batch_size * 10) == 0:
                logger.info(f"Indexed {i + len(batch)}/{len(images)} images")

        all_embeds = np.concatenate(all_embeds, axis=0)

        # infer dim from first batch
        self._index = FaissIndex(dim=all_embeds.shape[1])
        self._index.add(all_embeds, metadata)
        logger.info(f"Built image index with {len(self._index)} entries")

    def retrieve(
        self,
        query: Union[str, object],  # str for text query, PIL.Image for image query
        k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        Retrieve top-k images matching the query.

        Args:
            query: text string or PIL Image.
            k: number of results.
            score_threshold: minimum cosine similarity score.
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        if isinstance(query, str):
            embed = self.encode_text([query])[0]
        else:
            embed = self.encode_images([query])[0]

        return self._index.search(embed, k=k, score_threshold=score_threshold)

    def save_index(self, path: Union[str, Path]):
        if self._index is None:
            raise RuntimeError("No index to save.")
        self._index.save(path)

    def load_index(self, path: Union[str, Path]):
        from ..indexing import FaissIndex
        self._index = FaissIndex.load(path)
        logger.info(f"Loaded image index from {path} ({len(self._index)} entries)")


def batch_encode_images(retriever: ImageRetriever, image_paths, batch_size=16):
    """
    Encode images from disk in batches, handling load errors gracefully.

    Returns:
        (embeddings, valid_paths) — skips images that fail to open.
    """
    from PIL import Image
    import numpy as np

    valid_paths = []
    all_embeds = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        batch_images = []
        batch_valid = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                batch_images.append(img)
                batch_valid.append(p)
            except Exception:
                pass  # skip broken images

        if batch_images:
            embeds = retriever.encode_images(batch_images)
            all_embeds.append(embeds)
            valid_paths.extend(batch_valid)

    if not all_embeds:
        return np.zeros((0, retriever._index.dim if retriever._index else 768)), []
    return np.concatenate(all_embeds, axis=0), valid_paths
