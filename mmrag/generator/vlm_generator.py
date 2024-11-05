"""
VLM-based answer generation with retrieved context.

Takes a query + retrieved documents (text/image) and generates a grounded answer.
"""

import logging
from typing import List, Dict, Optional, Any

logger = logging.getLogger(__name__)


def format_context(
    retrieved: List[Dict],
    include_images: bool = True,
    max_text_chars: int = 500,
    max_items: int = 3,
) -> Dict:
    """
    Format retrieved results into context for the VLM.

    Returns:
        dict with "text_context" and "context_images"
    """
    text_parts = []
    context_images = []

    for i, item in enumerate(retrieved[:max_items]):
        if "text" in item or "caption" in item:
            text = item.get("text") or item.get("caption") or ""
            text = text[:max_text_chars]
            text_parts.append(f"[Source {i+1}]: {text}")

        if include_images and "image" in item:
            context_images.append(item["image"])

        if include_images and "image_path" in item:
            try:
                from PIL import Image
                img = Image.open(item["image_path"]).convert("RGB")
                context_images.append(img)
            except Exception as e:
                logger.warning(f"Could not load image {item['image_path']}: {e}")

    return {
        "text_context": "\n".join(text_parts),
        "context_images": context_images,
    }


class VLMGenerator:
    """
    Generates answers using a VLM conditioned on retrieved context.

    Supports LLaVA, InstructBLIP, and Phi-3-vision style models.
    The prompt format adapts based on how many context images there are.
    """

    PROMPT_TEMPLATE_TEXT_ONLY = (
        "Context information:\n{context}\n\n"
        "Question: {question}\n\n"
        "Based on the context, please answer concisely.\n"
        "Answer:"
    )

    PROMPT_TEMPLATE_WITH_IMAGE = (
        "You are given a question and some retrieved context.\n"
        "Context: {context}\n"
        "Question: {question}\n"
        "Answer based on the image(s) and context:"
    )

    def __init__(
        self,
        model_name: str = "llava-hf/llava-1.5-7b-hf",
        device: str = "cpu",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ):
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._processor = None

    def _load_model(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        logger.info(f"Loading VLM: {self.model_name}")
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = LlavaForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if "cuda" in self.device else torch.float32,
            device_map=self.device,
        ).eval()

    def generate(
        self,
        question: str,
        retrieved: List[Dict],
        query_image: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Generate an answer given a question and retrieved context.

        Args:
            question: The user question.
            retrieved: List of retrieved items (from HybridRetriever).
            query_image: Optional PIL image from the original query.

        Returns:
            dict with 'answer', 'prompt', 'n_context_items'
        """
        self._load_model()
        import torch

        ctx = format_context(retrieved)
        text_context = ctx["text_context"]
        context_images = ctx["context_images"]

        all_images = []
        if query_image is not None:
            all_images.append(query_image)
        all_images.extend(context_images)

        if all_images:
            # build prompt with image tokens
            image_tokens = " ".join(["<image>"] * len(all_images))
            prompt = (
                f"USER: {image_tokens}\n"
                f"{self.PROMPT_TEMPLATE_WITH_IMAGE.format(context=text_context, question=question)}\n"
                "ASSISTANT:"
            )
        else:
            prompt = self.PROMPT_TEMPLATE_TEXT_ONLY.format(
                context=text_context, question=question
            )

        if all_images:
            inputs = self._processor(
                text=prompt,
                images=all_images,
                return_tensors="pt",
                padding=True,
            ).to(self.device)
        else:
            inputs = self._processor(
                text=prompt,
                return_tensors="pt",
            ).to(self.device)

        gen_kwargs = {"max_new_tokens": self.max_new_tokens, "do_sample": False}
        if self.temperature > 0:
            gen_kwargs.update({"do_sample": True, "temperature": self.temperature})

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0, input_len:]
        answer = self._processor.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        return {
            "answer": answer,
            "prompt": prompt,
            "n_context_items": len(retrieved),
            "n_context_images": len(context_images),
        }
