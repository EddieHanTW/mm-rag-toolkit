"""
Document QA pipeline: answer questions about a document with images.

Workflow:
  1. Index document text passages and extracted images
  2. For each question, retrieve relevant passages + images
  3. Feed retrieved context to a VLM to generate an answer
  4. Evaluate faithfulness and F1

This is a simplified demo — real document parsing would use something
like pymupdf or unstructured.io to extract text and images.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("doc_qa")


DEMO_PASSAGES = [
    {
        "text": "The transformer architecture consists of an encoder and decoder. "
                "The encoder processes the input sequence while the decoder generates the output.",
        "source": "paper_section_1",
    },
    {
        "text": "Self-attention allows each token to attend to all other tokens in the sequence. "
                "The attention score is computed as the dot product of query and key vectors.",
        "source": "paper_section_2",
    },
    {
        "text": "Vision-language models extend transformers to handle image inputs by "
                "encoding images into patch embeddings that are concatenated with text tokens.",
        "source": "paper_section_3",
    },
    {
        "text": "Retrieval-augmented generation (RAG) improves factual accuracy by "
                "conditioning the LLM on retrieved passages at inference time.",
        "source": "paper_section_4",
    },
    {
        "text": "Token pruning reduces computational cost by removing less informative tokens "
                "from the sequence before passing them through deeper transformer layers.",
        "source": "paper_section_5",
    },
]

DEMO_QA = [
    {"question": "What is self-attention?", "answer": "dot product of query and key vectors"},
    {"question": "How do VLMs handle images?", "answer": "encode images into patch embeddings"},
    {"question": "What does RAG stand for?", "answer": "Retrieval-augmented generation"},
]


def run_demo():
    try:
        from mmrag import TextRetriever, VLMGenerator
        from mmrag.eval import evaluate_retrieval, evaluate_generation
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        return

    # build text index
    texts = [p["text"] for p in DEMO_PASSAGES]
    metadata = [{"text": p["text"], "source": p["source"], "index": i}
                for i, p in enumerate(DEMO_PASSAGES)]

    retriever = TextRetriever(device="cpu")
    retriever.build_index(texts, metadata=metadata)

    # evaluate retrieval
    logger.info("Running retrieval evaluation...")
    retrieval_results = []
    for qa in DEMO_QA:
        hits = retriever.retrieve(qa["question"], k=3)
        retrieved_ids = [h.get("index", -1) for h in hits]
        # for demo, assume answer is in passage index 0 (simplified)
        retrieval_results.append({
            "retrieved_ids": retrieved_ids,
            "relevant_ids": [0, 1, 2],  # simplified ground truth
        })

    ret_metrics = evaluate_retrieval(retrieval_results)
    logger.info(f"Retrieval metrics: {ret_metrics}")

    # generation (only run if transformers model is available)
    logger.info("Checking for VLM availability...")
    try:
        import transformers
        generator = VLMGenerator(max_new_tokens=50)
        predictions, ground_truths, contexts = [], [], []

        for qa in DEMO_QA:
            hits = retriever.retrieve(qa["question"], k=2)
            result = generator.generate(qa["question"], hits)
            predictions.append(result["answer"])
            ground_truths.append(qa["answer"])
            contexts.append("\n".join([h.get("text", "") for h in hits]))
            logger.info(f"Q: {qa['question']}")
            logger.info(f"A: {result['answer']}")

        gen_metrics = evaluate_generation(predictions, ground_truths, contexts)
        logger.info(f"Generation metrics: {gen_metrics}")

    except Exception as e:
        logger.warning(f"Skipping generation demo: {e}")

    logger.info("Demo complete.")


if __name__ == "__main__":
    run_demo()
