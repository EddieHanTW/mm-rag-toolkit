# mm-rag-toolkit

A lightweight toolkit for building and evaluating multimodal retrieval-augmented generation (RAG) pipelines.

Built this mostly for my own research — I kept rewriting the same retrieval/eval boilerplate for different projects, so I factored it out into something reusable.

---

## what it does

- **Image retrieval** via CLIP/SigLIP embeddings + FAISS index
- **Text retrieval** via BGE/E5 sentence embeddings + FAISS index
- **Hybrid retrieval** combining both modalities (RRF or score fusion)
- **VLM generation** conditioned on retrieved context (LLaVA-compatible)
- **Evaluation** — Recall@k, MRR, MAP for retrieval; F1 + faithfulness for generation

## install

```bash
pip install -r requirements.txt
```

For GPU support, replace `faiss-cpu` with `faiss-gpu`.

## quick example

```python
from mmrag import ImageRetriever, HybridRetriever, VLMGenerator
from PIL import Image

# build image index
retriever = ImageRetriever(encoder_name="openai/clip-vit-base-patch32")
images = [Image.open(p) for p in image_paths]
retriever.build_index(images, metadata=[{"path": str(p)} for p in image_paths])

# retrieve
results = retriever.retrieve("a diagram of a neural network architecture", k=5)

# generate answer
generator = VLMGenerator(model_name="llava-hf/llava-1.5-7b-hf")
answer = generator.generate(
    question="What architecture does this diagram show?",
    retrieved=results,
    query_image=Image.open("query.png"),
)
print(answer["answer"])
```

## project layout

```
mmrag/
  retriever/
    image_retriever.py    # CLIP/SigLIP image retrieval
    text_retriever.py     # dense text retrieval (BGE, E5)
    hybrid_retriever.py   # RRF + score fusion
  generator/
    vlm_generator.py      # context-conditioned VLM generation
  indexing/
    faiss_index.py        # thin FAISS wrapper with metadata
  eval/
    metrics.py            # retrieval + generation metrics
examples/
  basic_usage.py
  document_qa.py
```

## evaluation

```python
from mmrag.eval import evaluate_retrieval, evaluate_generation

# retrieval
ret_metrics = evaluate_retrieval(results, k_values=[1, 5, 10])
# → {"MRR": 0.82, "MAP": 0.75, "Recall@5": 0.91, ...}

# generation
gen_metrics = evaluate_generation(predictions, ground_truths, contexts)
# → {"avg_f1": 0.68, "avg_faithfulness": 0.74}
```

## notes

- The `HybridRetriever` uses RRF by default, which I've found to be more robust than score fusion when the retrieval scores aren't well-calibrated across modalities
- For production use you'd probably want async retrieval and batching; this toolkit is optimized for research iteration speed
- Image retrieval quality heavily depends on the encoder — `siglip-so400m` is significantly better than `clip-vit-base` but requires more memory

---

*v0.2.1 — added hybrid retriever and generation eval*

## Changelog

- v0.2.1: Added FaissIndex to top-level exports, added `merge_indices` utility
- v0.2.0: Added SigLIP support, multi-image context generation
- v0.1.0: Initial release
