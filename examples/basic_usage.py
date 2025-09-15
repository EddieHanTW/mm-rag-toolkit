"""
Minimal example: build an image index and query it.

Assumes you have some images in a directory.
"""

from pathlib import Path
from PIL import Image
import numpy as np

from mmrag import ImageRetriever, FaissIndex


def main():
    # --- Step 1: collect some images ---
    image_dir = Path("example_images")
    if not image_dir.exists():
        print("Creating dummy images for demo...")
        image_dir.mkdir()
        for i in range(20):
            img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
            img.save(image_dir / f"img_{i:03d}.jpg")

    image_paths = list(image_dir.glob("*.jpg"))
    images = [Image.open(p).convert("RGB") for p in image_paths]
    metadata = [{"path": str(p), "filename": p.name} for p in image_paths]

    # --- Step 2: build the index ---
    retriever = ImageRetriever(encoder_name="openai/clip-vit-base-patch32", device="cpu")
    retriever.build_index(images, metadata=metadata, batch_size=8)
    print(f"Index built with {len(image_paths)} images.")

    # --- Step 3: retrieve by text ---
    query = "a photo of a cat"
    results = retriever.retrieve(query, k=3)
    print(f"\nTop 3 results for query: '{query}'")
    for r in results:
        print(f"  score={r['score']:.3f}  path={r.get('path', 'N/A')}")

    # --- Step 4: save and reload ---
    retriever.save_index("demo_index/")
    print("\nIndex saved to demo_index/")

    retriever2 = ImageRetriever(encoder_name="openai/clip-vit-base-patch32", device="cpu")
    retriever2.load_index("demo_index/")
    results2 = retriever2.retrieve(query, k=3)
    print(f"Reloaded index, top result score: {results2[0]['score']:.3f}")


if __name__ == "__main__":
    main()

# --- Alternative: save index to disk ---
# retriever.save_index("my_index_dir/")
# retriever2 = ImageRetriever(encoder_name="openai/clip-vit-base-patch32")
# retriever2.load_index("my_index_dir/")
