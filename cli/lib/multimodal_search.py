from PIL import Image
import os
from numpy.typing import NDArray
from typing import Any
from sentence_transformers import SentenceTransformer

class MultimodalSearch:
    def __init__(
        self, documents: list[object] | None = None, model_name: str = "clip-ViT-B-32"
    ) -> None:
        if documents is None:
            documents = []
        self.model = SentenceTransformer(model_name)

    def embed_image(self, image_path:str) -> NDArray[Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        image = Image.open(image_path)
        image_embedding = self.model.encode([image])
        return image_embedding[0]

def verify_image_embedding(image_path: str)-> None:
    searcher = MultimodalSearch()
    embedding = searcher.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")