from sentence_transformers import SentenceTransformer


class VectorService:
    def __init__(self, model: SentenceTransformer) -> None:
        self.model = model

    def encode_document(self, text: str):
        return self.model.encode_document(text).astype("float32", copy=False)

    def encode_query(self, query: str):
        return self.model.encode_query(query).astype("float32", copy=False)
