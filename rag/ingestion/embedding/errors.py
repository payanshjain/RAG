# rag/embedding/errors.py
class EmbeddingError(RuntimeError):
    pass

class ProviderRateLimitError(EmbeddingError):
    pass

class ProviderUnavailableError(EmbeddingError):
    pass
