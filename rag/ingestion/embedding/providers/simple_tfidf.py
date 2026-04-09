from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import logging

logger = logging.getLogger(__name__)

class SimpleTfidfProvider:
    """Fast TF-IDF embeddings - no neural networks, no API calls."""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=384,
            ngram_range=(1, 2),
            min_df=1,
        )
        self.corpus = []
        logger.info("TF-IDF embeddings initialized (384 dimensions)")
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed texts using TF-IDF."""
        if not texts:
            return []
        
        # Add to corpus
        self.corpus.extend(texts)
        
        # Fit and transform
        self.vectorizer.fit(self.corpus)
        embeddings = self.vectorizer.transform(texts).toarray()
        
        # Pad to 384 dimensions
        if embeddings.shape[1] < 384:
            padding = np.zeros((embeddings.shape[0], 384 - embeddings.shape[1]))
            embeddings = np.hstack([embeddings, padding])
        
        return embeddings.tolist()
    
    def get_dimension(self) -> int:
        return 384


class EmbeddingProvider:
    """Wrapper for compatibility."""
    
    def __init__(self, model_name: str = "tfidf"):
        self._provider = SimpleTfidfProvider(model_name)
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Async wrapper."""
        return self._provider.embed(texts)
    
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return await self.embed(texts)
    
    def get_dimension(self) -> int:
        return self._provider.get_dimension()