"""RAG Pipeline orchestration."""

import time
from dataclasses import dataclass, field

from src.services.classifier import IntentClassifier, Intent
from src.services.retriever import Retriever, RetrievedChunk
from src.services.generator import Generator


@dataclass
class PipelineResult:
    """Result of RAG pipeline execution."""
    answer: str
    intent: Intent
    sources: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    latency_ms: int = 0


class RAGPipeline:
    """Orchestrates the full RAG pipeline."""

    def __init__(self):
        self._classifier = None
        self._retriever = None
        self._generator = None

    @property
    def classifier(self) -> IntentClassifier:
        """Lazy load classifier."""
        if self._classifier is None:
            self._classifier = IntentClassifier()
        return self._classifier

    @property
    def retriever(self) -> Retriever:
        """Lazy load retriever."""
        if self._retriever is None:
            self._retriever = Retriever()
        return self._retriever

    @property
    def generator(self) -> Generator:
        """Lazy load generator."""
        if self._generator is None:
            self._generator = Generator()
        return self._generator

    async def process(self, query: str, use_fallback_llm: bool = False) -> PipelineResult:
        """Process a user query through the full RAG pipeline.

        Pipeline steps:
        1. Classify intent
        2. If OFF_TOPIC, return polite decline
        3. Retrieve relevant chunks from Qdrant
        4. Rerank chunks
        5. Generate response with LLM

        Args:
            query: User's question
            use_fallback_llm: Whether to use fallback LLM model

        Returns:
            PipelineResult with answer, intent, sources, and metrics
        """
        start_time = time.time()

        # Step 1: Classify intent
        intent = await self.classifier.classify(query)

        # Step 2: Handle OFF_TOPIC
        if intent == Intent.OFF_TOPIC:
            answer = await self.generator.generate_off_topic_response(query)
            latency_ms = int((time.time() - start_time) * 1000)

            return PipelineResult(
                answer=answer,
                intent=intent,
                sources=[],
                confidence=1.0,
                latency_ms=latency_ms
            )

        # Step 3 & 4: Retrieve and rerank
        chunks = self.retriever.retrieve_and_rerank(query)

        # Calculate confidence based on rerank scores
        confidence = 0.0
        if chunks:
            # Use average of top chunks' rerank scores, normalized
            avg_score = sum(c.rerank_score for c in chunks) / len(chunks)
            # Normalize to 0-1 range (rerank scores are typically -10 to 10)
            confidence = min(max((avg_score + 10) / 20, 0), 1)

        # Step 5: Generate response
        answer = await self.generator.generate(
            query=query,
            chunks=chunks,
            use_fallback=use_fallback_llm
        )

        # Format sources for response
        sources = [
            {
                "document": chunk.source,
                "page": chunk.page,
                "chunk": chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content,
                "score": round(chunk.rerank_score, 3)
            }
            for chunk in chunks
        ]

        latency_ms = int((time.time() - start_time) * 1000)

        return PipelineResult(
            answer=answer,
            intent=intent,
            sources=sources,
            confidence=round(confidence, 2),
            latency_ms=latency_ms
        )
