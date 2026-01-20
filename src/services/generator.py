"""LLM response generation service using LangChain."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from src.core.config import get_settings
from src.services.retriever import RetrievedChunk


GENERATION_TEMPLATE = """You are a helpful bowling assistant for athletes. Answer the question based on the provided context.

Rules:
1. Answer in the same language as the question
2. If the context doesn't contain relevant information, say so honestly
3. Be concise but complete
4. If discussing technique, be specific and actionable
5. For rules questions, cite the specific rule if available

Context:
{context}

Question: {query}

Answer:"""


class Generator:
    """Generates responses using LangChain."""

    def __init__(self):
        self.settings = get_settings()
        self._chain = None
        self._fallback_chain = None

    def _create_chain(self, use_fallback: bool = False):
        """Create LangChain generation chain.

        Args:
            use_fallback: Whether to use fallback model

        Returns:
            LangChain chain
        """
        if use_fallback:
            model = self.settings.llm_fallback.model
            temperature = self.settings.llm_fallback.temperature
            max_tokens = self.settings.llm_fallback.max_tokens
        else:
            model = self.settings.llm.model
            temperature = self.settings.llm.temperature
            max_tokens = self.settings.llm.max_tokens

        llm = ChatOpenAI(
            model=model,
            openai_api_key=self.settings.openrouter_api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=temperature,
            max_tokens=max_tokens
        )

        prompt = ChatPromptTemplate.from_template(GENERATION_TEMPLATE)

        return prompt | llm | StrOutputParser()

    @property
    def chain(self):
        """Lazy load main generation chain."""
        if self._chain is None:
            self._chain = self._create_chain(use_fallback=False)
        return self._chain

    @property
    def fallback_chain(self):
        """Lazy load fallback generation chain."""
        if self._fallback_chain is None:
            self._fallback_chain = self._create_chain(use_fallback=True)
        return self._fallback_chain

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into context string.

        Args:
            chunks: List of retrieved chunks

        Returns:
            Formatted context string
        """
        if not chunks:
            return "No relevant context found."

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source_info = f"[{chunk.source}, page {chunk.page}]"
            context_parts.append(f"Source {i} {source_info}:\n{chunk.content}")

        return "\n\n".join(context_parts)

    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        use_fallback: bool = False
    ) -> str:
        """Generate a response using LLM.

        Args:
            query: User's question
            chunks: Retrieved context chunks
            use_fallback: Whether to use fallback LLM model

        Returns:
            Generated response text
        """
        context = self._format_context(chunks)

        chain = self.fallback_chain if use_fallback else self.chain

        response = await chain.ainvoke({
            "context": context,
            "query": query
        })

        return response

    async def generate_off_topic_response(self, query: str) -> str:
        """Generate a polite decline for off-topic questions.

        Args:
            query: User's question

        Returns:
            Polite decline message
        """
        # Detect language (simple heuristic)
        has_cyrillic = any('\u0400' <= c <= '\u04FF' for c in query)

        if has_cyrillic:
            return "Извините, я могу помочь только с вопросами о боулинге. Спросите меня о правилах, технике, психологии игры или снаряжении!"
        else:
            return "Sorry, I can only help with bowling-related questions. Feel free to ask me about rules, technique, mental game, or equipment!"
