"""Intent classification service using LangChain."""

from enum import Enum

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from src.core.config import get_settings


class Intent(str, Enum):
    """Possible user intents."""
    RULES = "RULES"
    TECHNIQUE = "TECHNIQUE"
    PSYCHOLOGY = "PSYCHOLOGY"
    EQUIPMENT = "EQUIPMENT"
    GENERAL_SPORT = "GENERAL_SPORT"
    OFF_TOPIC = "OFF_TOPIC"


CLASSIFICATION_TEMPLATE = """You are an intent classifier for a bowling assistant chatbot.

Classify the user's query into ONE of these categories:
- RULES: Questions about bowling rules, regulations, scoring, penalties, pin positions
- TECHNIQUE: Questions about bowling technique, form, throws, spare shooting, aiming
- PSYCHOLOGY: Questions about mental game, pressure, stress, focus, confidence
- EQUIPMENT: Questions about bowling balls, shoes, gear
- GENERAL_SPORT: General questions about bowling as a sport, history, tournaments
- OFF_TOPIC: Questions not related to sports/bowling at all

User query: {query}

Respond with ONLY the category name, nothing else."""


class IntentClassifier:
    """Classifies user queries into intents using LangChain."""

    def __init__(self):
        self.settings = get_settings()
        self._chain = None

    @property
    def chain(self):
        """Lazy load LangChain classification chain."""
        if self._chain is None:
            # Create LLM with OpenRouter
            # Use fast model for classification (not R1 reasoning model)
            llm = ChatOpenAI(
                model="qwen/qwen-2.5-7b-instruct",  # Fast model for classification
                openai_api_key=self.settings.openrouter_api_key,
                openai_api_base="https://openrouter.ai/api/v1",
                temperature=0.1,
                max_tokens=20
            )

            # Create prompt template
            prompt = ChatPromptTemplate.from_template(CLASSIFICATION_TEMPLATE)

            # Build chain using LCEL
            self._chain = prompt | llm | StrOutputParser()

        return self._chain

    async def classify(self, query: str) -> Intent:
        """Classify a user query into an intent.

        Args:
            query: User's question

        Returns:
            Intent enum value
        """
        # Run chain
        result = await self.chain.ainvoke({"query": query})

        # Clean and parse result
        result = result.strip().upper()

        # Map to Intent enum
        try:
            return Intent(result)
        except ValueError:
            # If LLM returns unexpected value, default to GENERAL_SPORT
            print(f"Warning: Unexpected intent '{result}', defaulting to GENERAL_SPORT")
            return Intent.GENERAL_SPORT
