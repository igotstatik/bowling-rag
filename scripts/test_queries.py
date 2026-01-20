#!/usr/bin/env python3
"""Test queries script for Bowling RAG Assistant."""

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.services.pipeline import RAGPipeline


# Test queries with expected intents
TEST_QUERIES = [
    # RULES
    ("Где стоит 10-я кегля?", "RULES"),
    ("Можно ли сбивать кеглю из желоба?", "RULES"),
    ("Какие штрафы за несанкционированную полировку шаров?", "RULES"),
    ("What is a strike in bowling?", "RULES"),

    # TECHNIQUE
    ("Я 3-й раз подряд промахиваюсь в 10-ю кеглю, что делать?", "TECHNIQUE"),
    ("How to throw a hook ball?", "TECHNIQUE"),
    ("Как правильно делать подход к линии?", "TECHNIQUE"),

    # PSYCHOLOGY
    ("Соперник давит морально, как защититься?", "PSYCHOLOGY"),
    ("How to handle pressure in tournaments?", "PSYCHOLOGY"),
    ("Нервничаю перед важным броском, что делать?", "PSYCHOLOGY"),

    # EQUIPMENT
    ("Какой шар лучше для начинающего?", "EQUIPMENT"),
    ("What bowling ball weight should I use?", "EQUIPMENT"),

    # GENERAL_SPORT
    ("Сколько очков в идеальной игре?", "GENERAL_SPORT"),
    ("How many pins are in bowling?", "GENERAL_SPORT"),

    # OFF_TOPIC
    ("Какая погода сегодня в Москве?", "OFF_TOPIC"),
    ("Who is the president of USA?", "OFF_TOPIC"),
]


async def run_tests():
    """Run all test queries."""
    print("=" * 60)
    print("Bowling RAG Assistant - Test Queries")
    print("=" * 60)
    print()

    pipeline = RAGPipeline()

    passed = 0
    failed = 0

    for query, expected_intent in TEST_QUERIES:
        print(f"Query: {query}")
        print(f"Expected Intent: {expected_intent}")

        try:
            result = await pipeline.process(query)

            actual_intent = result.intent.value
            intent_match = actual_intent == expected_intent

            print(f"Actual Intent: {actual_intent} {'✓' if intent_match else '✗'}")
            print(f"Confidence: {result.confidence}")
            print(f"Latency: {result.latency_ms}ms")
            print(f"Answer: {result.answer[:200]}..." if len(result.answer) > 200 else f"Answer: {result.answer}")

            if result.sources:
                print(f"Sources: {len(result.sources)} chunks")
                for s in result.sources[:2]:  # Show first 2 sources
                    print(f"  - {s['document']}, page {s['page']}")

            if intent_match:
                passed += 1
            else:
                failed += 1

        except Exception as e:
            print(f"Error: {e}")
            failed += 1

        print("-" * 60)
        print()

    print("=" * 60)
    print(f"Results: {passed}/{passed + failed} passed")
    print("=" * 60)

    return failed == 0


async def run_single_query(query: str):
    """Run a single query for quick testing."""
    print(f"Query: {query}")
    print()

    pipeline = RAGPipeline()
    result = await pipeline.process(query)

    print(f"Intent: {result.intent.value}")
    print(f"Confidence: {result.confidence}")
    print(f"Latency: {result.latency_ms}ms")
    print()
    print(f"Answer:\n{result.answer}")
    print()

    if result.sources:
        print("Sources:")
        for s in result.sources:
            print(f"  - {s['document']}, page {s['page']} (score: {s['score']})")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Run single query from command line
        query = " ".join(sys.argv[1:])
        asyncio.run(run_single_query(query))
    else:
        # Run all tests
        success = asyncio.run(run_tests())
        sys.exit(0 if success else 1)
