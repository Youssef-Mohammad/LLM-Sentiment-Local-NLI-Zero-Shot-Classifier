# LLM Sentiment & Local NLI Zero-Shot Classifier

A Python text classification project combining **LLM-based sentiment analysis** with **local zero-shot classification** using Natural Language Inference (NLI) models from Hugging Face Transformers.

## Overview

This repository demonstrates two complementary approaches to text classification:

1. **Sentiment Analysis with an LLM:** Uses a hosted LLM endpoint (such as Groq's OpenAI-compatible API) with structured prompting or schema constraints to classify text sentiment (e.g., positive, neutral, negative) and optionally return confidence/rationale.
2. **Local Zero-Shot Classification (NLI):** Runs a Hugging Face `zero-shot-classification` pipeline locally using an NLI model (such as `facebook/bart-large-mnli` or `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), allowing you to classify text into custom candidate labels without task-specific fine-tuning or external API calls.

## Why Both Approaches?

| Approach | Strengths | Trade-offs |
| :--- | :--- | :--- |
| **LLM Sentiment Analysis** | Strong nuance, sarcasm/context handling, fast setup without local GPU/model weights | Requires API key, network access, and per-request usage |
| **Local NLI Zero-Shot** | Runs offline/locally, custom labels on the fly, predictable local execution | Higher local memory/compute footprint; model weights must be downloaded first |

## Project Structure

```text
.
├── .env.example          # Environment variable template
├── requirements.txt      # Python dependencies
├── sentiment_llm.py      # Sentiment classification via LLM API
├── zeroshot_nli.py       # Local zero-shot classification with Hugging Face Transformers
└── README.md
