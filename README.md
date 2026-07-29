# langchain_paulo

A hands-on collection of LangChain learning scripts covering core LCEL concepts, prompt engineering, message types, output parsing/structured extraction, and a design sketch for a production-grade Q&A bot.

## Overview

This repository is a practical playground built around `langchain-openai` and `langchain-core`, demonstrating the building blocks needed to go from a raw LLM call to a structured, production-ready chain. Each script is self-contained and runnable independently, with functions guarded behind `if __name__ == "__main__":` so you can uncomment whichever demo you want to run.

## Repository Structure

| File | Purpose |
|---|---|
| [langchain_foundation.py](langchain_foundation.py) | Core LangChain foundations: basic `ChatOpenAI` invocation, LCEL chains (`prompt \| model \| parser`), batch execution, streaming responses, multi-turn conversations, and the modern `init_chat_model` API. |
| [prompt_message.py](prompt_message.py) | `ChatPromptTemplate` basics, multi-message prompts, few-shot prompting with `FewShotChatMessagePromptTemplate`, and composing reusable prompt components. |
| [prompt_templates_all.py](prompt_templates_all.py) | Deeper dive into prompt templates: `MessagesPlaceholder` for conversation history, few-shot examples, and prompt composition (`persona | task`) patterns. |
| [output_parser_demo.py](output_parser_demo.py) | Output parsing strategies: plain string output (`StrOutputParser`), JSON output (`JsonOutputParser`), Pydantic-validated output (`PydanticOutputParser`), and structured output via `with_structured_output` (including nested schemas). |
| [smart_q&a_bot_architecture.txt](smart_q%26a_bot_architecture.txt) | Architecture notes for a production Q&A bot (see below). |

## Key Concepts Demonstrated

- **LCEL (LangChain Expression Language)** — composing `prompt | model | parser` pipelines with the pipe operator.
- **Runnables** — `.invoke()`, `.batch()`, and `.stream()` execution modes.
- **Model initialization** — both the classic `ChatOpenAI` constructor and the newer, provider-agnostic `init_chat_model`.
- **Messages** — `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`, `ChatMessage`, and multi-turn message history.
- **Prompt templates** — `ChatPromptTemplate`, `FewShotChatMessagePromptTemplate`, `MessagesPlaceholder`, and prompt composition.
- **Output parsing** — string, JSON, Pydantic, and fully structured (schema-bound) outputs, including nested models.

## Production Scenario: Smart Q&A Bot

The architecture notes in [smart_q&a_bot_architecture.txt](smart_q%26a_bot_architecture.txt) describe how these building blocks combine into a production-ready Q&A service:

```
user question -> ChatPromptTemplate -> ChatOpenAI -> with_structured_output(answer, confidence, sources) -> QAResponse
```

**Planned production features:**

1. **Natural language input** — accepts any free-form user question.
2. **Graceful error handling** — structured failure recovery instead of raw exceptions bubbling to the caller.
3. **Structured responses** — every answer is returned as a validated schema, e.g.:
   ```json
   {"answer": "...", "confidence": 0.95, "sources": ["..."]}
   ```
4. **Optional observability** — LangSmith logging/tracing hooks for monitoring chain behavior in production.

This pattern (prompt → model → structured output parser) is exactly what's demonstrated in [output_parser_demo.py](output_parser_demo.py) (`structured_output_parser_demo`, `demo_complex_schema`), making it the reference implementation to extend into the full Smart Q&A Bot service.

## Prerequisites

- Python 3.10+
- An OpenAI API key

## Setup

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install langchain langchain-openai langchain-core python-dotenv pydantic
```

Create a `.env` file in the project root (this file is git-ignored and must never be committed):

```
OPENAI_API_KEY=your-api-key-here
```

## Running the Demos

Each file exposes multiple demo functions; uncomment the one you want under `if __name__ == "__main__":` and run:

```bash
python langchain_foundation.py
python prompt_message.py
python prompt_templates_all.py
python output_parser_demo.py
```

## Security Notes

- `.env`, `.venv/`, and other environment/credential files are excluded via [.gitignore](.gitignore) and are never committed to this repository.
- Never commit real API keys. Rotate any key immediately if it is ever exposed in a commit, log, or shared file.

## Branching

- `main` — protected base branch.
- `abhilas_linux` — active development branch for this workspace.
