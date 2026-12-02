# ai-rag-knowledge-assistant

Local Retrieval-Augmented Generation (RAG) assistant in pure Python with TF-IDF cosine-similarity document retrieval and optional Groq / OpenAI LLM answer synthesis.

## Features
- **Zero-Dependency Local Retrieval**: Indexes `.md` and `.txt` files from `./docs` (or built-in sample docs) using chunking + TF-IDF cosine similarity (`rag_pipeline.py`).
- **Interactive CLI & One-Shot Mode**: Run `python main.py` interactively or pass `--query "..."` and `--json`.
- **Optional LLM Synthesis**: Automatically uses `GROQ_API_KEY` or `OPENAI_API_KEY` when set in your environment; otherwise returns grounded extractive answers directly from top matching chunks.

## Quick Start

```bash
git clone https://github.com/Darkshanu/ai-rag-knowledge-assistant.git
cd ai-rag-knowledge-assistant
python main.py --query "What is MCP?"
```

### Interactive Mode with Your Own Docs
Place `.md` or `.txt` files inside a `docs/` folder, then run:
```bash
python main.py --docs docs
```

### Optional LLM Synthesis
```bash
export GROQ_API_KEY="your_groq_key"
python main.py --query "Explain RAG architecture"
```

## License
MIT License — see [LICENSE](LICENSE).
