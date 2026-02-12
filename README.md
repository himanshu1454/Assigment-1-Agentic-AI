# Multi-Agent RAG System for Climate Policy Document Analysis

This project implements a Multi-Agent Retrieval-Augmented Generation (RAG) system running entirely offline. It uses:
- **Planner Agent**: Decomposes complex queries (e.g., comparisons) into subtasks.
- **Retrieval Agent**: Uses `sentence-transformers` and `FAISS` to find relevant document chunks.
- **Answer Agent**: Generates answers using a local LLM (e.g., `flan-t5`).
- **Critic Agent**: Evaluates answer quality based on relevance and confidence.
- **Revision Agent**: Refines answers if they fail the critic's check.

## Prerequisites
- Python 3.8+
- 4GB+ RAM recommended.

## Installation
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Place your climate policy PDF in the root directory.

## Usage
Run the main script:
```bash
python main.py
```

## Architecture
- **Agents**: Specialized classes for distinct tasks.
- **Knowledge Base**: Handles PDF ingestion and vector search.
- **Orchestrator**: Manages the flow.

## Dependencies
- `torch`
- `transformers`
- `sentence-transformers`
- `faiss-cpu`
- `PyPDF2`
- `numpy`
