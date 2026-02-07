# Retrieval Augmented Generation Model Analysis

A modular, energy-aware pipeline for evaluating Retrieval-Augmented Generation (RAG) systems with configurable LLMs, hybrid search, and emissions tracking.

---

## Features
- **Agnostic model configuration**: Plug in any Azure OpenAI deployments via `.env`.
- **Full RAG pipeline**: PDF ingestion → chunking → embedding → hybrid search → doc push → evaluation.
- **LLM-as-a-Judge**: Automated scoring on 5 criteria (groundedness, completeness, utilization, relevancy, correctness).
- **Energy & emissions tracking**: CodeCarbon integration (Wh, g CO₂e per run).
- **Cost tracking**: Per-model, per-token pricing.
- **Robust logging**: All steps logged for traceability.

---

## Pipeline Overview

![RAG Pipeline Overview](assets/pipeline.png)

1. **process_pdfs.py**: Extracts and chunks text from PDFs.
2. **embed_chunks.py**: Embeds text chunks using your chosen model.
3. **create_search_index.py**: Sets up a hybrid Azure Cognitive Search index.
4. **push_docs.py**: Uploads embedded docs to the search index.
5. **evaluate_rag.py**: Runs evaluation, scoring, and emissions/cost tracking.

---

## Quickstart

1. **Clone & install**
   ```bash
   git clone <repo-url>
   cd rag-model-analysis
   pip install -r requirements.txt
   ```
2. **Configure environment**
   - Copy `.env.sample` to `.env` and fill in your Azure/OpenAI/search keys and deployment names.
3. **Run the pipeline**
   ```bash
   python src/process_pdfs.py
   python src/embed_chunks.py
   python src/create_search_index.py
   python src/push_docs.py
   python src/evaluate_rag.py
   ```

---

## Model & Search Configuration
- All model endpoints, keys, deployments, and pricing are set via `.env`.
- Supports two comparison models and one evaluator model (for LLM-as-judge scoring).
- Search index and embedding settings are also fully configurable.

---

## Evaluation Output
- **Results:** `out/evaluations/evaluation_results.json` (per-question, per-model answers and scores)
- **Stats:** `out/evaluations/evaluation_stats_<runid>.json` (aggregated metrics)
- **Logs:** `out/logs/`
- **Emissions:** `out/emissions/`

---

## Customization Tips
- **Change models**: Edit `.env` to point to any Azure OpenAI deployment.
- **Adjust evaluation criteria**: Edit the prompt in `evaluate_rag.py`.
- **Add new metrics**: Extend the stats dict in `evaluate_rag.py`.
- **Batch size, chunking, etc.**: Tune parameters in each script as needed.

---

## Example CLI Usage
```bash
python src/evaluate_rag.py --dump-questions
python src/evaluate_rag.py --judge-only out/evaluations/evaluation_results.json
python src/evaluate_rag.py --dataset ./my_custom_dataset.json
```

---

## Testing & Validation
- Add your own test PDFs and ground-truth answers to `evaluator.json`.
- Run the full pipeline and inspect outputs in `out/`.

---

## Contributing
Pull requests and issues welcome! Please document any new features or changes.

---

## License
CC License
