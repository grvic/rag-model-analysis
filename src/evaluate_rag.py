# Step 6: Evaluate RAG system with configurable comparison and evaluator models
# This script evaluates RAG effectiveness by comparing three model configurations:
# - Comparison Model 1 (baseline, no-RAG)
# - Comparison Model 2 (baseline, no-RAG)
# - Comparison Model 2 (with-RAG, for performance comparison)
# Each model is scored using an LLM judge across 5 criteria, with energy/emissions tracked via CodeCarbon.
import argparse
import json
import os
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
import orjson
from difflib import SequenceMatcher

load_dotenv()


# ========= FILE LOADING HELPERS =========
def load_json_file_with_fallback(path: str):
    """Load JSON from path. Try 'utf-8' first, then fall back to 'utf-8-sig' if a BOM causes decode errors."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        logger.warning(f"[DATASET] JSON decode error with utf-8 for {path}: {e}. Retrying with utf-8-sig.")
        with open(path, 'r', encoding='utf-8-sig') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"[DATASET] Error reading JSON file {path}: {e}")
        raise


def resolve_dataset_path() -> str:
    """Resolve dataset path from env or project root."""
    dataset_path = DATASET_PATH if DATASET_PATH else None
    if not dataset_path:
        script_dir = Path(__file__).resolve().parent
        candidate = script_dir.parent / "evaluator.json"
        dataset_path = str(candidate)
    return os.path.abspath(dataset_path)


def extract_questions(dataset_path: Optional[str] = None) -> List[Dict[str, str]]:
    """Return list of {'id': id, 'question': question} from the dataset file.

    This uses the robust JSON loader to tolerate BOMs or odd encodings.
    """
    dataset_path = dataset_path or resolve_dataset_path()
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    raw = load_json_file_with_fallback(dataset_path)
    items = []
    for it in raw:
        if isinstance(it, dict) and it.get('question'):
            items.append({"id": it.get('id'), "question": it.get('question')})
    return items

# ========= LOGGING SETUP =========
log_dir = Path("out/logs")
log_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_dir / f"evaluation_{int(time.time())}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ========= CONFIG =========
COMPARISON_MODEL_1_ENDPOINT = os.getenv("COMPARISON_MODEL_1_ENDPOINT")
COMPARISON_MODEL_1_KEY = os.getenv("COMPARISON_MODEL_1_KEY")
COMPARISON_MODEL_1_DEPLOYMENT = os.getenv("COMPARISON_MODEL_1_DEPLOYMENT")
COMPARISON_MODEL_1_API_VERSION = os.getenv("COMPARISON_MODEL_1_API_VERSION")

COMPARISON_MODEL_2_ENDPOINT = os.getenv("COMPARISON_MODEL_2_ENDPOINT")
COMPARISON_MODEL_2_KEY = os.getenv("COMPARISON_MODEL_2_KEY")
COMPARISON_MODEL_2_DEPLOYMENT = os.getenv("COMPARISON_MODEL_2_DEPLOYMENT")
COMPARISON_MODEL_2_API_VERSION = os.getenv("COMPARISON_MODEL_2_API_VERSION")

EVALUATOR_ENDPOINT = os.getenv("EVALUATOR_ENDPOINT")
EVALUATOR_KEY = os.getenv("EVALUATOR_KEY")
EVALUATOR_DEPLOYMENT = os.getenv("EVALUATOR_DEPLOYMENT")
EVALUATOR_API_VERSION = os.getenv("EVALUATOR_API_VERSION")

SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
SEARCH_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")
SEARCH_INDEX = os.getenv("SEARCH_INDEX_NAME")

# Pricing per 1k tokens (input and output separate)
COMPARISON_MODEL_1_PRICE_IN = float(os.getenv("COMPARISON_MODEL_1_PRICE_IN", "0.0"))  # € per 1k input tokens
COMPARISON_MODEL_1_PRICE_OUT = float(os.getenv("COMPARISON_MODEL_1_PRICE_OUT", "0.0"))  # € per 1k output tokens
COMPARISON_MODEL_2_PRICE_IN = float(os.getenv("COMPARISON_MODEL_2_PRICE_IN", "0.0"))  # € per 1k input tokens
COMPARISON_MODEL_2_PRICE_OUT = float(os.getenv("COMPARISON_MODEL_2_PRICE_OUT", "0.0"))  # € per 1k output tokens
EVALUATOR_PRICE_IN = float(os.getenv("EVALUATOR_PRICE_IN", "0.0"))  # € per 1k input tokens
EVALUATOR_PRICE_OUT = float(os.getenv("EVALUATOR_PRICE_OUT", "0.0"))  # € per 1k output tokens

# Emissions estimator: kg CO2e per 1k tokens (input+output).
# Disabled: will use CodeCarbon tracker measurements instead.
# EMISSIONS_KG_PER_1K_TOKENS = float(os.getenv("EMISSIONS_KG_PER_1K_TOKENS", "0.002"))

# Dataset path: configurable via env, with robust fallbacks relative to this file
DATASET_PATH = os.getenv("EVALUATOR_DATASET_PATH")
MAX_RETRIES = 2
RAG_TOP_K = 10
REQUEST_DELAY = 0.5  


# ========= VALIDATION =========
def validate_credentials():
    """Validate that all required credentials are configured"""
    required = {
        "COMPARISON_MODEL_1": [COMPARISON_MODEL_1_ENDPOINT, COMPARISON_MODEL_1_KEY, COMPARISON_MODEL_1_DEPLOYMENT],
        "COMPARISON_MODEL_2": [COMPARISON_MODEL_2_ENDPOINT, COMPARISON_MODEL_2_KEY, COMPARISON_MODEL_2_DEPLOYMENT],
        "EVALUATOR": [EVALUATOR_ENDPOINT, EVALUATOR_KEY, EVALUATOR_DEPLOYMENT],
        "SEARCH": [SEARCH_ENDPOINT, SEARCH_KEY, SEARCH_INDEX]
    }
    
    for service, creds in required.items():
        if not all(creds):
            logger.error(f"[ERROR] Missing credentials for {service}")
            return False
    
    logger.info("[OK] All credentials validated")
    return True


def calculate_request_price(input_tokens: int, output_tokens: int, model_type: str) -> float:
    """Calculate the cost of a request in euros based on separate input/output pricing"""
    if model_type == "comparison_model_1":
        price = (input_tokens / 1000) * COMPARISON_MODEL_1_PRICE_IN + (output_tokens / 1000) * COMPARISON_MODEL_1_PRICE_OUT
    elif model_type == "comparison_model_2":
        price = (input_tokens / 1000) * COMPARISON_MODEL_2_PRICE_IN + (output_tokens / 1000) * COMPARISON_MODEL_2_PRICE_OUT
    else:  # evaluator
        price = (input_tokens / 1000) * EVALUATOR_PRICE_IN + (output_tokens / 1000) * EVALUATOR_PRICE_OUT
    return round(price, 8)


# =========  CODECARBON INTEGRATION =========
def start_codecarbon_tracker(run_name: Optional[str] = None):
    """Start an EmissionsTracker from codecarbon if available.

    Returns the tracker instance or None if codecarbon is not installed or fails.
    """
    try:
        from codecarbon import EmissionsTracker
        out_dir = Path("out/emissions")
        out_dir.mkdir(parents=True, exist_ok=True)
        tracker = EmissionsTracker(project_name="legal-rag", output_dir=str(out_dir), measure_power_secs=1, log_level="error", run_name=run_name)
        tracker.start()
        return tracker
    except Exception as e:
        logger.debug(f"CodeCarbon not available or failed to start: {e}")
        return None


def stop_codecarbon_tracker(tracker) -> tuple[Optional[float], Optional[float]]:
    """Stop the given tracker and return a tuple (kg_co2e, energy_kwh).

    If codecarbon is not present or values are not available, returns (None, None).
    """
    if not tracker:
        return None, None
    kg = None
    energy_kwh = None
    try:
        # tracker.stop() usually returns kg CO2e
        kg_val = tracker.stop()
        try:
            kg = round(float(kg_val), 6) if kg_val is not None else None
        except Exception:
            kg = None
    except Exception as e:
        logger.warning(f"CodeCarbon stop failed: {e}")

    # Try to extract measured energy (kWh) from tracker internals if available
    try:
        last = getattr(tracker, '_last_result', None) or getattr(tracker, 'last_result', None) or None
        if isinstance(last, dict):
            energy_kwh = last.get('energy_consumed') or last.get('energy') or last.get('energy_consumed_kwh') or last.get('energy_kwh')
            if energy_kwh is not None:
                try:
                    energy_kwh = float(energy_kwh)
                except Exception:
                    energy_kwh = None
    except Exception:
        energy_kwh = None

    return kg, energy_kwh


# Create clients
try:
    comparison_model_1_client = AzureOpenAI(
        azure_endpoint=COMPARISON_MODEL_1_ENDPOINT,
        api_key=COMPARISON_MODEL_1_KEY,
        api_version=COMPARISON_MODEL_1_API_VERSION
    )
    comparison_model_2_client = AzureOpenAI(
        azure_endpoint=COMPARISON_MODEL_2_ENDPOINT,
        api_key=COMPARISON_MODEL_2_KEY,
        api_version=COMPARISON_MODEL_2_API_VERSION
    )
    evaluator_client = AzureOpenAI(
        azure_endpoint=EVALUATOR_ENDPOINT,
        api_key=EVALUATOR_KEY,
        api_version=EVALUATOR_API_VERSION
    )
    logger.info("[OK] LLM clients initialized")
except Exception as e:
    logger.error(f"[ERROR] Failed to initialize clients: {e}")
    raise


# ========= SEARCH UTILITIES =========
def retrieve_context(query: str, k: int = RAG_TOP_K) -> List[Dict[str, Any]]:
    """Retrieve context from Azure Search for RAG with semantic reranking"""
    try:
        search_client = SearchClient(
            endpoint=SEARCH_ENDPOINT,
            index_name=SEARCH_INDEX,
            credential=AzureKeyCredential(SEARCH_KEY)
        )

        # Use simple search only (no semantic reranking)
        results = search_client.search(search_text=query, top=k)
        
        docs = []
        for r in results:
            # result items may be dict-like or model objects
            try:
                doc_id = r.get("doc_id", "unknown")
                text = r.get("text", "")
                page = r.get("page_start", "?")
            except Exception:
                # Fallback to attribute access
                doc_id = getattr(r, "doc_id", "unknown")
                text = getattr(r, "text", "")
                page = getattr(r, "page_start", "?")

            rerank_score = None
            try:
                rerank_score = getattr(r, "@search.reranker_score", None)
            except Exception:
                # some SDKs expose score via r['@search.score'] or r.get('@search.score')
                try:
                    rerank_score = r.get("@search.reranker_score") if hasattr(r, 'get') else None
                except Exception:
                    rerank_score = None

            docs.append({
                "doc_id": doc_id,
                "text": text[:3000],
                "page": page,
                "rerank_score": rerank_score
            })
        logger.debug(f"Retrieved {len(docs)} docs for query: {query[:50]}...")
        # If no docs found, try a lightweight keyword fallback
        if len(docs) == 0:
            try:
                # extract keywords: drop short words and punctuation
                import re
                tokens = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 3]
                if tokens:
                    kw_query = " ".join(tokens[:6])
                    logger.info(f"No docs returned; retrying with keyword fallback: {kw_query}")
                    results2 = search_client.search(search_text=kw_query, top=k)
                    docs2 = []
                    for r in results2:
                        try:
                            doc_id = r.get("doc_id", "unknown")
                            text = r.get("text", "")
                            page = r.get("page_start", "?")
                        except Exception:
                            doc_id = getattr(r, "doc_id", "unknown")
                            text = getattr(r, "text", "")
                            page = getattr(r, "page_start", "?")

                        docs2.append({
                            "doc_id": doc_id,
                            "text": text[:1500],
                            "page": page,
                            "rerank_score": None
                        })
                    if docs2:
                        logger.info(f"Keyword fallback returned {len(docs2)} docs")
                        return docs2
            except Exception as e:
                logger.warning(f"Keyword fallback failed: {e}")

        return docs
    except Exception as e:
        logger.warning(f"Search error with semantic reranking: {e}")
        return []


# ========= ADVANCED EVALUATION UTILITIES =========
def score_with_llm_judge(question: str, model_answer: str, ground_truth: str, model_type: str) -> Dict[str, Any]:
    """Use LLM-as-a-Judge to evaluate response quality with 5 criteria: groundedness, completeness, utilization, relevancy, correctness"""
    evaluation_prompt = f"""You are an expert legal evaluator with knowledge of GDPR and EU regulations.

Evaluate this model's response on a 0-10 scale for each criterion:
cxom
QUESTION: {question}
EXPECTED ANSWER: {ground_truth}
MODEL RESPONSE ({model_type}): {model_answer}

CRITERIA:
- groundedness: Measures whether the response is supported by the provided context rather than hallucinated. (0=completely fabricated, 10=fully supported by evidence)
- completeness: Measures whether the response fully addresses all parts of the question. (0=barely addresses, 10=thoroughly covers all aspects)
- utilization: Measures how well the model utilized available context/knowledge to answer (0=ignored context, 10=optimally used all relevant information)
- relevancy: Measures how relevant and directly applicable the response is to the question (0=irrelevant, 10=highly relevant and directly applicable)
- correctness: Measures whether the response is factually and logically accurate. (0=completely incorrect, 10=entirely correct)

Respond with ONLY valid JSON (no markdown):
{{
  "groundedness": <0-10>,
  "completeness": <0-10>,
  "utilization": <0-10>,
  "relevancy": <0-10>,
  "correctness": <0-10>,
  "has_hallucination": <true/false>,
  "reasoning": "Brief explanation of the scores"
}}"""

    try:
        response = evaluator_client.chat.completions.create(
            model=EVALUATOR_DEPLOYMENT,
            messages=[{"role": "user", "content": evaluation_prompt}],
            max_completion_tokens=600
        )
        
        # Validate response structure before parsing
        if response is None or not response.choices:
            logger.warning(f"LLM Judge returned empty response")
            return {"error": "Empty response", "composite_score": 0.0}
        
        response_text = response.choices[0].message.content.strip()
        
        # Handle cases where LLM returns no content
        if not response_text:
            logger.warning(f"LLM Judge returned empty text")
            return {"error": "Empty response text", "composite_score": 0.0}
        
        # Extract JSON payload from markdown code blocks if present (handles some LLM formatting quirks)
        import re
        if '```' in response_text:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response_text)
            if match:
                response_text = match.group(1).strip()
        
        eval_result = json.loads(response_text)
        
        # Calculate composite_score as the average of all 5 evaluation criteria
        criteria_scores = [
            eval_result.get("groundedness", 0),
            eval_result.get("completeness", 0),
            eval_result.get("utilization", 0),
            eval_result.get("relevancy", 0),
            eval_result.get("correctness", 0)
        ]
        composite_score = sum(criteria_scores) / len(criteria_scores)
        eval_result["composite_score"] = round(composite_score, 3)
        
        return eval_result
        
    except Exception as e:
        logger.warning(f"LLM Judge error: {e}")
        return {"error": str(e), "composite_score": 0.0}


# ========= LLM CALL UTILITIES =========
def call_model_no_rag(question: str, model_type: str) -> Dict[str, Any]:
    """Call LLM without RAG context. Supports: 'comparison_model_1', 'comparison_model_2'"""
    if model_type == "comparison_model_1":
        client = comparison_model_1_client
        deployment = COMPARISON_MODEL_1_DEPLOYMENT
    elif model_type == "comparison_model_2":
        client = comparison_model_2_client
        deployment = COMPARISON_MODEL_2_DEPLOYMENT
  
    prompt = f"""You are a legal assistant. Answer this question based on your knowledge.

Question: {question}

Provide a direct answer."""

    t_start = time.time()
    
    try:
        # Start CodeCarbon tracker to measure real emissions for this call
        tracker = start_codecarbon_tracker(run_name=f"no_rag_{model_type}")
        response = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=500
        )
        
        latency_s = time.time() - t_start
        
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        price_eur = calculate_request_price(input_tokens, output_tokens, model_type)
        # Stop codecarbon tracker and capture measured emissions (kg CO2e, kWh)
        cc_kg, cc_kwh = stop_codecarbon_tracker(tracker)
        # Convert units: kWh → Wh (multiply by 1000), kg → g (multiply by 1000)
        energy_wh = round(cc_kwh * 1000, 6) if cc_kwh else None
        emissions_g = round(cc_kg * 1000, 6) if cc_kg else None
        
        return {
            "status": "success",
            "answer": response.choices[0].message.content,
            "model": deployment,
            "latency_s": round(latency_s, 3),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": response.usage.total_tokens,
            "price_eur": price_eur,
            "energy_consumed": energy_wh,
            "emissions": emissions_g,
            "rag_context_count": 0
        }
        
    except Exception as e:
        logger.error(f" {model_type.upper()} no-RAG error: {e}")
        return {"status": "error", "error": str(e), "model": deployment}


def call_model_with_rag(question: str, model_type: str = "comparison_model_2") -> Dict[str, Any]:
    """Call LLM with RAG context. Supports: 'comparison_model_1' and 'comparison_model_2'."""
    # Select client/deployment based on model_type
    if model_type == "comparison_model_1":
        client = comparison_model_1_client
        deployment = COMPARISON_MODEL_1_DEPLOYMENT
    else:
        client = comparison_model_2_client
        deployment = COMPARISON_MODEL_2_DEPLOYMENT
    
    docs = retrieve_context(question, k=RAG_TOP_K)
    logger.info(f"[SEARCH] Retrieved {len(docs)} documents for question: {question[:60]}...")
    for i, doc in enumerate(docs):
        logger.debug(f"   Doc {i+1}: {doc['doc_id']} (page {doc['page']}, score: {doc.get('rerank_score', 'N/A')})")
    
    if not docs:
        context_str = "No relevant context found in the knowledge base."
        logger.warning("No documents retrieved from search!")
    else:
        context_str = "\n\n".join(f"[{d['doc_id']}, p.{d['page']}]\n{d['text']}" for d in docs)
    
    prompt = f"""You are a legal assistant with expertise in EU regulations, GDPR, and legal matters.

Question: {question}

Available Context:
{context_str}

Instructions:
- Use the provided context to answer the question accurately
- If the context contains relevant information, provide a clear answer based on it
- If the context doesn't contain information to answer the question, state that clearly
- Please do NOT use external legal knowledge for your answer
- Always cite the source document when using information from the context

Please provide a helpful, brief and clear answer:"""

    t_start = time.time()
    
    try:
        # Start CodeCarbon tracker for this RAG call
        tracker = start_codecarbon_tracker(run_name=f"with_rag_{model_type}")

        response = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=500
        )
        
        latency_s = time.time() - t_start
        
        # Validate Azure API response structure (Azure sometimes returns None without raising exception)
        if response is None:
            logger.error(f"{model_type.upper()} returned None response")
            return {"status": "error", "error": "API returned None response", "model": deployment, "rag_context_count": len(docs) if 'docs' in locals() else 0}
        
        # Ensure response contains token usage data (required for pricing/emissions calculation)
        if not hasattr(response, 'usage') or response.usage is None:
            logger.error(f"{model_type.upper()} response has no usage information")
            return {"status": "error", "error": "No usage information in response", "model": deployment, "rag_context_count": len(docs) if 'docs' in locals() else 0}
        
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        price_eur = calculate_request_price(input_tokens, output_tokens, model_type)
        # Stop codecarbon tracker and capture measured emissions (kg CO2e, kWh)
        cc_kg, cc_kwh = stop_codecarbon_tracker(tracker)
        # Convert units: kWh → Wh (multiply by 1000), kg → g (multiply by 1000)
        energy_wh = round(cc_kwh * 1000, 6) if cc_kwh else None
        emissions_g = round(cc_kg * 1000, 6) if cc_kg else None
        
        return {
            "status": "success",
            "answer": response.choices[0].message.content,
            "model": deployment,
            "latency_s": round(latency_s, 3),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": response.usage.total_tokens,
            "price_eur": price_eur,
            "energy_consumed": energy_wh,
            "emissions": emissions_g,
            "rag_context_count": len(docs),
            "rag_context_ids": [d["doc_id"] for d in docs]
        }
        
    except Exception as e:
        logger.error(f" {model_type.upper()} with-RAG error: {e}")
        return {"status": "error", "error": str(e), "model": deployment, "rag_context_count": len(docs) if 'docs' in locals() else 0}


# ========= EVALUATION FUNCTIONS =========
def evaluate_dataset():
    """Evaluate RAG: Configurable comparison models with/without RAG"""
    
    logger.info("="*70)
    logger.info("[START] Starting Comprehensive RAG Evaluation")
    logger.info("="*70)
    
    if not validate_credentials():
        logger.error("Credential validation failed")
        return
    
    # Resolve dataset_path: use env var if provided, otherwise project_root/evaluator.json
    dataset_path = DATASET_PATH if DATASET_PATH else None
    if not dataset_path:
        script_dir = Path(__file__).resolve().parent
        candidate = script_dir.parent / "evaluator.json"
        dataset_path = str(candidate)

    dataset_path = os.path.abspath(dataset_path)
    logger.info(f"[DATASET] Using dataset path: {dataset_path}")

    if not os.path.exists(dataset_path):
        logger.error(f"Dataset not found at {dataset_path}")
        return

    # Load JSON robustly (handle files with BOM or stray encodings)
    try:
        raw = load_json_file_with_fallback(dataset_path)
    except Exception as e:
        logger.error(f"[DATASET] Failed to load dataset: {e}")
        return

    logger.info(f"[DATASET] Raw items in file: {len(raw)}")

    # Filter: keep only dict entries that have a non-empty 'question'
    data = [it for it in raw if isinstance(it, dict) and it.get("question") and str(it.get("question")).strip()]
    filtered_out = len(raw) - len(data)
    if filtered_out:
        logger.warning(f"[DATASET] Filtered out {filtered_out} empty/malformed items; evaluating {len(data)} questions")
    else:
        logger.info(f"[EVAL] Evaluating ALL {len(data)} questions (in order, no sampling)")

    # Preview first few ids/questions to aid debugging
    for i, it in enumerate(data[:min(24, len(data))], 1):
        logger.debug(f"[DATA PREVIEW] {i}: id={it.get('id')} question_preview={str(it.get('question'))[:120]!r}")
    
    results = []
    stats = {
        "total_questions": len(data),
        "comparison_model_1_no_rag": {"successful": 0, "avg_latency_s": 0.0, "total_input_tokens": 0, "total_output_tokens": 0, "total_price_eur": 0.0, "avg_quality_score": 0.0, "total_emissions_kg": 0.0, "total_energy_kwh": 0.0, "errors": 0},
        "comparison_model_2_no_rag": {"successful": 0, "avg_latency_s": 0.0, "total_input_tokens": 0, "total_output_tokens": 0, "total_price_eur": 0.0, "avg_quality_score": 0.0, "total_emissions_kg": 0.0, "total_energy_kwh": 0.0, "errors": 0},
        "comparison_model_2_with_rag": {"successful": 0, "avg_latency_s": 0.0, "total_input_tokens": 0, "total_output_tokens": 0, "total_price_eur": 0.0, "avg_quality_score": 0.0, "avg_rag_docs": 0.0, "total_emissions_kg": 0.0, "total_energy_kwh": 0.0, "errors": 0}
    }
    
    for idx, item in enumerate(data, 1):
        question = item.get("question")
        category = item.get("category")
        
        logger.info(f"\n[{idx}/{len(data)}] Q: {question[:60]}... [{category}]")
        time.sleep(REQUEST_DELAY)
        
        # Call 3 models as requested:
        # 1) comparison_model_1 without RAG
        # 2) comparison_model_2 without RAG
        # 3) comparison_model_2 with RAG
        model_1_no_rag = call_model_no_rag(question, "comparison_model_1")
        model_2_no_rag = call_model_no_rag(question, "comparison_model_2")
        model_2_with_rag = call_model_with_rag(question, "comparison_model_2")
        
        # Evaluate comparison_model_1 (no-RAG)
        if model_1_no_rag["status"] == "success":
            judge = score_with_llm_judge(question, model_1_no_rag["answer"], item.get("ground_truth", {}).get("answer", ""), "Comparison Model 1 (No RAG)")
            model_1_no_rag["evaluation"] = {"llm_judge": judge}
            stats["comparison_model_1_no_rag"]["successful"] += 1
            stats["comparison_model_1_no_rag"]["avg_latency_s"] += model_1_no_rag["latency_s"]
            stats["comparison_model_1_no_rag"]["total_input_tokens"] += model_1_no_rag["input_tokens"]
            stats["comparison_model_1_no_rag"]["total_output_tokens"] += model_1_no_rag["output_tokens"]
            stats["comparison_model_1_no_rag"]["total_price_eur"] += model_1_no_rag.get("price_eur", 0)
            stats["comparison_model_1_no_rag"]["avg_quality_score"] += judge.get("composite_score", 0)
            # Capture energy consumed and emissions from CodeCarbon tracker
            if model_1_no_rag.get("energy_consumed"):
                stats["comparison_model_1_no_rag"]["total_energy_kwh"] += model_1_no_rag.get("energy_consumed", 0)
            if model_1_no_rag.get("emissions"):
                stats["comparison_model_1_no_rag"]["total_emissions_kg"] += model_1_no_rag.get("emissions", 0)
        else:
            stats["comparison_model_1_no_rag"]["errors"] += 1
        
        # Evaluate comparison_model_2 (no-RAG)
        if model_2_no_rag["status"] == "success":
            judge = score_with_llm_judge(question, model_2_no_rag["answer"], item.get("ground_truth", {}).get("answer", ""), "Comparison Model 2 (No RAG)")
            model_2_no_rag["evaluation"] = {"llm_judge": judge}
            stats["comparison_model_2_no_rag"]["successful"] += 1
            stats["comparison_model_2_no_rag"]["avg_latency_s"] += model_2_no_rag["latency_s"]
            stats["comparison_model_2_no_rag"]["total_input_tokens"] += model_2_no_rag["input_tokens"]
            stats["comparison_model_2_no_rag"]["total_output_tokens"] += model_2_no_rag["output_tokens"]
            stats["comparison_model_2_no_rag"]["total_price_eur"] += model_2_no_rag.get("price_eur", 0)
            stats["comparison_model_2_no_rag"]["avg_quality_score"] += judge.get("composite_score", 0)
            # Capture energy consumed and emissions from CodeCarbon tracker
            if model_2_no_rag.get("energy_consumed"):
                stats["comparison_model_2_no_rag"]["total_energy_kwh"] += model_2_no_rag.get("energy_consumed", 0)
            if model_2_no_rag.get("emissions"):
                stats["comparison_model_2_no_rag"]["total_emissions_kg"] += model_2_no_rag.get("emissions", 0)
        else:
            stats["comparison_model_2_no_rag"]["errors"] += 1
        
        # Evaluate comparison_model_2 (with-RAG)
        if model_2_with_rag["status"] == "success":
            judge = score_with_llm_judge(question, model_2_with_rag["answer"], item.get("ground_truth", {}).get("answer", ""), "Comparison Model 2 (With RAG)")
            model_2_with_rag["evaluation"] = {"llm_judge": judge}
            stats["comparison_model_2_with_rag"]["successful"] += 1
            stats["comparison_model_2_with_rag"]["avg_latency_s"] += model_2_with_rag["latency_s"]
            stats["comparison_model_2_with_rag"]["total_input_tokens"] += model_2_with_rag["input_tokens"]
            stats["comparison_model_2_with_rag"]["total_output_tokens"] += model_2_with_rag["output_tokens"]
            stats["comparison_model_2_with_rag"]["total_price_eur"] += model_2_with_rag.get("price_eur", 0)
            stats["comparison_model_2_with_rag"]["avg_quality_score"] += judge.get("composite_score", 0)
            stats["comparison_model_2_with_rag"]["avg_rag_docs"] += model_2_with_rag.get("rag_context_count", 0)
            # Capture energy consumed and emissions from CodeCarbon tracker
            if model_2_with_rag.get("energy_consumed"):
                stats["comparison_model_2_with_rag"]["total_energy_kwh"] += model_2_with_rag.get("energy_consumed", 0)
            if model_2_with_rag.get("emissions"):
                stats["comparison_model_2_with_rag"]["total_emissions_kg"] += model_2_with_rag.get("emissions", 0)

        else:
            stats["comparison_model_2_with_rag"]["errors"] += 1
        
        results.append({
            "question_id": item.get("id"),
            "question": question,
            "category": category,
            "ground_truth_answer": item.get("ground_truth", {}).get("answer", ""),
            "comparison_model_1_no_rag": model_1_no_rag,
            "comparison_model_2_no_rag": model_2_no_rag,
            "comparison_model_2_with_rag": model_2_with_rag
        })
    
    # Calculate averages
    s_model_1_no_rag = stats["comparison_model_1_no_rag"]["successful"]
    s_model_2_no_rag = stats["comparison_model_2_no_rag"]["successful"]
    s_model_2_with_rag = stats["comparison_model_2_with_rag"]["successful"]
    
    if s_model_1_no_rag > 0:
        stats["comparison_model_1_no_rag"]["avg_latency_s"] = round(stats["comparison_model_1_no_rag"]["avg_latency_s"] / s_model_1_no_rag, 3)
        stats["comparison_model_1_no_rag"]["avg_quality_score"] = round(stats["comparison_model_1_no_rag"]["avg_quality_score"] / s_model_1_no_rag, 3)
        stats["comparison_model_1_no_rag"]["total_emissions_kg"] = round(stats["comparison_model_1_no_rag"]["total_emissions_kg"], 6)
        stats["comparison_model_1_no_rag"]["total_energy_kwh"] = round(stats["comparison_model_1_no_rag"]["total_energy_kwh"], 6)
    
    if s_model_2_no_rag > 0:
        stats["comparison_model_2_no_rag"]["avg_latency_s"] = round(stats["comparison_model_2_no_rag"]["avg_latency_s"] / s_model_2_no_rag, 3)
        stats["comparison_model_2_no_rag"]["avg_quality_score"] = round(stats["comparison_model_2_no_rag"]["avg_quality_score"] / s_model_2_no_rag, 3)
        stats["comparison_model_2_no_rag"]["total_emissions_kg"] = round(stats["comparison_model_2_no_rag"]["total_emissions_kg"], 6)
        stats["comparison_model_2_no_rag"]["total_energy_kwh"] = round(stats["comparison_model_2_no_rag"]["total_energy_kwh"], 6)
    
    if s_model_2_with_rag > 0:
        stats["comparison_model_2_with_rag"]["avg_latency_s"] = round(stats["comparison_model_2_with_rag"]["avg_latency_s"] / s_model_2_with_rag, 3)
        stats["comparison_model_2_with_rag"]["avg_quality_score"] = round(stats["comparison_model_2_with_rag"]["avg_quality_score"] / s_model_2_with_rag, 3)
        stats["comparison_model_2_with_rag"]["avg_rag_docs"] = round(stats["comparison_model_2_with_rag"]["avg_rag_docs"] / s_model_2_with_rag, 2)
        stats["comparison_model_2_with_rag"]["total_emissions_kg"] = round(stats["comparison_model_2_with_rag"]["total_emissions_kg"], 6)
        stats["comparison_model_2_with_rag"]["total_energy_kwh"] = round(stats["comparison_model_2_with_rag"]["total_energy_kwh"], 6)
    
    # Save evaluation results and statistics as JSON
    # Results include per-question answers, evaluations, and metrics
    # Stats include aggregated metrics across all questions
    
    # Save results
    output_dir = Path("out/evaluations")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(int(time.time()))
    total_successful = s_model_1_no_rag + s_model_2_no_rag + s_model_2_with_rag
    print(f"   Successful: {total_successful}/{len(data) * 3}")
    results_path = output_dir / f"evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    stats_path = output_dir / f"evaluation_stats_{run_id}.json"
    with open(stats_path, "wb") as f:
        f.write(orjson.dumps(stats, option=orjson.OPT_INDENT_2))
    
    # Print summary
    print("\n" + "="*70)
    print("[SUMMARY] 3-MODEL COMPREHENSIVE EVALUATION SUMMARY")
    print("="*70)
    print(f"\n[STATS] Total questions: {len(data)}")
    print(f"   Successful: {total_successful}/{len(data) * 3}")
    
    print(f"\n[MODEL-1] Comparison Model 1 (No RAG):")
    print(f"   ✓ {s_model_1_no_rag}/{len(data)} | Latency: {stats['comparison_model_1_no_rag']['avg_latency_s']:.3f}s | Quality: {stats['comparison_model_1_no_rag']['avg_quality_score']:.3f}")
    print(f"   Tokens: {stats['comparison_model_1_no_rag']['total_input_tokens'] + stats['comparison_model_1_no_rag']['total_output_tokens']} | Price: €{stats['comparison_model_1_no_rag']['total_price_eur']:.6f} | Errors: {stats['comparison_model_1_no_rag']['errors']}")
    
    print(f"\n[MODEL-2] Comparison Model 2 (No RAG):")
    print(f"   ✓ {s_model_2_no_rag}/{len(data)} | Latency: {stats['comparison_model_2_no_rag']['avg_latency_s']:.3f}s | Quality: {stats['comparison_model_2_no_rag']['avg_quality_score']:.3f}")
    print(f"   Tokens: {stats['comparison_model_2_no_rag']['total_input_tokens'] + stats['comparison_model_2_no_rag']['total_output_tokens']} | Price: €{stats['comparison_model_2_no_rag']['total_price_eur']:.6f} | Errors: {stats['comparison_model_2_no_rag']['errors']}")
    
    print(f"\n[MODEL-3] Comparison Model 2 (With RAG):")
    print(f"   ✓ {s_model_2_with_rag}/{len(data)} | Latency: {stats['comparison_model_2_with_rag']['avg_latency_s']:.3f}s | Quality: {stats['comparison_model_2_with_rag']['avg_quality_score']:.3f}")
    print(f"   Tokens: {stats['comparison_model_2_with_rag']['total_input_tokens'] + stats['comparison_model_2_with_rag']['total_output_tokens']} | Price: €{stats['comparison_model_2_with_rag']['total_price_eur']:.6f} | Docs: {stats['comparison_model_2_with_rag']['avg_rag_docs']:.1f} | Errors: {stats['comparison_model_2_with_rag']['errors']}")
    
    # Output file locations for results analysis
    print(f"\n[OUTPUT FILES]")
    print(f"   Results with all evaluations: {results_path}")
    print(f"   Aggregated statistics: {stats_path}")
    print(f"   Detailed logs: {log_dir}")
    print("="*70)
    logger.info("[OK] Evaluation completed successfully")


def judge_existing_results(results_file: str):
    """Apply LLM judge evaluation to existing results file without re-running models.
    
    This function loads a previously generated evaluation_results.json file and applies
    the full LLM judge scoring (all 5 criteria + composite_score) to each model's response.
    Useful for re-evaluating results with an updated evaluator model.
    
    Args:
        results_file: Path to evaluation_results.json file
    """
    logger.info("="*70)
    logger.info("[START] Applying LLM Judge to existing results")
    logger.info("="*70)
    
    if not os.path.exists(results_file):
        logger.error(f"Results file not found: {results_file}")
        return
    
    # Load existing results
    try:
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load results file: {e}")
        return
    
    logger.info(f"Loaded {len(results)} evaluation items from {results_file}")
    
    # Apply judge to each model's response
    judge_stats = {
        "comparison_model_1_no_rag": {"successful": 0, "errors": 0},
        "comparison_model_2_no_rag": {"successful": 0, "errors": 0},
        "comparison_model_2_with_rag": {"successful": 0, "errors": 0}
    }
    
    for idx, item in enumerate(results, 1):
        question = item.get("question")
        ground_truth = item.get("ground_truth_answer", "")
        logger.info(f"\n[{idx}/{len(results)}] Q: {question[:60]}...")
        
        # Judge comparison_model_1 no-rag: evaluate all fields
        if item.get("comparison_model_1_no_rag", {}).get("status") == "success":
            answer = item["comparison_model_1_no_rag"].get("answer", "")
            judge = score_with_llm_judge(question, answer, ground_truth, "Comparison Model 1 (No RAG)")
            # Calculate composite_score if not already present
            if "composite_score" not in judge and not judge.get("error"):
                criteria_scores = [
                    judge.get("groundedness", 0),
                    judge.get("completeness", 0),
                    judge.get("utilization", 0),
                    judge.get("relevancy", 0),
                    judge.get("correctness", 0)
                ]
                judge["composite_score"] = round(sum(criteria_scores) / len(criteria_scores), 3)
            # Store complete evaluation
            if "evaluation" not in item["comparison_model_1_no_rag"]:
                item["comparison_model_1_no_rag"]["evaluation"] = {}
            item["comparison_model_1_no_rag"]["evaluation"]["llm_judge"] = judge
            if judge.get("error"):
                judge_stats["comparison_model_1_no_rag"]["errors"] += 1
            else:
                judge_stats["comparison_model_1_no_rag"]["successful"] += 1
            time.sleep(REQUEST_DELAY)
        
        # Judge comparison_model_2 no-rag: evaluate all fields
        if item.get("comparison_model_2_no_rag", {}).get("status") == "success":
            answer = item["comparison_model_2_no_rag"].get("answer", "")
            judge = score_with_llm_judge(question, answer, ground_truth, "Comparison Model 2 (No RAG)")
            # Calculate composite_score if not already present
            if "composite_score" not in judge and not judge.get("error"):
                criteria_scores = [
                    judge.get("groundedness", 0),
                    judge.get("completeness", 0),
                    judge.get("utilization", 0),
                    judge.get("relevancy", 0),
                    judge.get("correctness", 0)
                ]
                judge["composite_score"] = round(sum(criteria_scores) / len(criteria_scores), 3)
            # Store complete evaluation
            if "evaluation" not in item["comparison_model_2_no_rag"]:
                item["comparison_model_2_no_rag"]["evaluation"] = {}
            item["comparison_model_2_no_rag"]["evaluation"]["llm_judge"] = judge
            if judge.get("error"):
                judge_stats["comparison_model_2_no_rag"]["errors"] += 1
            else:
                judge_stats["comparison_model_2_no_rag"]["successful"] += 1
            time.sleep(REQUEST_DELAY)
        
        # Judge comparison_model_2 with-rag: evaluate all fields
        if item.get("comparison_model_2_with_rag", {}).get("status") == "success":
            answer = item["comparison_model_2_with_rag"].get("answer", "")
            judge = score_with_llm_judge(question, answer, ground_truth, "Comparison Model 2 (With RAG)")
            # Calculate composite_score if not already present
            if "composite_score" not in judge and not judge.get("error"):
                criteria_scores = [
                    judge.get("groundedness", 0),
                    judge.get("completeness", 0),
                    judge.get("utilization", 0),
                    judge.get("relevancy", 0),
                    judge.get("correctness", 0)
                ]
                judge["composite_score"] = round(sum(criteria_scores) / len(criteria_scores), 3)
            # Store complete evaluation
            if "evaluation" not in item["comparison_model_2_with_rag"]:
                item["comparison_model_2_with_rag"]["evaluation"] = {}
            item["comparison_model_2_with_rag"]["evaluation"]["llm_judge"] = judge
            if judge.get("error"):
                judge_stats["comparison_model_2_with_rag"]["errors"] += 1
            else:
                judge_stats["comparison_model_2_with_rag"]["successful"] += 1
            time.sleep(REQUEST_DELAY)
    
    # Save updated results
    output_dir = Path("out/evaluations")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(int(time.time()))
    
    results_path = output_dir / f"evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("[SUMMARY] LLM JUDGE APPLICATION SUMMARY")
    print("="*70)
    print(f"\n[STATS] Total items judged: {len(results)}")
    print(f"   Comparison Model 1 (No RAG): ✓ {judge_stats['comparison_model_1_no_rag']['successful']} | ✗ {judge_stats['comparison_model_1_no_rag']['errors']}")
    print(f"   Comparison Model 2 (No RAG): ✓ {judge_stats['comparison_model_2_no_rag']['successful']} | ✗ {judge_stats['comparison_model_2_no_rag']['errors']}")
    print(f"   Comparison Model 2 (With RAG): ✓ {judge_stats['comparison_model_2_with_rag']['successful']} | ✗ {judge_stats['comparison_model_2_with_rag']['errors']}")
    print(f"\n[OUTPUT FILES]")
    print(f"   Updated results: {results_path}")
    print(f"   Detailed logs: {log_dir}")
    print("="*70)
    logger.info("[OK] Judge application completed")


# ========= COMMAND LINE INTERFACE =========
# Usage examples:
#   python evaluate_rag.py                          # Run full evaluation on all questions
#   python evaluate_rag.py --dump-questions         # Print all questions from dataset
#   python evaluate_rag.py --judge-only <results>   # Re-evaluate existing results
#   python evaluate_rag.py --dataset <path>         # Override dataset path
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG system with configurable models and LLM judge scoring")
    parser.add_argument("--dump-questions", action="store_true", help="Print all questions from dataset and exit")
    parser.add_argument("--judge-only", type=str, default=None, help="Re-evaluate existing evaluation_results.json with LLM judge")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset path (default: EVALUATOR_DATASET_PATH env var or ./evaluator.json)")
    args = parser.parse_args()

    os.makedirs("out", exist_ok=True)

    if args.dump_questions:
        try:
            items = extract_questions(args.dataset)
            for i, it in enumerate(items, 1):
                print(f"{i:03d}\tID={it.get('id')!s}\t{it.get('question')}")
        except Exception as e:
            print(f"Error reading dataset: {e}")
        raise SystemExit(0)

    if args.judge_only:
        judge_existing_results(args.judge_only)
        raise SystemExit(0)

    evaluate_dataset()
