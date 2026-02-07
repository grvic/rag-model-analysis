# Step 2: Generate vector embeddings for text chunks using Azure OpenAI Embeddings API
# This module takes the chunked text and creates numerical vector representations
# required for semantic search and retrieval-augmented generation (RAG).

import os, glob, json, time, orjson, pathlib
from dotenv import load_dotenv
from tqdm import tqdm
from codecarbon import EmissionsTracker  
from openai import AzureOpenAI  
from azure.identity import DefaultAzureCredential

load_dotenv()

# Configure paths for chunk input and embedding output directories
CHUNKS_DIR = os.getenv("CHUNKS_DIR", "out/chunks")
EMB_DIR = os.getenv("EMB_DIR", "out/embeddings")
os.makedirs(EMB_DIR, exist_ok=True)

# ========== Azure OpenAI Embedding Configuration ==========
# Initialize client with key-based or identity-based authentication
EMBED_ENDPOINT = os.getenv("EMBED_ENDPOINT")
EMBED_KEY = os.getenv("EMBED_KEY")
EMBED_API_VERSION = os.getenv("EMBED_API_VERSION")
EMBED_DEPLOYMENT = os.getenv("EMBED_DEPLOYMENT")

# ========== Embedding Client Initialization ==========
# Support both key-based and Azure identity-based authentication
# DefaultAzureCredential supports OIDC, Managed Identity, and other auth methods
if EMBED_KEY:
    # Use API key authentication if provided
    client = AzureOpenAI(
        azure_endpoint=EMBED_ENDPOINT,
        api_key=EMBED_KEY,
        api_version=EMBED_API_VERSION
    )

def embed_batch(texts):
    # Call Azure OpenAI Embeddings API for a batch of texts.
    # Returns vector embeddings that can be used for semantic search and similarity.
    resp = client.embeddings.create(model=EMBED_DEPLOYMENT, input=texts)
    return [d.embedding for d in resp.data]

def iter_jsonl(path):
    # Iterator for reading JSONL files line-by-line to manage memory efficiently.
    with open(path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            yield orjson.loads(line)

def main():
    # Main pipeline: load chunks, generate embeddings, and save with metadata.
    tracker = EmissionsTracker(
        project_name="embeddings",
        output_dir=os.getenv("ENERGY_DIR", "out/energy"),
        save_to_file=bool(os.getenv("SAVE_TO_FILE", "True").lower() == "true"),
        allow_multiple_runs=True,
        country=os.getenv("COUNTRY", "AUTO")
    )
    tracker.start()
    t0 = time.time()

    # Initialize statistics for this embedding run
    stats = {"files": 0, "records": 0, "duration_s": 0.0, "energy_kWh": 0.0}

    # Discover all chunk files in the configured chunks directory
    jsonl_files = glob.glob(os.path.join(CHUNKS_DIR, "*.jsonl"))
    if not jsonl_files:
        print("No chunks found in out/chunks/*.jsonl")
        return

    # Process each chunk file: load text, generate embeddings, save with vectors
    for fp in tqdm(jsonl_files, desc="Generating embeddings"):
        # Load all chunks from file into memory
        rows = list(iter_jsonl(fp))
        texts = [r["text"] for r in rows]
        
        # Generate embeddings in batches to stay within API limits
        BATCH = 64  # Batch size for embedding API calls
        embeddings = []
        for i in range(0, len(texts), BATCH):
            embeddings += embed_batch(texts[i:i+BATCH])

        assert len(embeddings) == len(rows), "Embedding count mismatch with chunk count"

        # Save chunks with their corresponding embeddings as JSONL
        out_fp = os.path.join(EMB_DIR, pathlib.Path(fp).name.replace(".jsonl", "_emb.jsonl"))
        with open(out_fp, "wb") as w:
            for r, vec in zip(rows, embeddings):
                r["embedding"] = vec
                w.write(orjson.dumps(r))
                w.write(b"\n")

        stats["files"] += 1
        stats["records"] += len(rows)

    # Stop emissions tracking and compute energy metrics
    emissions = tracker.stop()
    stats["duration_s"] = round(time.time() - t0, 3)
    # Access energy data from CodeCarbon (handles API variations)
    try:
        stats["energy_kWh"] = tracker._total_energy.kwh
    except Exception:
        pass

    # Save run manifest with statistics
    man = os.path.join("out", "manifests", f"embeddings_{int(t0)}.json")
    with open(man, "wb") as f:
        f.write(orjson.dumps(stats, option=orjson.OPT_INDENT_2))
    print("Embeddings ready. Manifest:", man)
    print(stats)

if __name__ == "__main__":
    main()
