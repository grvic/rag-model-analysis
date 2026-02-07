# Step 4: Push document embeddings to Azure Cognitive Search index
# This module uploads documents with their vector embeddings and metadata
# to enable hybrid search (full-text + semantic/vector search).

import os, glob, orjson, time
from dotenv import load_dotenv
from tqdm import tqdm
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from codecarbon import EmissionsTracker  

load_dotenv()

# ========== Azure Cognitive Search Configuration ==========
endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
key = os.getenv("AZURE_SEARCH_ADMIN_KEY")
index_name = os.getenv("SEARCH_INDEX_NAME")
EMB_DIR = os.getenv("EMB_DIR", "out/embeddings")

# Initialize client for uploading documents to the search index
client = SearchClient(endpoint=endpoint, index_name=index_name, credential=AzureKeyCredential(key))

def iter_jsonl(path):
    # Iterator for reading embedding JSONL files line-by-line.
    # Minimizes memory usage for large embedding files.
    with open(path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            yield orjson.loads(line)

def to_search_doc(r):
    # Transform a chunk record with embedding into a search index document.
    # Maps internal chunk structure to the index schema, including all metadata
    # needed for filtering, faceting, and source attribution.
    doc = {
        "id": r["id"],
        "text": r["text"],
        "doc_id": r["doc_id"],
        "page_start": r.get("page_start", 0),
        "page_end": r.get("page_end", 0),
        "language": (r.get("metadata") or {}).get("language"),
        "doctype": (r.get("metadata") or {}).get("doctype"),
        "published_date": (r.get("metadata") or {}).get("published_date"),
        "source_path": (r.get("metadata") or {}).get("source_path"),
    }
    # Include vector embedding if available for semantic search
    if "embedding" in r:
        doc["embedding"] = r["embedding"]
    return doc

def main():
    # Main upload pipeline: read embeddings, batch documents, and push to search index
    tracker = EmissionsTracker(
        project_name="index_push",
        output_dir=os.getenv("ENERGY_DIR", "out/energy"),
        save_to_file=bool(os.getenv("SAVE_TO_FILE", "True").lower() == "true"),
        country=os.getenv("COUNTRY", "AUTO")
    )
    tracker.start()
    t0 = time.time()

    # Discover all embedding files created in previous step
    files = glob.glob(os.path.join(EMB_DIR, "*_emb.jsonl"))
    if not files:
        print("No embedding files found in out/embeddings/*_emb.jsonl")
        return

    # Upload documents in batches to manage API request sizes
    total_docs = 0
    for fp in tqdm(files, desc="Uploading to Search Index"):
        batch = []
        for r in iter_jsonl(fp):
            # Transform chunk to search document format
            batch.append(to_search_doc(r))
            # Upload batch when it reaches the API limit
            if len(batch) == 1000:
                client.upload_documents(documents=batch)
                total_docs += len(batch)
                batch = []
        # Upload remaining documents in final batch
        if batch:
            client.upload_documents(documents=batch)
            total_docs += len(batch)

    emissions = tracker.stop()
    duration_s = round(time.time() - t0, 3)
    # Capture energy metrics from emissions tracker
    try:
        energy_kWh = tracker._total_energy.kwh
    except Exception:
        energy_kWh = None

    print(f"Total documents indexed: {total_docs}, duration: {duration_s}s, energy: {energy_kWh} kWh")

if __name__ == "__main__":
    main()
