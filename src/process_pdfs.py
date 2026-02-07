# Step 1: Process PDFs from local data directory, extract text content, and generate text chunks
# This module handles the complete pipeline: reading PDFs, extracting page text, chunking
# content for vector embedding, and computing energy metrics.

import os, time, pathlib, re
from datetime import datetime
from typing import List, Dict, Any
import orjson
from dotenv import load_dotenv
from tqdm import tqdm
from codecarbon import EmissionsTracker
import fitz  

# ========== Utility Functions ==========
def ensure_dir(path: str):
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)

def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)

def save_json(path: str, obj: Any):
    ensure_dir(str(pathlib.Path(path).parent))
    with open(path, "wb") as f:
        f.write(orjson.dumps(obj, option=orjson.OPT_INDENT_2))

def save_jsonl(path: str, rows: List[Dict[str, Any]]):
    ensure_dir(str(pathlib.Path(path).parent))
    with open(path, "wb") as f:
        for r in rows:
            f.write(orjson.dumps(r))
            f.write(b"\n")

def sanitize_doc_id(name: str) -> str:
    # Remove file extension, normalize separators to underscores, and convert to lowercase.
    # This ensures consistent document IDs across the system.
    base = pathlib.Path(name).stem
    base = re.sub(r'[^a-zA-Z0-9_\-]+', '_', base)
    return base.lower()

def chunk_text(text: str, max_tokens=1200, overlap=200):
    # Split text into overlapping chunks to maintain context while creating manageable units.
    # Overlap ensures semantic continuity between consecutive chunks.
    chunks = []
    cpt = 4  # chars per token (approximate)
    window = max_tokens * cpt  # Sliding window size in characters
    step = (max_tokens - overlap) * cpt  # Step size accounting for overlap
    for i, start in enumerate(range(0, len(text), step)):
        frag = text[start:start+window]
        if not frag.strip():
            continue
        chunks.append((i, frag))
    return chunks

# ========== Local Data File Handling ==========
def list_local_pdfs(data_root: pathlib.Path) -> List[str]:
    """
    Traverse data_root directory recursively and return relative POSIX paths of all PDFs.
    Used to discover all documents available for processing in the local data folder.
    """
    files: List[str] = []
    data_root = data_root.resolve()
    if not data_root.exists():
        return files

    for p in data_root.rglob("*.pdf"):
        rel = p.relative_to(data_root).as_posix()
        files.append(rel)
    return sorted(files)

def read_local_pdf_bytes(data_root: pathlib.Path, rel_path: str) -> bytes:
    # Load PDF file as binary data from the local data directory.
    p = (data_root / pathlib.Path(rel_path)).resolve()
    if not p.exists():
        raise FileNotFoundError(f"PDF file not found: {p}")
    return p.read_bytes()

# ========== PDF Processing Core Functions ==========
def process_pdf_bytes(pdf_bytes: bytes, source_path: str) -> Dict[str, Any]:
    # Extract text from each page of a PDF and compute token estimates.
    # Returns a curated document structure with metadata and page-level analysis.
    t0 = time.time()
    pages = []
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            for i, page in enumerate(doc):
                # Extract plain text from each page
                text = page.get_text("text") or ""
                pages.append({
                    "page": i + 1,
                    "text": text,
                    "tokens_est": estimate_tokens(text)
                })
    except Exception as e:
        raise RuntimeError(f"Error reading PDF {source_path}: {e}")

    # Structure the extracted data as a curated document for later processing
    curated = {
        "doc_id": sanitize_doc_id(source_path),
        "source_path": source_path,
        "title": pathlib.Path(source_path).stem,
        "doctype": None,
        "published_date": None,
        "pages": pages,
        "tables": [],
        "extraction": {
            "engine": "pymupdf",
            "ocr": False,  # OCR capability can be added via Azure Computer Vision
            "duration_ms": int((time.time() - t0) * 1000)
        },
        "created_utc": datetime.utcnow().isoformat() + "Z"
    }
    return curated

def curated_to_chunks(curated: Dict[str, Any], max_tokens=1200, overlap=200) -> List[Dict[str, Any]]:
    # Convert a curated document into semantic chunks for vector embedding.
    # Chunks maintain page-level metadata for source tracing and filtering.
    chunks_out = []
    doc_id = curated["doc_id"]
    doctype = curated.get("doctype")
    pub_date = curated.get("published_date")
    src = curated.get("source_path")

    # Iterate through each page and create chunks with metadata
    for p in curated["pages"]:
        text = p["text"] or ""
        for idx, frag in chunk_text(text, max_tokens=max_tokens, overlap=overlap):
            chunks_out.append({
                # Unique chunk identifier: doc_id_page_chunk
                "id": f"{doc_id}_p{p['page']}_c{idx}",
                "doc_id": doc_id,
                "page_start": p["page"],
                "page_end": p["page"],
                "chunk_index": idx,
                "text": frag,
                "metadata": {
                    "doctype": doctype,
                    "published_date": pub_date,
                    "source_path": src
                }
            })
    return chunks_out

def main():
    # Main execution flow: discover PDFs, process them, extract chunks, and track metrics.
    load_dotenv()
    container_name = os.getenv("CONTAINER_NAME", "corpus")
    
    # Load output directory paths from environment configuration
    out_curated_dir = pathlib.Path(os.getenv("CURATED_DIR", "out/curated"))
    out_chunks_dir = pathlib.Path(os.getenv("CHUNKS_DIR", "out/chunks"))
    out_manifest_dir = pathlib.Path(os.getenv("MANIFEST_DIR", "out/manifests"))
    energy_dir = pathlib.Path(os.getenv("ENERGY_DIR", "out/energy"))

    # Ensure all output directories exist
    ensure_dir(out_curated_dir)
    ensure_dir(out_chunks_dir)
    ensure_dir(out_manifest_dir)
    ensure_dir(energy_dir)

    # Discover all PDF files in the local data directory
    data_root = pathlib.Path("data").resolve()
    print(f"Discovering PDFs in local directory '{data_root}' ...")
    blobs = list_local_pdfs(data_root)
    if not blobs:
        print("No PDF files found in data/. Place PDF files in the 'data/' directory.")
        return

    # Initialize processing run with timestamp and metrics tracking
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%SZ")
    stats = {
        "run_id": run_id,
        "container": container_name,
        "data_root": str(data_root),
        "docs_processed": 0,
        "total_pages": 0,
        "est_tokens": 0,
        "duration_ms": 0,
        "errors": []
    }
    
    # Initialize energy emissions tracker with environment configuration
    tracker = EmissionsTracker(
        project_name="pdf-processing",
        output_dir=str(energy_dir),
        save_to_file=bool(os.getenv("SAVE_TO_FILE", "True").lower() == "true"),
        country=os.getenv("COUNTRY", "AUTO")
    )
    tracker.start()
    
    t_run = time.time()

    # Process each discovered PDF file
    for name in tqdm(blobs, desc="Processing PDFs"):
        try:
            # Read PDF binary data and extract text structure
            pdf_bytes = read_local_pdf_bytes(data_root, name)
            curated = process_pdf_bytes(pdf_bytes, source_path=name)

            # Save the curated document (complete extraction with metadata)
            doc_id = curated["doc_id"]
            curated_path = out_curated_dir / f"{doc_id}.json"
            save_json(str(curated_path), curated)

            # Create and save semantic chunks for embedding
            chunks = curated_to_chunks(curated, max_tokens=1200, overlap=200)
            chunks_path = out_chunks_dir / f"{doc_id}.jsonl"
            save_jsonl(str(chunks_path), chunks)

            # Update processing statistics
            stats["docs_processed"] += 1
            stats["total_pages"] += len(curated["pages"])
            stats["est_tokens"] += sum(p["tokens_est"] for p in curated["pages"])

        except Exception as e:
            msg = f"{name}: {e}"
            stats["errors"].append(msg)
            print("ERROR:", msg)

    stats["duration_ms"] = int((time.time() - t_run) * 1000)
    
    # Capture energy emissions from CodeCarbon tracker
    try:
        emissions: float = tracker.stop()  # Returns CO2 equivalent
        # Try different attribute paths for energy (CodeCarbon API variations)
        try:
            stats["energy_kWh"] = tracker._total_energy.kWh
        except AttributeError:
            try:
                stats["energy_kWh"] = float(tracker._total_energy)
            except:
                stats["energy_kWh"] = 0.0
        stats["emissions_kgCO2"] = emissions
    except Exception as e:
        print(f"Warning: Error capturing emissions data: {e}")
        stats["energy_kWh"] = 0.0
        stats["emissions_kgCO2"] = 0.0

    # Save run manifest with complete statistics
    manifest_path = out_manifest_dir / f"manifest_{run_id}.json"
    save_json(str(manifest_path), stats)
    print(f"\nManifest saved to: {manifest_path}")
    print(f"Summary: {stats['docs_processed']} docs, {stats['total_pages']} pages, ~{stats['est_tokens']} tokens, {stats['duration_ms']} ms")
    print(f"Energy estimate: {stats['energy_kWh']:.4f} kWh, Emissions: {stats['emissions_kgCO2']:.6f} kg CO2eq")
    if stats["errors"]:
        print(f"Errors encountered ({len(stats['errors'])}). Check {manifest_path}")
        

if __name__ == "__main__":
    main()
