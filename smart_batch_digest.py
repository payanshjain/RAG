"""
Smart Batch Ingestion - Handles Large Documents

This version splits large documents into smaller parts before uploading.
"""

import os
import time
import requests
from pathlib import Path

API_URL = "http://localhost:8000/api/v1/ingest-text"
DOCUMENTS_FOLDER = "./documents"
MAX_CHARS_PER_UPLOAD = 20000  # Split docs larger than this

def split_large_text(text: str, max_chars: int) -> list[str]:
    """Split text into chunks that won't timeout."""
    if len(text) <= max_chars:
        return [text]
    
    # Split by paragraphs
    paragraphs = text.split('\n\n')
    
    chunks = []
    current_chunk = ""
    
    for para in paragraphs:
        if len(current_chunk) + len(para) < max_chars:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + "\n\n"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

def ingest_text(text: str, metadata: dict, part_num: int = None) -> dict:
    """Ingest a single text chunk."""
    
    if part_num:
        metadata['part'] = part_num
        print(f"   📦 Part {part_num} (size: {len(text)} chars)")
    else:
        print(f"   📤 Uploading... (size: {len(text)} chars)")
    
    payload = {
        "text": text,
        "metadata": metadata,
        "max_tokens": 512,
        "overlap": 50
    }
    
    try:
        start_time = time.time()
        response = requests.post(API_URL, json=payload, timeout=600)  # 10 min
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            print(f"      ✅ Success! ({elapsed:.1f}s)")
            return result
        else:
            print(f"      ❌ Failed: {response.status_code}")
            print(f"         Error: {response.text[:200]}")
            return None
            
    except requests.exceptions.Timeout:
        print(f"      ⏱️  Timeout! (took more than 10 minutes)")
        return None
    except Exception as e:
        print(f"      ❌ Error: {e}")
        return None

def ingest_file(file_path: str) -> dict:
    """Ingest a file, splitting if too large."""
    print(f"📄 Processing: {file_path}")
    
    # Read file
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Base metadata
    base_metadata = {
        "filename": os.path.basename(file_path),
        "source": "batch_upload",
        "file_path": file_path
    }
    
    file_size = len(text)
    print(f"   📊 File size: {file_size:,} chars")
    
    # Check if we need to split
    if file_size > MAX_CHARS_PER_UPLOAD:
        print(f"   ⚠️  Large file! Splitting into parts...")
        chunks = split_large_text(text, MAX_CHARS_PER_UPLOAD)
        print(f"   📦 Split into {len(chunks)} parts")
        
        # Upload each part
        results = []
        for i, chunk in enumerate(chunks, 1):
            result = ingest_text(chunk, base_metadata.copy(), part_num=i)
            results.append(result)
            
            if i < len(chunks):
                time.sleep(2)  # Brief pause between parts
        
        # Return summary
        successful = sum(1 for r in results if r)
        print(f"   ✅ Completed: {successful}/{len(chunks)} parts uploaded")
        return {"parts": len(chunks), "successful": successful}
    else:
        # Small file - upload directly
        return ingest_text(text, base_metadata)

def batch_ingest(folder_path: str):
    """Ingest all documents in a folder."""
    
    print("=" * 70)
    print("📚 SMART BATCH DOCUMENT INGESTION")
    print(f"   Max size per upload: {MAX_CHARS_PER_UPLOAD:,} chars")
    print("=" * 70)
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return
    
    # Get all text files
    extensions = ['.txt', '.md', '.markdown']
    files = []
    for ext in extensions:
        files.extend(Path(folder_path).glob(f"*{ext}"))
    
    if not files:
        print(f"❌ No documents found in {folder_path}")
        return
    
    print(f"\n📊 Found {len(files)} documents to process")
    print("-" * 70)
    
    # Process each file
    successful = 0
    failed = 0
    total_time = 0
    total_parts = 0
    
    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] ", end="")
        
        start = time.time()
        result = ingest_file(str(file_path))
        elapsed = time.time() - start
        
        total_time += elapsed
        
        if result:
            successful += 1
            if isinstance(result, dict) and 'parts' in result:
                total_parts += result['parts']
        else:
            failed += 1
        
        # Pause between files
        if i < len(files):
            time.sleep(2)
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 INGESTION COMPLETE")
    print("=" * 70)
    print(f"✅ Files processed: {successful}/{len(files)}")
    print(f"📦 Total parts uploaded: {total_parts}")
    print(f"❌ Failed: {failed}")
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"⏱️  Average per file: {total_time/len(files):.1f}s")
    print("=" * 70)

if __name__ == "__main__":
    batch_ingest(DOCUMENTS_FOLDER)