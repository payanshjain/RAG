import os
import time
import requests
from pathlib import Path

# Configuration
API_URL = "http://localhost:8000/api/v1/ingest-text"
DOCUMENTS_FOLDER = "./documents"  # Change this to your folder

def ingest_file(file_path: str) -> dict:
    """Ingest a single file."""
    print(f"📄 Processing: {file_path}")
    
    # Read file content
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Prepare payload
    payload = {
        "text": text,
        "metadata": {
            "filename": os.path.basename(file_path),
            "source": "batch_upload",
            "file_path": file_path
        },
        "max_tokens": 512,
        "overlap": 50
    }
    
    # Send request
    try:
        print(f"   Uploading... (size: {len(text)} chars)")
        start_time = time.time()
        
        response = requests.post(API_URL, json=payload, timeout=30000)  # 5 min timeout
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Success! ({elapsed:.1f}s)")
            print(f"      Status: {result.get('status')}")
            print(f"      Message: {result.get('message')}")
            return result
        else:
            print(f"   ❌ Failed: {response.status_code}")
            print(f"      Error: {response.text}")
            return None
            
    except requests.exceptions.Timeout:
        print(f"   ⏱️  Timeout! (took more than 5 minutes)")
        return None
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

def batch_ingest(folder_path: str):
    """Ingest all documents in a folder."""
    
    print("=" * 70)
    print("📚 BATCH DOCUMENT INGESTION")
    print("=" * 70)
    
    # Check folder exists
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        print(f"   Create it and add your .txt or .md files!")
        return
    
    # Get all text files
    extensions = ['.txt', '.md', '.markdown']
    files = []
    
    for ext in extensions:
        files.extend(Path(folder_path).glob(f"*{ext}"))
    
    if not files:
        print(f"❌ No documents found in {folder_path}")
        print(f"   Looking for: {', '.join(extensions)}")
        return
    
    print(f"\n📊 Found {len(files)} documents to process")
    print("-" * 70)
    
    # Process each file
    successful = 0
    failed = 0
    total_time = 0
    
    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] ", end="")
        
        start = time.time()
        result = ingest_file(str(file_path))
        elapsed = time.time() - start
        
        total_time += elapsed
        
        if result:
            successful += 1
        else:
            failed += 1
        
        if i < len(files):
            time.sleep(1)
    
    print("\n" + "=" * 70)
    print("📊 INGESTION COMPLETE")
    print("=" * 70)
    print(f"✅ Successful: {successful}")
    print(f"❌ Failed: {failed}")
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"⏱️  Average per document: {total_time/len(files):.1f}s")
    print("=" * 70)

if __name__ == "__main__":
    batch_ingest(DOCUMENTS_FOLDER)