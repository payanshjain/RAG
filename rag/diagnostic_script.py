"""
Quick diagnostic script to check your RAG project structure.
Run this to help identify the issue.

Usage:
    python diagnostic_script.py
"""

import sys
import os
from pathlib import Path

def check_imports():
    """Try to import key components and report status."""
    print("=" * 60)
    print("RAG System Diagnostic")
    print("=" * 60)
    
    # Test imports
    tests = [
        ("rag.config", "MasterConfig"),
        ("rag.api.config", "APIConfig"),
        ("rag.vectorstore", "VectorStore"),
        ("rag.retrieval", "DenseRetriever"),
    ]
    
    results = []
    for module_path, class_name in tests:
        try:
            module = __import__(module_path, fromlist=[class_name])
            if hasattr(module, class_name):
                results.append(f"✅ {module_path}.{class_name} - FOUND")
            else:
                results.append(f"❌ {module_path}.{class_name} - MODULE OK, CLASS MISSING")
                results.append(f"   Available: {[x for x in dir(module) if not x.startswith('_')]}")
        except ImportError as e:
            results.append(f"❌ {module_path}.{class_name} - IMPORT ERROR")
            results.append(f"   Error: {e}")
    
    print("\nImport Status:")
    print("-" * 60)
    for result in results:
        print(result)
    
    # Check file structure
    print("\n" + "=" * 60)
    print("File Structure Check")
    print("=" * 60)
    
    base = Path("rag")
    if not base.exists():
        print("❌ 'rag' directory not found! Are you in the right directory?")
        return
    
    important_files = [
        "rag/config.py",
        "rag/config/__init__.py",
        "rag/api/config.py",
        "rag/vectorstore/__init__.py",
    ]
    
    for filepath in important_files:
        path = Path(filepath)
        if path.exists():
            print(f"✅ {filepath}")
        else:
            print(f"❌ {filepath} - NOT FOUND")

if __name__ == "__main__":
    # Check if we're in the right directory
    if not Path("rag").exists():
        print("⚠️  'rag' directory not found!")
        print("Please run this script from: C:\\Users\\payan\\Desktop\\RAG")
        sys.exit(1)
    
    check_imports()
    
    print("\n" + "=" * 60)
    print("Next Steps:")
    print("=" * 60)
    print("1. Fix any ❌ issues above")
    print("2. Share the output with Claude if you need help")
    print("3. If MasterConfig is missing, we'll need to create it")