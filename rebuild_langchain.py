"""Force rebuild only LangChain Chroma index."""
import shutil
import os
from backend.ingestion import IngestionManager

print("Force rebuilding LangChain Chroma index...")
print("=" * 60)

# Remove only LangChain Chroma index
chroma_path = os.path.join('indexes', 'data_langchain')
if os.path.exists(chroma_path):
    shutil.rmtree(chroma_path)
    print(f"✅ Removed {chroma_path}")

# Clear cache to force rebuild
meta_file = os.path.join('data', 'meta.json')
if os.path.exists(meta_file):
    import json
    with open(meta_file, 'r') as f:
        meta = json.load(f)
    if 'langchain' in meta:
        del meta['langchain']
    with open(meta_file, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"✅ Cleared LangChain cache from meta.json")

print("\n" + "=" * 60)
print("Rebuilding LangChain index...")
print("=" * 60 + "\n")

# Rebuild
mgr = IngestionManager('data')
result = mgr.process()

print('\nIngestion Results:')
print("=" * 60)
for r in result:
    status_icon = "✅" if r.status in ["built", "cached"] else "❌"
    print(f'{status_icon} {r.method:12} | Status: {r.status:8} | Chunks: {r.chunks_indexed:3}')

print("\n" + "=" * 60)
print("✅ Rebuild complete! Try your query again in the browser.")
print("=" * 60)
