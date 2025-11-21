"""Clean all indexes and rebuild from scratch."""
import shutil
import os
from backend.ingestion import IngestionManager

print("Cleaning all indexes...")
print("=" * 60)

# Remove the entire indexes directory
if os.path.exists('indexes'):
    shutil.rmtree('indexes')
    print("✅ Removed indexes/ directory")

# Remove pickle files from data directory
data_files = ['haystack_documents.pkl', 'vanilla_index.faiss', 'vanilla_chunks.pkl', 'meta.json']
for f in data_files:
    fpath = os.path.join('data', f)
    if os.path.exists(fpath):
        os.remove(fpath)
        print(f"✅ Removed {fpath}")

print("\n" + "=" * 60)
print("Rebuilding all indexes...")
print("=" * 60 + "\n")

# Rebuild everything
mgr = IngestionManager('data')
result = mgr.process()

print('\nIngestion Results:')
print("=" * 60)
for r in result:
    status_icon = "✅" if r.status in ["built", "cached"] else "❌"
    print(f'{status_icon} {r.method:12} | Status: {r.status:8} | Chunks: {r.chunks_indexed:3}')

print("\n" + "=" * 60)
print("✅ Clean rebuild complete! Restart the Streamlit app.")
print("=" * 60)
