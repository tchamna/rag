"""Re-run ingestion to rebuild all indices."""
from backend.ingestion import IngestionManager
import os

# Clean up old indices to force rebuild
files_to_remove = ['haystack_documents.pkl', 'vanilla_index.faiss', 'vanilla_chunks.pkl']
for f in files_to_remove:
    fpath = os.path.join('data', f)
    if os.path.exists(fpath):
        os.remove(fpath)
        print(f"Removed {fpath}")

print("\nRunning ingestion...")
mgr = IngestionManager('data')
result = mgr.process()

print('\nIngestion Results:')
for r in result:
    status_icon = "✅" if r.status in ["built", "cached"] else "❌"
    print(f'{status_icon} {r.method}: {r.status} - {r.chunks_indexed} chunks{f" - ERROR: {r.error}" if r.error else ""}')
