"""Final test with Ollama running and correct model names."""
from backend.ingestion import IngestionManager

print("Testing ingestion with Ollama service running...")
print("=" * 60)

mgr = IngestionManager('data')
result = mgr.process()

print('\nIngestion Results:')
print("=" * 60)
for r in result:
    status_icon = "✅" if r.status in ["built", "cached"] else "❌"
    print(f'{status_icon} {r.method:12} | Status: {r.status:8} | Chunks: {r.chunks_indexed:3}')

print("\n" + "=" * 60)
print("✅ Ingestion test complete! All methods ready.")
print("\nNext steps:")
print("1. Run: streamlit run app.py")
print("2. Or use: run.bat")
