import os

# The server builds its provider at import; give it dummy Azure settings so
# tests never need real keys (no test makes a real model call).
os.environ.setdefault("TUTOR_PROVIDER", "azure")
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
os.environ.setdefault("AZURE_OPENAI_API_KEY", "test-key")
