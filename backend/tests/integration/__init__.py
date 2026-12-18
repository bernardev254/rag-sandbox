"""Integration tests that call live external services.

These are placeholders that only run when explicitly enabled, so the default
test run stays hermetic. Enable with:

    RUN_INTEGRATION_TESTS=1 JINA_API_KEY=... pytest -m integration

Qdrant is exercised in tests/integration/test_qdrant_live.py.
"""
