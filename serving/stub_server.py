"""Stub API server for B (UI, canary, traffic replay development). Owner: C.

    uvicorn serving.stub_server:app --port 8000

Same routes and JSON shapes as the real service (contracts section 2), fake scores, in-memory Redis,
CORS open to any origin. Never deploy this.
"""
import os

import fakeredis

from serving.app import create_app
from serving.head import StubHead
from serving.onnx_encoder import HashEncoder

os.environ.setdefault("METRICS_TOKEN", "dev-token")  # curl -H "Authorization: Bearer dev-token" :8000/metrics

app = create_app(
    redis=fakeredis.FakeRedis(decode_responses=True),
    head=StubHead(),
    encoder=HashEncoder(),
    cors_origins=["*"],
)
