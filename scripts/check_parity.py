"""ONNX vs trained-path parity check. Owner: C.

STUB: prints STUB and exits 0. The real check (task P2) compares ONNX and sentence-transformers
embeddings (cosine >= 0.999 on 500 val queries) and served vs cached probabilities / decisions.

    python scripts/check_parity.py
"""
import sys


def main() -> int:
    print("STUB check_parity: not implemented, NOT checking ONNX parity.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
