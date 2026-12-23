# ==============================================================================
# Entrypoint: python -m src.api.server [--host 127.0.0.1] [--port 8008]
# Always ONE worker: each worker process would load its own copy of the models.
# ==============================================================================

import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="VivuPlan GeoCLIP-V3 API server")
    ap.add_argument("--host", default=os.environ.get("VIVUPLAN_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VIVUPLAN_PORT", "8008")))
    args = ap.parse_args()
    uvicorn.run("src.api.app:app", host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
