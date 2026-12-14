"""Single-command local launcher for Context-Ranked Motor-Imagery Smart-Home Demo (simulated)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    dist_index = DEMO_DIR / "frontend" / "dist" / "index.html"
    if not dist_index.is_file():
        raise SystemExit(
            "Built frontend not found at demo/frontend/dist/index.html.\n"
            "Build it first with:\n"
            "  npm --prefix demo/frontend install\n"
            "  npm --prefix demo/frontend run build"
        )

    import uvicorn
    from demo.backend.config import BANNER_TEXT, DEFAULT_PORT, HOST, WORKING_TITLE, check_runtime_assets

    assets = check_runtime_assets()
    port = int(os.environ.get("BCI_DEMO_PORT", str(DEFAULT_PORT)))
    print(f"{WORKING_TITLE}")
    print(f"Banner: {BANNER_TEXT}")
    if not assets["ready"]:
        print(
            f"[WARNING] Missing {assets['missing_count']}/{assets['total_required']} 3D assets under {assets['active_root']}."
        )
        for line in assets["instructions"]:
            print(f"  - {line}")
        print("The server will launch and show recovery instructions in the browser.")
    print(f"Serving local-only demo at http://{HOST}:{port}/")
    uvicorn.run("demo.backend.app:app", host=HOST, port=port, log_level="info")


if __name__ == "__main__":
    main()
