"""Package runtime 3D house, avatar, baked lightmaps, and HDRI into a redistributable release zip."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.backend.config import RELEASE_ZIP_NAME, REQUIRED_RUNTIME_ASSETS

PUBLIC_ASSETS = DEMO_DIR / "frontend" / "public" / "assets"
RELEASES_DIR = DEMO_DIR / "releases"
ZIP_OUT = RELEASES_DIR / RELEASE_ZIP_NAME

ASSETS_LICENSE_TXT = """Context-Ranked Motor-Imagery Smart-Home Demo — Runtime 3D Assets Bundle
Banner: Simulated decoder and households. Not a real BCI. No patient data.

This archive contains the 21 runtime files extracted under demo/frontend/public/assets/:

1. External CC0 1.0 Universal Assets (Kenney & Poly Haven):
   - Rigged Avatar & Idle/Walk Clips (avatar.glb):
     Animated Characters 1 by Kenney (https://kenney.nl/assets/animated-characters-1)
     License: CC0 1.0 Universal (Public Domain)
   - HDRI Environment (env/small_empty_room_3_1k.hdr):
     Sergej Majboroda / Poly Haven (https://polyhaven.com/a/small_empty_room_3)
     License: CC0 1.0 Universal
   - Embedded PBR Surface Textures inside Room GLBs (laminate_floor_02, plastered_wall_04, fine_grained_wood):
     Poly Haven (https://polyhaven.com/license)
     License: CC0 1.0 Universal

2. Project-Authored Geometry, Procedural Artworks/Tiles & Baked Lightmaps (MIT License):
   - Room GLBs (bedroom_1.glb, living_room.glb, kitchen.glb, hallway.glb, bathroom.glb,
     bedroom_2.glb, shared_exterior.glb) and 12 day/night lightmaps (baked/lm_*.png):
     Authored via headless Blender 5.1 Python scripts in demo/blender/ under the
     repository MIT License (see root LICENSE and demo/ASSETS.md).
"""


def build_release_zip(asset_root: Path = PUBLIC_ASSETS, out_zip: Path = ZIP_OUT) -> dict:
    missing = [rel for rel in REQUIRED_RUNTIME_ASSETS if not (asset_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Cannot build release zip; missing {len(missing)} assets under {asset_root}: {missing}"
        )

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    manifest_entries = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in REQUIRED_RUNTIME_ASSETS:
            src = asset_root / rel
            data = src.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            manifest_entries.append({"path": f"assets/{rel}", "bytes": len(data), "sha256": sha})
            zf.write(src, arcname=f"assets/{rel}")

        zf.writestr("ASSETS_LICENSE.txt", ASSETS_LICENSE_TXT)
        manifest = {
            "package": RELEASE_ZIP_NAME,
            "extract_target": "demo/frontend/public/",
            "file_count": len(manifest_entries),
            "total_uncompressed_bytes": sum(e["bytes"] for e in manifest_entries),
            "licenses": {
                "external_sources": "CC0 1.0 Universal (Kenney Animated Characters 1 + Poly Haven HDRI/PBR)",
                "project_authored_geometry_and_lightmaps": "MIT License (repository root LICENSE)",
            },
            "files": manifest_entries,
        }
        zf.writestr("ASSETS_MANIFEST.json", json.dumps(manifest, indent=2))

    zip_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    result = {
        "zip_path": str(out_zip),
        "zip_size_bytes": out_zip.stat().st_size,
        "zip_sha256": zip_sha,
        "file_count": len(manifest_entries),
        "total_uncompressed_bytes": sum(e["bytes"] for e in manifest_entries),
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    build_release_zip()
