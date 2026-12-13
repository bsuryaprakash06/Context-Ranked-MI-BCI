"""Download verified CC0 assets (Poly Haven HDRI/PBR textures & Kenney Animated Characters) into demo/assets_src/.

Every download source was verified CC0 on its live webpage and is recorded in demo/ASSETS.md.
Downloaded binary assets remain untracked in git (.gitignore).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx

DEMO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_SRC = DEMO_ROOT / "assets_src"
POLYHAVEN_DIR = ASSETS_SRC / "polyhaven"
KENNEY_DIR = ASSETS_SRC / "kenney_animated_characters_1"

POLYHAVEN_HDRIS = ("small_empty_room_3",)
POLYHAVEN_TEXTURES = ("laminate_floor_02", "plastered_wall_04", "fine_grained_wood")
KENNEY_PAGE = "https://kenney.nl/assets/animated-characters-1"
KENNEY_DL_ID = "6173736574732f616e696d617465642d636861726163746572732d70726f7461676f6e69737473"


def _download_file(client: httpx.Client, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with client.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_bytes(65536):
                f.write(chunk)


def fetch_polyhaven(client: httpx.Client) -> None:
    lic = client.get("https://polyhaven.com/license", follow_redirects=True, timeout=20.0)
    lic.raise_for_status()
    if "CC0" not in lic.text:
        raise RuntimeError("Failed to confirm CC0 license text on https://polyhaven.com/license")

    for h_id in POLYHAVEN_HDRIS:
        info = client.get(f"https://api.polyhaven.com/files/{h_id}", timeout=20.0).json()
        url = info["hdri"]["1k"]["hdr"]["url"]
        dest = POLYHAVEN_DIR / h_id / f"{h_id}_1k.hdr"
        _download_file(client, url, dest)
        print(f"Poly Haven HDRI ready: {dest.relative_to(DEMO_ROOT)} ({dest.stat().st_size // 1024} KiB)")

    for t_id in POLYHAVEN_TEXTURES:
        info = client.get(f"https://api.polyhaven.com/files/{t_id}", timeout=20.0).json()
        for map_key in ("Diffuse", "nor_gl", "arm"):
            if map_key not in info:
                continue
            fmt = "jpg" if "jpg" in info[map_key]["1k"] else "png"
            url = info[map_key]["1k"][fmt]["url"]
            fname = Path(url).name
            dest = POLYHAVEN_DIR / t_id / fname
            _download_file(client, url, dest)
            print(f"Poly Haven texture ready: {dest.relative_to(DEMO_ROOT)} ({dest.stat().st_size // 1024} KiB)")


def fetch_kenney_character(client: httpx.Client) -> None:
    page = client.get(KENNEY_PAGE, follow_redirects=True, timeout=20.0)
    page.raise_for_status()
    if "CC0" not in page.text:
        raise RuntimeError(f"Failed to verify CC0 mention on {KENNEY_PAGE}")

    zip_path = KENNEY_DIR / "kenney_animated_characters_1.zip"
    if not zip_path.exists():
        link_resp = client.get(
            f"https://kenney.nl/download-link/{KENNEY_DL_ID}",
            headers={"Referer": KENNEY_PAGE},
            timeout=20.0,
        )
        link_resp.raise_for_status()
        dl_url = link_resp.json()["url"]
        _download_file(client, dl_url, zip_path)

    extract_dir = KENNEY_DIR / "extracted"
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    files = sorted(p.relative_to(extract_dir).as_posix() for p in extract_dir.rglob("*") if p.is_file())
    print(f"Kenney Animated Characters 1 extracted ({len(files)} files): {files[:15]}")


def main() -> int:
    with httpx.Client() as client:
        fetch_polyhaven(client)
        fetch_kenney_character(client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
