"""Download and extract text from open-access PDFs of key Step D papers for direct reading & Step H checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIT_DIR = PROJECT_ROOT / "results" / "literature_sources"
TEXT_DIR = LIT_DIR / "texts"
PDF_DIR = LIT_DIR / "pdfs"

def _build_headers() -> dict[str, str]:
    contact_email = os.environ.get("CONTACT_EMAIL", "").strip()
    if not contact_email:
        raise RuntimeError(
            "CONTACT_EMAIL environment variable must be set before running literature full-text extraction "
            "(no default is provided)."
        )
    return {
        "User-Agent": f"BCI-Study-Verifier/1.0 (Saveetha Engineering College; mailto:{contact_email})"
    }


HEADERS: dict[str, str] = {}

OA_PDF_URLS = {
    "kosmyna2016": "https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2016.00416/pdf",
    "cariello2023": "https://www.mdpi.com/2411-5134/8/4/91/pdf",
    "douglas2025": "https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2025.1718713/pdf",
    "fatima2013": "https://www.mdpi.com/1424-8220/13/2/2682/pdf",
    "gramfort2013": "https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2013.00267/pdf",
    "muraoka2024": "https://arxiv.org/pdf/2407.17936",
    "adaptive_erp2017": "https://arxiv.org/pdf/1707.00375",
    "chevallier2024_moabb": "https://arxiv.org/pdf/2404.15319",
}


def main() -> int:
    HEADERS.clear()
    HEADERS.update(_build_headers())
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads((LIT_DIR / "verified_sources.json").read_text(encoding="utf-8"))

    # Add OA URLs from OpenAlex if not hardcoded
    for k, rec in data["verified"].items():
        if k not in OA_PDF_URLS:
            oa_url = (rec.get("openalex") or {}).get("oa_url")
            if oa_url and ("pdf" in oa_url.lower() or "arxiv.org" in oa_url.lower() or "pmc" in oa_url.lower()):
                OA_PDF_URLS[k] = oa_url

    for key, url in OA_PDF_URLS.items():
        pdf_path = PDF_DIR / f"{key}.pdf"
        txt_path = TEXT_DIR / f"{key}_full.txt"
        try:
            r = requests.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
            ct = r.headers.get("content-type", "")
            if r.status_code == 200 and ("pdf" in ct.lower() or r.content[:4] == b"%PDF"):
                pdf_path.write_bytes(r.content)
                reader = PdfReader(str(pdf_path))
                pages_txt = [pg.extract_text() or "" for pg in reader.pages]
                full_txt = "\n".join(pages_txt)
                txt_path.write_text(full_txt, encoding="utf-8")
                print(f"[PDF OK] {key:22s} | pages={len(reader.pages)} | chars={len(full_txt)}", flush=True)
            else:
                print(f"[SKIP]   {key:22s} | status={r.status_code} ct={ct}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERR]    {key:22s} | {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
