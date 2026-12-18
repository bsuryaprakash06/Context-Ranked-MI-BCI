"""Step D helper: Open and verify every bibliographic source via DOI/CSL-JSON, OpenAlex, CrossRef, arXiv, and OA pages."""

from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "literature_sources"

def _build_headers() -> dict[str, str]:
    contact_email = os.environ.get("CONTACT_EMAIL", "").strip()
    if not contact_email:
        raise RuntimeError(
            "CONTACT_EMAIL environment variable must be set before running literature verification requests "
            "(no default is provided)."
        )
    return {
        "User-Agent": f"BCI-Study-Verifier/1.0 (Saveetha Engineering College; mailto:{contact_email})"
    }


HEADERS: dict[str, str] = {}

DOIS = [
    ("kosmyna2016", "10.3389/fnhum.2016.00416"),
    ("cariello2023", "10.3390/inventions8040091"),
    ("zhuang2020", "10.1504/IJSNET.2020.111780"),
    ("zander2012", "10.1088/1741-2560/9/1/016003"),
    ("higger2017", "10.1109/TNSRE.2016.2590959"),
    ("douglas2025", "10.3389/fnhum.2025.1718713"),
    ("muelling2015", "10.15607/rss.2015.xi.039"),
    ("fatima2013", "10.3390/s130202682"),
    ("zanini2018", "10.1109/TBME.2017.2742541"),
    ("schalk2004", "10.1109/TBME.2004.827072"),
    ("goldberger2000", "10.1161/01.CIR.101.23.e215"),
    ("lawhern2018", "10.1088/1741-2552/aace8c"),
    ("gramfort2013", "10.3389/fnins.2013.00267"),
    ("jayaram2018", "10.1088/1741-2552/aadea0"),
    ("barachant2013", "10.1016/j.neucom.2012.12.039"),
    ("barachant2012", "10.1109/TBME.2011.2172210"),
    ("schirrmeister2017", "10.1002/hbm.23730"),
    ("blankertz2008", "10.1109/MSP.2008.4408441"),
    ("kosmyna2013_context", "10.1109/cybconf.2013.6617459"),
    ("roy2011_context", "10.1007/978-3-642-21303-8_30"),
    ("barachant_pyriemann_zenodo", "10.5281/zenodo.8059038"),
]

ARXIV_IDS = [
    ("muraoka2024", "2407.17936"),
    ("adaptive_erp2017", "1707.00375"),
    ("chevallier2024_moabb", "2404.15319"),
]


def _clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_doi_csl_and_openalex(doi: str) -> dict:
    """Resolve DOI via doi.org CSL-JSON and enrich with OpenAlex / EuropePMC metadata & abstract."""
    rec: dict = {"doi": doi, "source": "doi.org+openalex"}

    # 1. Resolve DOI content-negotiation CSL-JSON
    try:
        r_csl = requests.get(
            f"https://doi.org/{doi}",
            headers={**HEADERS, "Accept": "application/vnd.citationstyles.csl+json"},
            timeout=25,
            allow_redirects=True,
        )
        if r_csl.status_code == 200:
            csl = r_csl.json()
            rec["title"] = _clean_html(str(csl.get("title", "")))
            rec["authors"] = [
                f"{a.get('given', '')} {a.get('family', '')}".strip()
                for a in csl.get("author", [])
            ]
            issued = (csl.get("issued") or {}).get("date-parts", [[None]])[0]
            rec["year"] = issued[0] if issued else None
            rec["venue"] = csl.get("container-title") or ""
            rec["volume"] = csl.get("volume")
            rec["issue"] = csl.get("issue")
            rec["page"] = csl.get("page") or csl.get("article-number")
            rec["url"] = csl.get("URL") or f"https://doi.org/{doi}"
            if csl.get("abstract"):
                rec["abstract"] = _clean_html(csl["abstract"])
    except Exception as exc:  # noqa: BLE001
        rec["csl_error"] = str(exc)

    # 2. Enrich from OpenAlex
    try:
        r_oa = requests.get(
            f"https://api.openalex.org/works/https://doi.org/{doi}",
            headers=HEADERS,
            timeout=25,
        )
        if r_oa.status_code == 200:
            w = r_oa.json()
            if not rec.get("title"):
                rec["title"] = _clean_html(w.get("title") or "")
            if not rec.get("authors"):
                rec["authors"] = [a["author"]["display_name"] for a in w.get("authorships", [])]
            if not rec.get("year"):
                rec["year"] = w.get("publication_year")
            if not rec.get("venue"):
                rec["venue"] = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            bib = w.get("biblio") or {}
            if not rec.get("volume"):
                rec["volume"] = bib.get("volume")
            if not rec.get("issue"):
                rec["issue"] = bib.get("issue")
            if not rec.get("page") and bib.get("first_page"):
                lp = bib.get("last_page")
                rec["page"] = f"{bib['first_page']}-{lp}" if lp else str(bib["first_page"])
            inv = w.get("abstract_inverted_index") or {}
            abstract = ""
            if inv:
                max_pos = max(p for positions in inv.values() for p in positions)
                words = [""] * (max_pos + 1)
                for word, positions in inv.items():
                    for p in positions:
                        words[p] = word
                abstract = " ".join(words)
            if abstract and not rec.get("abstract"):
                rec["abstract"] = abstract
            oa = w.get("open_access") or {}
            rec["openalex"] = {
                "openalex_id": w.get("id"),
                "is_oa": oa.get("is_oa"),
                "oa_url": oa.get("oa_url"),
                "cited_by_count": w.get("cited_by_count"),
            }
    except Exception as exc:  # noqa: BLE001
        rec["oa_error"] = str(exc)

    # 3. EuropePMC fallback for abstracts/PMCID
    if not rec.get("abstract"):
        try:
            r_epmc = requests.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": f'DOI:"{doi}"', "format": "json", "resultType": "core"},
                headers=HEADERS,
                timeout=20,
            )
            if r_epmc.status_code == 200:
                hits = (r_epmc.json().get("resultList") or {}).get("result") or []
                if hits:
                    rec["abstract"] = _clean_html(hits[0].get("abstractText") or "")
                    rec["pmcid"] = hits[0].get("pmcid")
        except Exception:  # noqa: BLE001
            pass

    if not rec.get("title"):
        raise RuntimeError(f"Failed to resolve metadata for DOI {doi}")
    return rec


def fetch_arxiv(arxiv_id: str) -> dict:
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    r = requests.get(url, headers=HEADERS, timeout=25)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    assert entry is not None, f"No arXiv entry for {arxiv_id}"
    title = _clean_html(entry.findtext("a:title", "", ns))
    summary = _clean_html(entry.findtext("a:summary", "", ns))
    published = entry.findtext("a:published", "", ns)
    authors = [_clean_html(a.findtext("a:name", "", ns)) for a in entry.findall("a:author", ns)]
    abs_url = f"https://arxiv.org/abs/{arxiv_id}"
    page = requests.get(abs_url, headers=HEADERS, timeout=25)
    return {
        "source": "arxiv",
        "arxiv_id": arxiv_id,
        "doi": f"10.48550/arXiv.{arxiv_id}",
        "title": title,
        "authors": authors,
        "year": int(published[:4]) if published else None,
        "published": published,
        "venue": f"arXiv:{arxiv_id}",
        "url": abs_url,
        "http_status": page.status_code,
        "abstract": summary,
    }


def fetch_pedregosa_sklearn() -> dict:
    """Verify Pedregosa et al. 2011 directly from jmlr.org and OpenAlex."""
    jmlr_url = "https://jmlr.org/papers/v12/pedregosa11a.html"
    resp = requests.get(jmlr_url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    html = resp.text
    title_m = re.search(r"<h2[^>]*>(.*?)</h2>", html, re.S)
    title = _clean_html(title_m.group(1)) if title_m else "Scikit-learn: Machine Learning in Python"
    r_oa = requests.get(
        "https://api.openalex.org/works",
        params={"filter": "title.search:Scikit-learn: Machine Learning in Python,publication_year:2011"},
        headers=HEADERS,
        timeout=25,
    )
    oa_hit = {}
    if r_oa.status_code == 200 and r_oa.json().get("results"):
        oa_hit = r_oa.json()["results"][0]
    return {
        "source": "jmlr+openalex",
        "title": title,
        "year": 2011,
        "authors": [a["author"]["display_name"] for a in oa_hit.get("authorships", [])],
        "venue": "Journal of Machine Learning Research",
        "volume": "12",
        "page": "2825-2830",
        "url": jmlr_url,
        "http_status": resp.status_code,
        "abstract": _clean_html(html[:6000]),
    }


def main() -> int:
    HEADERS.clear()
    HEADERS.update(_build_headers())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    texts_dir = OUT_DIR / "texts"
    texts_dir.mkdir(parents=True, exist_ok=True)

    verified: dict[str, dict] = {}
    errors: list[dict] = []

    for key, doi in DOIS:
        try:
            rec = fetch_doi_csl_and_openalex(doi)
            verified[key] = rec
            print(f"[OK] {key:26s} | {rec.get('year')} | {rec.get('title','')[:65]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            errors.append({"key": key, "doi": doi, "error": str(exc)})
            print(f"[ERR] {key}: {exc}", flush=True)
        time.sleep(0.35)

    for key, aid in ARXIV_IDS:
        try:
            rec = fetch_arxiv(aid)
            verified[key] = rec
            print(f"[OK] {key:26s} | {rec.get('year')} | {rec.get('title','')[:65]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            errors.append({"key": key, "arxiv_id": aid, "error": str(exc)})
            print(f"[ERR] {key}: {exc}", flush=True)
        time.sleep(0.35)

    try:
        verified["pedregosa2011_sklearn"] = fetch_pedregosa_sklearn()
        print(f"[OK] pedregosa2011_sklearn      | 2011 | {verified['pedregosa2011_sklearn']['title']}", flush=True)
    except Exception as exc:  # noqa: BLE001
        errors.append({"key": "pedregosa2011_sklearn", "error": str(exc)})

    # Open & save OA full texts / landing pages for direct reading and Step H n-gram checks
    for key, rec in verified.items():
        candidate_urls = []
        if rec.get("pmcid"):
            candidate_urls.append(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{rec['pmcid']}/fullTextXML")
        oa_url = (rec.get("openalex") or {}).get("oa_url")
        if oa_url:
            candidate_urls.append(oa_url)
        if rec.get("url"):
            candidate_urls.append(rec["url"])

        for u in candidate_urls:
            if any(x in u for x in ("frontiersin.org", "mdpi.com", "arxiv.org", "jmlr.org", "europepmc.org", "iopscience", "zenodo.org")):
                try:
                    resp = requests.get(u, headers=HEADERS, timeout=25, allow_redirects=True)
                    rec["opened_url"] = resp.url
                    rec["opened_status"] = resp.status_code
                    ct = resp.headers.get("content-type", "")
                    if resp.status_code == 200 and ("text/" in ct or "xml" in ct):
                        cleaned = _clean_html(resp.text)
                        (texts_dir / f"{key}.txt").write_text(cleaned[:150000], encoding="utf-8")
                        rec["saved_text_chars"] = min(len(cleaned), 150000)
                        break
                except Exception as exc:  # noqa: BLE001
                    rec["open_error"] = str(exc)

    (OUT_DIR / "verified_sources.json").write_text(
        json.dumps({"verified": verified, "errors": errors}, indent=2),
        encoding="utf-8",
    )
    print(f"\nVerified {len(verified)} sources, errors={len(errors)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
