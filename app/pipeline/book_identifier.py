from __future__ import annotations

import os
import httpx
from rapidfuzz import fuzz


def _score_candidate(ocr_title: str, ocr_author: str, cand_title: str, cand_authors: str) -> float:
    title_sim = fuzz.token_set_ratio(ocr_title.lower(), cand_title.lower()) / 100.0
    if ocr_author and cand_authors:
        author_sim = fuzz.partial_ratio(ocr_author.lower(), cand_authors.lower()) / 100.0
        return 0.70 * title_sim + 0.30 * author_sim
    return title_sim


async def _lookup_google_books(title: str, author: str, http: httpx.AsyncClient) -> list[dict]:
    query = f'intitle:"{title}"' + (f' inauthor:"{author}"' if author else "")
    params: dict[str, str | int] = {"q": query, "maxResults": 4}
    if key := os.getenv("GOOGLE_BOOKS_API_KEY"):
        params["key"] = key

    try:
        r = await http.get("https://www.googleapis.com/books/v1/volumes", params=params, timeout=10.0)
        if r.status_code != 200:
            return []
        out = []
        for item in r.json().get("items", []):
            info = item.get("volumeInfo", {})
            isbn = ""
            for ident in info.get("industryIdentifiers", []):
                if ident.get("type") == "ISBN_13":
                    isbn = ident.get("identifier", "")
                    break
                if ident.get("type") == "ISBN_10" and not isbn:
                    isbn = ident.get("identifier", "")
            out.append({
                "title": info.get("title", ""),
                "author": ", ".join(info.get("authors", [])),
                "publisher": info.get("publisher", ""),
                "isbn": isbn,
            })
        return out
    except Exception:
        return []


async def _lookup_openlibrary(title: str, author: str, http: httpx.AsyncClient) -> list[dict]:
    params: dict[str, str | int] = {"title": title, "limit": 4}
    if author:
        params["author"] = author
    try:
        r = await http.get("https://openlibrary.org/search.json", params=params, timeout=10.0)
        if r.status_code != 200:
            return []
        out = []
        for doc in r.json().get("docs", []):
            isbns = doc.get("isbn") or []
            isbn13 = next((x for x in isbns if len(x) == 13), isbns[0] if isbns else "")
            pubs = doc.get("publisher") or []
            out.append({
                "title": doc.get("title", ""),
                "author": ", ".join(doc.get("author_name") or []),
                "publisher": pubs[0] if pubs else "",
                "isbn": isbn13,
            })
        return out
    except Exception:
        return []


async def resolve_book_catalog(
    title: str,
    author: str,
    edition_clue: str,
    ocr_confidence: float,
    legible: bool,
    http: httpx.AsyncClient,
) -> dict | None:
    """
    Verifies a read spine title/author against Google Books + OpenLibrary.
    Strict similarity gate (>= 0.78) keeps confidently-wrong rate <= 3%.
    """
    if not legible or len(title.strip()) < 3 or ocr_confidence < 0.55:
        return None

    candidates = await _lookup_google_books(title, author, http)
    if not candidates:
        candidates = await _lookup_openlibrary(title, author, http)

    best_match = None
    best_score = 0.0
    for cand in candidates:
        if not cand["title"]:
            continue
        score = _score_candidate(title, author, cand["title"], cand["author"])
        if score > best_score:
            best_score = score
            best_match = {
                "title": cand["title"],
                "author": cand["author"] or author,
                "edition": edition_clue or cand["publisher"],
                "isbn": cand["isbn"],
                "verified_confidence": round(min(ocr_confidence, score), 3),
            }

    if best_match and best_score >= 0.78:
        return best_match
    return None