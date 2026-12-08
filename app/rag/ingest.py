"""Build the policy index.   uv run python -m app.rag.ingest

Design (see ARCHITECTURE.md):
* One chunk per PAGE, because every page is exactly one policy section (same 7-page layout in all 24
  forms). Inside a page we keep smaller "units" (one sub-heading + its sentences, or one table row),
  so an answer can quote one exact provision and cite its page.
* Tables (deductibles) are read with pdfplumber and stored row by row ("Collision - Standard
  Deductible: $500"), so a value never gets separated from its label.
* Filler sentences sprinkled across many different pages (e.g. "Payment of a claim under one
  coverage does not reduce...") are dropped: they carry no facts and only add retrieval noise.
* Metadata per unit: source, page, section, state, product, edition_year, is_current, form_id.
  It is read from the document text AND from the file name; any mismatch is logged and the document wins.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pdfplumber

KIT = Path(__file__).resolve().parents[2]
POLICY_DIR = KIT / "data" / "policies"
INDEX_PATH = KIT / "index" / "units.json"
CURRENT_EDITION = 2026

STATE_NAMES = {"California": "CA", "Texas": "TX", "New York": "NY"}
FILE_RE = re.compile(r"^(?P<state>[A-Z]{2})_(?P<product>[A-Za-z]+)_(?P<year>\d{4})\.pdf$")
HEADER_RE = re.compile(r"^Meridian Mutual Insurance Company \| Form (?P<form>\S+) \| (?P<state>[A-Za-z ]+?) "
                       r"(?P<product>Auto|Homeowners|Renters|Umbrella) \| Edition (?P<year>\d{4})")
FOOTER_RE = re.compile(r"^Page \d+ of \d+$")
SECTION_RE = re.compile(r"^(Section [IVX]+: .+|Declarations|Definitions)$")
SENT_SPLIT = re.compile(r"(?<=[.])\s+(?=[A-Z\"])")


def _is_heading(line: str, prev: str | None) -> bool:
    """Sub-headings are short title lines that follow the end of a sentence."""
    return (
        0 < len(line.split()) <= 8
        and line[0].isupper()
        and not line.endswith((".", ",", ";", ":"))
        and (prev is None or prev.endswith("."))
    )


def parse_pdf(path: Path) -> list[dict]:
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = page.extract_tables() if i > 1 else []  # the page-1 table is only a table of contents
            table_rows: list[str] = []
            row_labels: list[str] = []
            for t in tables:
                if not t or len(t[0]) < 2:
                    continue
                head = [(c or "").replace("\n", " ").strip() for c in t[0]]
                row_labels.append(" ".join(head))
                for row in t[1:]:
                    cells = [(c or "").replace("\n", " ").strip() for c in row]
                    row_labels.append(cells[0].split("(")[0].strip())
                    table_rows.append(f"{cells[0]} - {head[1]}: {cells[1]}")

            header, section, lines = None, None, []
            for raw in text.splitlines():
                line = raw.strip()
                if not line:
                    continue
                if m := HEADER_RE.match(line):
                    header = m.groupdict()
                    continue
                if FOOTER_RE.match(line):
                    continue
                if section is None and SECTION_RE.match(line):
                    section = line
                    continue
                if table_rows and (not re.search(r"[A-Za-z]{2}", line)
                                   or any(line.startswith(lbl) for lbl in row_labels if lbl)):
                    continue  # table rows are stored separately, with their labels attached
                lines.append(line)

            blocks: list[list] = []  # [heading, paragraph]
            prev = None
            for line in lines:
                if i > 1 and _is_heading(line, prev):
                    blocks.append([line, ""])
                else:
                    if not blocks:
                        blocks.append([None, ""])
                    blocks[-1][1] = (blocks[-1][1] + " " + line).strip()
                prev = line
            pages.append({"page": i, "section": section or "", "header": header, "blocks": blocks,
                          "table_rows": table_rows, "text": text})
    return pages


def build_units() -> list[dict]:
    docs = {p.name: parse_pdf(p) for p in sorted(POLICY_DIR.glob("*.pdf"))}

    # filler detection: a sentence that appears on 3+ different page numbers is boilerplate
    pages_by_sentence: dict[str, set[int]] = defaultdict(set)
    for pages in docs.values():
        for pg in pages:
            for _, para in pg["blocks"]:
                for s in SENT_SPLIT.split(para):
                    pages_by_sentence[s.strip()].add(pg["page"])
    boilerplate = {s for s, pgs in pages_by_sentence.items() if len(pgs) >= 3}

    units: list[dict] = []
    for name, pages in docs.items():
        fm = FILE_RE.match(name)
        if not fm:
            print(f"WARN skip unexpected file name {name}")
            continue
        meta: dict = {"state": fm["state"], "product": fm["product"], "edition_year": int(fm["year"])}
        head = next((p["header"] for p in pages if p["header"]), None)
        if head:
            doc_meta = {"state": STATE_NAMES.get(head["state"], head["state"]), "product": head["product"],
                        "edition_year": int(head["year"])}
            for k in meta:
                if doc_meta[k] != meta[k]:
                    print(f"WARN metadata mismatch in {name}: {k} file={meta[k]} doc={doc_meta[k]} (using document)")
            meta = doc_meta | {"form_id": head["form"]}
        else:
            print(f"WARN no header found in {name}; using file-name metadata")
        eff = re.search(r"Form effective:\s*(\S+)\s+Form expires:\s*(\S+)", pages[0]["text"])
        meta["form_effective"], meta["form_expires"] = (eff[1], eff[2]) if eff else (None, None)
        meta["is_current"] = meta["edition_year"] == CURRENT_EDITION

        for pg in pages:
            texts: list[tuple[str | None, str]] = []
            if pg["page"] == 1:
                texts.append((None, f"Policy form {meta.get('form_id')}, edition {meta['edition_year']}. "
                                    f"Form effective {meta['form_effective']}, form expires {meta['form_expires']}."))
            else:
                for heading, para in pg["blocks"]:
                    kept = [s.strip() for s in SENT_SPLIT.split(para) if s.strip() and s.strip() not in boilerplate]
                    if kept:
                        texts.append((heading, " ".join(kept)))
                texts += [(None, row) for row in pg["table_rows"]]
            for j, (heading, body) in enumerate(texts):
                display = f"{heading}: {body}" if heading else body
                units.append({
                    "chunk_id": f"{name}#p{pg['page']}#u{j}",
                    "source": name,
                    "page": pg["page"],
                    "section": pg["section"].split(": ", 1)[-1] if pg["section"] else "",
                    "text": display,
                    "index_text": f"{pg['section']} {display}",
                    **meta,
                })
    return units


VECTORS_PATH = KIT / "index" / "vectors.npy"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384-d, English, local ONNX via fastembed (no API key, no GPU)


def embed_units(units: list[dict]) -> None:
    """Dense vectors for hybrid search. Optional: without fastembed the index is BM25-only."""
    try:
        import numpy as np
        from fastembed import TextEmbedding
    except ImportError:
        print("fastembed not installed: building a BM25-only index")
        return
    model = TextEmbedding(EMBED_MODEL)
    vecs = np.array(list(model.embed([u["index_text"] for u in units])), dtype="float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)  # unit length: dot product = cosine
    np.save(VECTORS_PATH, vecs)
    print(f"embedded {len(units)} units with {EMBED_MODEL} -> {VECTORS_PATH.relative_to(KIT)}")


def main() -> None:
    units = build_units()
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(units, indent=1))
    embed_units(units)
    print(f"indexed {len(units)} units from {len({u['source'] for u in units})} PDFs -> {INDEX_PATH.relative_to(KIT)}")


if __name__ == "__main__":
    main()
