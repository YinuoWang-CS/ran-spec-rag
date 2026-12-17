"""Step 2: read the 3GPP .docx files, cut them into chunks, and store them in Chroma.

Usage:
    python ingest.py                          # settings from .env
    python ingest.py --chunk-size 500         # try another chunk size (for experiments)
    python ingest.py --no-split-definitions   # v1 behaviour, to compare with v2

How the text is cut:
  - 3GPP documents are organised in numbered clauses ("4.2 Functional split").
    We first split the document by clause, using Word's "Heading" styles.
  - Each clause is then cut into chunks of about CHUNK_SIZE characters.
  - Every chunk starts with a label like "[TS 38.300 §4.2 Functional split]",
    so both the search and the LLM know where the text comes from.
  - v2: in "Definitions" clauses every term becomes its own chunk. In v1 a
    1000-character chunk held several definitions, and the one you needed was
    drowned out by its neighbours.
"""
import argparse
import json
import re
import time
import zipfile
from datetime import datetime

from docx import Document as DocxDocument
from docx.table import Table
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
import rag

SKIP_TITLES = {"foreword", "references"}   # no useful content for questions
BATCH_SIZE = 32                            # chunks sent to the embedding model at once


def unzip_new_files() -> None:
    """Extract .docx files from any .zip that was put into data/raw/ by hand."""
    for zip_path in config.RAW_DIR.glob("*.zip"):
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                target = config.RAW_DIR / name.split("/")[-1]
                if name.lower().endswith(".docx") and not target.exists():
                    target.write_bytes(archive.read(name))
                    print(f"📦 unzipped {target.name}")


def spec_from_filename(filename: str) -> tuple[str, str]:
    """'38300-j40.docx' -> ('38.300', '19.4.0')."""
    match = re.match(r"(\d{2})(\d{3})-([0-9a-z]{3})", filename)
    if not match:
        return filename.rsplit(".", 1)[0], "unknown"
    series, number, code = match.groups()
    to_int = lambda ch: int(ch) if ch.isdigit() else ord(ch) - ord("a") + 10
    return f"{series}.{number}", ".".join(str(to_int(ch)) for ch in code)


def clean(text: str) -> str:
    """Normalise special spaces/hyphens that Word uses, and collapse repeated spaces."""
    text = text.replace("\u00a0", " ").replace("\t", " ")
    text = text.replace("\u2011", "-").replace("\u2010", "-")
    return re.sub(r" {2,}", " ", text).strip()


def table_to_text(table: Table) -> str:
    """Turn a Word table into lines like 'cell 1 | cell 2 | cell 3'."""
    lines = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            text = clean(cell.text.replace("\n", " "))
            if text and (not cells or cells[-1] != text):  # merged cells repeat their text
                cells.append(text)
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def parse_heading(text: str) -> tuple[str, str]:
    """'4.2 Functional Split' -> ('4.2', 'Functional Split');
    'Annex A (informative): Deployment' -> ('Annex A', 'Deployment')."""
    annex = re.match(r"(Annex [A-Z]+)\s*(?:\([^)]*\))?\s*:?\s*(.*)", text)
    if annex:
        return annex.group(1), annex.group(2)
    # [a-z]? also accepts clauses added later between two others, e.g. 8.15.1.1a (v2 fix)
    numbered = re.match(r"([A-Z](?:\.\d+)+[a-z]?|\d+(?:\.\d+)*[a-z]?)\s+(.*)", text)
    if numbered:
        return numbered.group(1), numbered.group(2)
    return "", text


def read_sections(path) -> list[dict]:
    """Walk through the document in order and group text under its heading."""
    doc = DocxDocument(path)
    sections, current = [], None
    titles = {}                                      # clause number -> title, to find parents
    for block in doc.iter_inner_content():          # paragraphs and tables, in order
        if isinstance(block, Table):
            if current is not None:
                current["lines"].append(table_to_text(block))
            continue
        style = block.style.name if block.style is not None else ""
        text = clean(block.text)
        if not text or style.startswith("TOC"):        # skip empty lines and the table of contents
            continue
        if style.startswith("Heading"):
            number, title = parse_heading(text)
            titles[number] = title
            parent = titles.get(number.rsplit(".", 1)[0], "") if "." in number else ""
            current = {"number": number, "title": title, "parent": parent, "lines": []}
            sections.append(current)
        elif current is not None:                       # text before the first heading = cover page
            if re.fullmatch(r"B\d", style):             # 3GPP bullet styles are B1, B2, ...
                text = "- " + text
            current["lines"].append(text)

    def keep(section: dict) -> bool:
        title = section["title"].lower().strip()
        return bool(section["lines"]) and title not in SKIP_TITLES and "change history" not in title

    return [s for s in sections if keep(s)]


def is_definitions(section: dict) -> bool:
    return "definition" in section["title"].lower()


def definition_entries(lines: list[str], splitter: RecursiveCharacterTextSplitter) -> list[str]:
    """One entry per defined term. A NOTE or bullet line belongs to the term above it."""
    entries = []
    for line in lines:
        if entries and (line.startswith("NOTE") or line.startswith("- ")):
            entries[-1] += "\n" + line
        else:
            entries.append(line)
    pieces = []
    for entry in entries:                       # a very long definition is still split
        pieces.extend(splitter.split_text(entry))
    return pieces


def make_chunks(sections: list[dict], spec: str, version: str,
                splitter: RecursiveCharacterTextSplitter,
                split_definitions: bool = True) -> list[Document]:
    docs = []
    for section in sections:
        label = f"TS {spec} §{section['number']} {section['title']}".replace("§ ", "")
        # The header also names the parent clause: "Services and Functions" alone says
        # little, "Medium Access Control (MAC) > Services and Functions" says a lot.
        title_path = f"{section['parent']} > {section['title']}" if section["parent"] else section["title"]
        header = f"TS {spec} §{section['number']} {title_path}".replace("§ ", "")
        if split_definitions and is_definitions(section):
            pieces = definition_entries(section["lines"], splitter)
        else:
            pieces = splitter.split_text("\n".join(section["lines"]))
        for piece in pieces:
            docs.append(Document(
                page_content=f"[{header}]\n{piece}",
                metadata={"spec": spec, "version": version, "section": section["number"],
                          "title": section["title"], "source": label},
            ))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Chroma index from 3GPP .docx files")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    parser.add_argument("--no-split-definitions", action="store_true",
                        help="keep Definitions clauses in normal chunks (v1 behaviour)")
    args = parser.parse_args()
    split_definitions = not args.no_split_definitions

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    unzip_new_files()
    files = sorted(config.RAW_DIR.glob("*.docx"))
    if not files:
        raise SystemExit("❌ No .docx in data/raw/. Run: python download_specs.py")

    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size,
                                              chunk_overlap=args.chunk_overlap)
    all_docs, specs = [], []
    for path in files:
        spec, version = spec_from_filename(path.name)
        sections = read_sections(path)
        docs = make_chunks(sections, spec, version, splitter, split_definitions)
        print(f"📄 TS {spec} v{version}: {len(sections)} clauses -> {len(docs)} chunks")
        all_docs.extend(docs)
        specs.append({"spec": spec, "version": version, "file": path.name, "chunks": len(docs)})

    print(f"\n🧮 Embedding {len(all_docs)} chunks with {config.EMBED_MODEL} "
          "(a few minutes on a laptop CPU) ...")
    store = rag.get_vectorstore()
    store.reset_collection()                       # start clean, so old chunks never mix in
    ids = [f"chunk-{i:05d}" for i in range(len(all_docs))]
    start = time.time()
    for i in range(0, len(all_docs), BATCH_SIZE):
        store.add_documents(all_docs[i:i + BATCH_SIZE], ids=ids[i:i + BATCH_SIZE])
        done = min(i + BATCH_SIZE, len(all_docs))
        print(f"   {done}/{len(all_docs)} ({time.time() - start:.0f}s)", end="\r", flush=True)

    info = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "embed_model": config.EMBED_MODEL,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "split_definitions": split_definitions,
        "n_chunks": len(all_docs),
        "specs": specs,
    }
    config.INDEX_INFO.write_text(json.dumps(info, indent=2))
    print(f"\n✅ Done in {time.time() - start:.0f}s. Index saved in data/chroma/")
    print('Next step: python ask.py "What is the F1 interface?"')


if __name__ == "__main__":
    main()
