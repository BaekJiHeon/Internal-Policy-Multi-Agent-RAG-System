"""공식 PDF 판본을 검증하고 조문, 부칙과 PDF 쪽을 함께 색인한다."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import tempfile
import time
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html.parser import HTMLParser
from importlib.resources import files
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..models import PolicyChunk
from ..vector_store import LocalHashEmbedding, PolicyVectorStore

MANIFEST = files(__package__).joinpath("sources.json").read_bytes()
CATALOG = json.loads(MANIFEST)
DOCS = {doc["id"]: doc for doc in CATALOG["documents"]}
BASE = "https://iacf.cau.ac.kr"
COLLECTION = "cau_research_policy"
RELEASE = hashlib.sha256(
    MANIFEST + b"/parser-v2/" + LocalHashEmbedding().identifier.encode()
).hexdigest()
ARTICLE = re.compile(
    r"^제\s*(\d+)\s*조(?:\s*의\s*(\d+))?\s*[(（]([^()）]{1,110})[)）]\s*(.*)$"
)
CHAPTER = re.compile(r"^제\s*\d+\s*장\s*[^.]{0,70}$")
DELETED = re.compile(r"^제\s*\d+\s*조(?:\s*의\s*\d+)?\s*[<(]?\s*삭제")
SUPPLEMENT = re.compile(r"^부\s*칙(?:\s*[<〈(].*|)$")
FORM = re.compile(r"^[\[(〔〈【]\s*(?:별\s*[표지첨]|지재권\s*제|보상금\s*제)")
FOOTER = re.compile(r"^[-–]\s*\d+\s*[-–]$")
CLAUSE = re.compile(r"^(?:[①-⑳]|\d{1,2}\.\s|[가-하]\.\s)")
DATE = re.compile(r"(\d{4})\s*[.년]\s*(\d{1,2})\s*[.월]\s*(\d{1,2})")
# Recoverable PDF table layout is insufficient for assigning a number to a cell.
# Users can open the preserved PDF at the cited page for these sections.
TABLE_ARTICLES = {"10668": {"14", "17", "18", "24"}, "10669": {"4"}, "10676": {"16"}}


def url(doc_id: str) -> str:
    return DOCS[doc_id].get("download_url", f"{BASE}/bbs/file/downloadRule/{doc_id}")


def default_home() -> Path:
    return (
        Path(os.getenv("CAU_RAG_HOME", Path.home() / ".cau-research-rag"))
        .expanduser()
        .resolve()
    )


def pdf_path(home: Path, doc: dict) -> Path:
    return home / "pdf" / f"{doc['id']}-{doc['sha256'][:16]}.pdf"


def compact(text: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


class CatalogueLinks(HTMLParser):
    """Pair each download with the title in its own table row."""

    def __init__(self):
        super().__init__()
        self.rows: dict[str, str] = {}
        self.in_row = False
        self.parts: list[str] = []
        self.link = ""

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.in_row, self.parts, self.link = True, [], ""
        if self.in_row and tag == "a":
            href = dict(attrs).get("href", "")
            match = re.fullmatch(
                r"(?:https://iacf\.cau\.ac\.kr)?/bbs/file/downloadRule/(\d+)", href
            )
            if match:
                self.link = match[1]

    def handle_data(self, data):
        if self.in_row:
            self.parts.append(data.strip())

    def handle_endtag(self, tag):
        if tag == "tr":
            if self.link:
                self.rows[self.link] = " ".join(self.parts)
            self.in_row = False


def read_url(address: str) -> bytes:
    for attempt in range(4):
        # Revalidate a transient stale download response against the public catalogue.
        target = address + (
            "?download=1" if attempt >= 2 and "/downloadRule/" in address else ""
        )
        headers = {
            "User-Agent": "CAU-Research-Policy-RAG/1.0"
            if attempt % 2
            else "Mozilla/5.0"
        }
        if attempt >= 2:
            headers.update(
                {"Referer": CATALOG["catalogue"], "Cache-Control": "no-cache"}
            )
        try:
            with urlopen(Request(target, headers=headers), timeout=35) as response:
                data = response.read(25_000_001)
                if len(data) > 25_000_000:
                    raise ValueError(f"자료의 크기를 확인해 주세요: {address}")
                return data
        except (URLError, socket.timeout, ConnectionError) as error:
            if isinstance(error, HTTPError) and error.code in (401, 403):
                raise
            if attempt == 3:
                raise OSError(
                    f"공식 원문을 받지 못했습니다 ({address}): {error}"
                ) from error
            time.sleep(0.6 * 2**attempt)
    raise RuntimeError("자료를 받을 수 없습니다.")


def verify_pdf(doc: dict, data: bytes) -> None:
    if (
        not data.startswith(b"%PDF-")
        or hashlib.sha256(data).hexdigest() != doc["sha256"]
    ):
        raise ValueError(
            f"{doc['title']} 원문이 등록 판본과 다릅니다. 최신 PDF, 시행 부칙, sources.json을 대조해 주세요."
        )


def atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_articles(path: Path, doc: dict):
    import pdfplumber

    articles = []
    chapter = ""
    active = None
    appendix = False
    latest = None
    collecting = False
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, 1):
            if doc.get("pages") and page_number not in doc["pages"]:
                continue
            text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
            if not text.strip() and not appendix:
                raise ValueError(
                    f"{doc['title']} p.{page_number} 본문을 읽을 수 없습니다."
                )
            for raw in text.splitlines():
                line = " ".join(unicodedata.normalize("NFC", raw).split())
                if not line or FOOTER.fullmatch(line):
                    continue
                if SUPPLEMENT.fullmatch(line):
                    appendix, active, collecting = True, None, False
                    match = DATE.search(line)
                    stamp = (
                        "%04d-%02d-%02d" % tuple(map(int, match.groups()))
                        if match
                        else ""
                    )
                    if stamp == doc["effective"] or (
                        not stamp and doc["id"] in ("10671", "10678", "10679")
                    ):
                        latest = [("부칙", page_number)]
                        collecting = True
                    continue
                if appendix:
                    if FORM.match(line) or (
                        collecting
                        and page_number > latest[0][1]
                        and latest[-1][0].endswith("다.")
                    ):
                        collecting = False
                    if collecting:
                        latest.append((line, page_number))
                    continue
                if CHAPTER.match(line):
                    chapter, active = line, None
                    continue
                if DELETED.match(line):
                    active = None
                    continue
                match = ARTICLE.match(line)
                if match:
                    number, branch, title, first = match.groups()
                    number += f"의{branch}" if branch else ""
                    label = (
                        f"제{match[1]}조"
                        + (f"의{branch}" if branch else "")
                        + f"({title.strip()})"
                    )
                    active = []
                    articles.append((number, label, chapter, active))
                    active.append((first or label, page_number))
                elif active is not None:
                    active.append((line, page_number))
            page.close()
    if doc.get("selected_articles"):
        # A registered supplementary source contributes only reviewed provisions.
        # Its full PDF is still hash-verified and remains available to the reader.
        selected = [a for a in articles if a[0] in doc["selected_articles"]]
        if len(selected) != len(doc["selected_articles"]):
            raise ValueError(f"{doc['title']} 등록 조문을 찾지 못했습니다.")
        return selected
    if len(articles) != doc["articles"] or not latest or len(latest) < 2:
        raise ValueError(
            f"{doc['title']} 조문/최신 부칙 확인 실패 (본문 {len(articles)}개, 예상 {doc['articles']}개)."
        )
    return [*articles, ("부칙", "부칙(시행일·적용례)", "부칙", latest)]


def segments(lines: list[tuple[str, int]]):
    """Keep short articles intact. Divide long clauses at a paragraph or page boundary."""
    if sum(len(line) for line, _ in lines) <= 1400:
        yield lines
        return
    block = []
    size = 0
    for line, page in lines:
        if block and (
            size > 1400 or (size > 550 and (CLAUSE.match(line) or page != block[-1][1]))
        ):
            yield block
            block, size = [], 0
        block.append((line, page))
        size += len(line) + 1
    if block:
        yield block


def make_records(path: Path, doc: dict):
    chunks, locations = [], {}
    for number, article, chapter, lines in read_articles(path, doc):
        for part_index, part in enumerate(segments(lines)):
            body = "\n".join(line for line, _ in part)
            identity = f"{doc['id']}|{doc['sha256']}|{article}|{part[0][1]}|{body}"
            key = "CH-" + hashlib.blake2b(identity.encode(), digest_size=10).hexdigest()
            chunks.append(
                PolicyChunk(
                    chunk_id=key,
                    document_name=doc["title"],
                    document_type=doc["domain"],
                    department=doc["department"],
                    chapter=chapter,
                    article=article,
                    content=body,
                    effective_date=doc["effective"],
                    version=doc["sha256"][:12],
                    status="active",
                    access_level="ALL",
                    source_file=doc["id"] + ".pdf",
                )
            )
            locations[key] = {
                "doc_id": doc["id"],
                "number": number,
                "part": part_index,
                "page": part[0][1],
                "end_page": part[-1][1],
                "table": number in TABLE_ARTICLES.get(doc["id"], set()),
            }
    return chunks, locations


def current_snapshot(home: Path) -> Path:
    try:
        name = (home / "CURRENT").read_text().strip()
        if not re.fullmatch(r"[a-f0-9]{32}", name):
            raise ValueError("색인 포인터가 올바르지 않습니다.")
        snapshot = home / "snapshots" / name
        info = json.loads((snapshot / "locations.json").read_bytes())
        if (
            info["release"] != RELEASE
            or not (snapshot / "chroma" / "chroma.sqlite3").is_file()
        ):
            raise ValueError(
                "설치된 판본이 달라졌습니다. cau-rag sync를 실행해 주세요."
            )
        return snapshot
    except FileNotFoundError as exc:
        raise ValueError(
            "먼저 cau-rag sync로 중앙대 연구규정을 색인해 주세요."
        ) from exc


def open_store(directory: Path):
    return PolicyVectorStore(
        persist_directory=directory / "chroma",
        corpus_id="cau-research",
        collection_name=COLLECTION,
    )


def sync(home: Path, pdf_dir: Path | None = None, force: bool = False) -> dict:
    if pdf_dir is None:
        listing = CatalogueLinks()
        listing.feed(read_url(CATALOG["catalogue"]).decode("utf-8"))
        for doc in DOCS.values():
            if doc.get("catalogue_url"):
                page = read_url(doc["catalogue_url"]).decode("utf-8")
                if compact(doc["title"]) not in compact(page) or doc["effective"] not in page:
                    raise ValueError(f"{doc['title']} 공식 목록의 판본을 확인해 주세요.")
                continue
            if compact(doc["title"]) not in compact(listing.rows.get(doc["id"], "")):
                raise ValueError(
                    f"공식 규정집의 제목 또는 링크 변경: {doc['title']}. 판본 정보를 재확인하세요."
                )

    def fetch(doc):
        path = pdf_path(home, doc)
        if not pdf_dir and not force and path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() == doc["sha256"]:
                return True
        data = (
            (pdf_dir / (doc["id"] + ".pdf")).read_bytes()
            if pdf_dir
            else read_url(url(doc["id"]))
        )
        verify_pdf(doc, data)
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != doc["sha256"]
        ):
            atomic_bytes(path, data)
        return False

    reused_pdfs = 0
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, doc): doc for doc in DOCS.values()}
        for future in as_completed(futures):
            try:
                reused_pdfs += int(future.result())
            except (OSError, ValueError) as exc:
                errors.append(f"{futures[future]['title']}: {exc}")
    if errors:
        raise ValueError(
            "미확인 문서가 있어 색인을 전환하지 않았습니다. "
            + "정상 수신한 PDF는 보관됩니다. 다시 sync하거나 --pdf-dir를 사용하세요.\n"
            + "\n".join(errors)
        )

    if not force:
        try:
            index = current_snapshot(home)
            info = json.loads((index / "locations.json").read_bytes())
            return {
                "documents": len(DOCS),
                "chunks": len(info["by_id"]),
                "edition": CATALOG["edition"],
                "reused": True,
                "cached_pdfs": reused_pdfs,
            }
        except ValueError:
            pass
    name = uuid.uuid4().hex
    index = home / "snapshots" / name
    index.mkdir(parents=True)
    try:
        chunks, locations = [], {}
        for doc in DOCS.values():
            entries, pages = make_records(pdf_path(home, doc), doc)
            chunks.extend(entries)
            locations.update(pages)
        if len(chunks) != len(locations):
            raise ValueError("서로 다른 조문에서 같은 근거 ID가 생성되었습니다.")
        store = open_store(index)
        store.sync_chunks(chunks)
        if len(store.list_chunks()) != len(chunks):
            raise ValueError("저장된 색인과 원문 조각 수가 다릅니다.")
        info = {
            "release": RELEASE,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "by_id": locations,
        }
        atomic_bytes(
            index / "locations.json", json.dumps(info, ensure_ascii=False).encode()
        )
        atomic_bytes(home / "CURRENT", name.encode())
    except BaseException:
        shutil.rmtree(index, ignore_errors=True)
        raise
    return {
        "documents": len(DOCS),
        "chunks": len(chunks),
        "edition": CATALOG["edition"],
        "reused": False,
        "cached_pdfs": reused_pdfs,
    }
