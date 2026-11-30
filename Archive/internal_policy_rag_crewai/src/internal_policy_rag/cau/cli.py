"""CLI for the CAU corpus. All commands share the same persisted snapshot."""

import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path

from .answers import ask
from .corpus import CATALOG, DOCS, default_home, sync, url
from .search import ResearchSearch


def parser():
    p = argparse.ArgumentParser(
        prog="cau-rag", description="중앙대학교 산학협력단 연구규정"
    )
    p.add_argument(
        "--home",
        type=Path,
        default=default_home(),
        help="색인·원문 저장 경로 (CAU_RAG_HOME)",
    )
    commands = p.add_subparsers(dest="command", required=True)
    build = commands.add_parser("sync", help="공식 목록·PDF 판본 검증과 색인")
    build.add_argument(
        "--pdf-dir", type=Path, help="공식 원본을 내려받은 폴더 (예: 10667.pdf)"
    )
    build.add_argument(
        "--force", action="store_true", help="동일한 판본도 새 색인으로 구축"
    )
    commands.add_parser("sources", help="수록 문서와 시행일, 공식 주소")
    search = commands.add_parser("search", help="원문에서 관련 조항 찾기")
    search.add_argument("query")
    search.add_argument(
        "-k", type=int, default=5, choices=range(1, 21), metavar="1..20"
    )
    search.add_argument("--json", action="store_true")
    qa = commands.add_parser("ask", help="규정 질문")
    qa.add_argument("question")
    qa.add_argument("--json", action="store_true")
    qa.add_argument("--crew", action="store_true", help="외부 LLM으로 검토·검증")
    qa.add_argument("--as-of", type=date.fromisoformat, help="조회 기준일 YYYY-MM-DD")
    web = commands.add_parser("serve", help="로컬 웹 화면")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--crew", action="store_true", help="웹 질문을 외부 LLM으로 검토")
    return p


def print_cite(c, text=False):
    pages = (
        f"{c['page']}–{c['end_page']}" if c["page"] != c["end_page"] else str(c["page"])
    )
    print(
        f"  [{c['evidence_id']}] {c['document']} {c['article']} · PDF {pages}쪽 · 시행 {c['effective']}"
    )
    print(f"  {c['official_url']}")
    if c["application_note"]:
        print("  " + c["application_note"])
    if text:
        print(c["text"] + "\n")


def main():
    args = parser().parse_args()
    try:
        home = args.home.expanduser().resolve()
        if args.command == "sources":
            print(
                f"중앙대학교 산학협력단 · {CATALOG['edition']} 확인판 · {len(DOCS)}종"
            )
            for d in DOCS.values():
                print(f"{d['title']} · {d['effective']} · {url(d['id'])}")
            return 0
        if args.command == "sync":
            print("중앙대 공식 PDF 판본을 확인하는 중…", file=sys.stderr, flush=True)
            print(json.dumps(sync(home, args.pdf_dir, args.force), ensure_ascii=False))
            return 0
        engine = ResearchSearch(home)
        if args.command == "serve":
            from .web import serve

            serve(engine, home, args.port, args.crew)
            return 0
        if args.command == "search":
            hits = engine.search_policy(args.query, top_k=args.k)
            result = [engine.citation(item.evidence_id) for item in hits]
            if not args.json:
                for c in result:
                    print_cite(c, text=True)
                if not result:
                    print("일치하는 본문 조항이 없습니다.")
                return 0
        else:
            result = asyncio.run(
                ask(
                    engine,
                    args.question,
                    crew=args.crew,
                    as_of=args.as_of.isoformat() if args.as_of else None,
                )
            )
            if not args.json:
                label = {
                    "VERIFIED": "검증 답변",
                    "EXCERPT": "원문 발췌",
                    "REVIEW": "확인 필요",
                }[result["status"]]
                print(f"[{label}]  수록판 {result['edition']}\n\n{result['answer']}\n")
                for rule in result.get("claims", []):
                    print(rule["claim"] + "  " + ", ".join(rule["evidence_ids"]))
                for cite in result["citations"]:
                    print_cite(cite)
                return 0
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"cau-rag: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
