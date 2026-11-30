"""Evaluate visible answers against frozen required facts; emit auditable per-case output."""
import argparse
import asyncio
import json
from pathlib import Path
from internal_policy_rag.cau.answers import ask
from internal_policy_rag.cau.corpus import compact, default_home
from internal_policy_rag.cau.search import ResearchSearch

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cau_answer_cases.json").read_text())
    engine = ResearchSearch(default_home())
    rows = []
    for i, case in enumerate(cases, 1):
        answer = await ask(engine, case["q"])
        targets = {(case["doc"], case["article"])} | {tuple(v) for v in case.get("also", [])}
        citations = answer["citations"]
        missing = [fact for fact in case["required"] if compact(fact) not in compact(answer["answer"])]
        rows.append({
            "id": i, **case, "status": answer["status"], "answer": answer["answer"],
            "citations": citations,
            "hit1": bool(citations and (citations[0]["doc_id"], citations[0]["number"]) in targets),
            "missing": missing,
            "answer_pass": answer["status"] == "EXCERPT" and not missing,
        })
    report = {"mode": "extractive", "rubric": "All predeclared required facts in visible answer; exact normalized substrings, with full outputs retained for review.",
              "total": len(rows), "hit1": sum(r["hit1"] for r in rows),
              "answer_pass": sum(r["answer_pass"] for r in rows), "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print({k:v for k,v in report.items() if k!="cases"})
    for r in rows:
        if not r["answer_pass"]: print(r["id"], r["missing"], r["status"])
if __name__ == "__main__":
    asyncio.run(main())
