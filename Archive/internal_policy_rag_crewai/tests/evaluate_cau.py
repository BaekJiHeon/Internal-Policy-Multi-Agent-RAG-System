"""Report retrieval Hit@1 / Hit@3 and expected abstentions on the fixed question set."""

import asyncio
import json
from pathlib import Path

from internal_policy_rag.cau.answers import ask
from internal_policy_rag.cau.corpus import CATALOG, default_home
from internal_policy_rag.cau.search import ResearchSearch


async def main():
    engine = ResearchSearch(default_home())
    cases = json.loads(Path(__file__).with_name("cau_cases.json").read_text())
    hit1 = hit3 = retrieval = abstained = negative = 0
    misses = []
    for case in cases:
        answer = await ask(engine, case["q"])
        if case.get("status") == "REVIEW":
            negative += 1
            abstained += answer["status"] == "REVIEW"
            continue
        retrieval += 1
        gold = {(case["doc"], case["article"])} | {
            tuple(pair) for pair in case.get("also", [])
        }
        found = [(c["doc_id"], c["number"]) for c in answer["citations"]]
        hit1 += bool(found and found[0] in gold)
        success = bool(gold.intersection(found[:3]))
        hit3 += success
        if not found or found[0] not in gold:
            misses.append(
                {"question": case["q"], "ranks": found, "expected": sorted(gold)}
            )
    print(
        json.dumps(
            {
                "edition": CATALOG["edition"],
                "retrieval_cases": retrieval,
                "hit_at_1": hit1,
                "hit_at_3": hit3,
                "review_cases": negative,
                "correct_review": abstained,
                "top_1_misses": misses,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
