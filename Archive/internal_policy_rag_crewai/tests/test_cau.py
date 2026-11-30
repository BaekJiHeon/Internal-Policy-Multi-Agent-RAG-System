"""Reference questions, source integrity and the shared verification / retry path."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from internal_policy_rag.cau.answers import ask, check_decision
from internal_policy_rag.cau.corpus import (
    CATALOG,
    DOCS,
    CatalogueLinks,
    default_home,
    sync,
    verify_pdf,
)
from internal_policy_rag.cau.search import ResearchSearch
from internal_policy_rag.models import (
    ApplicableRule,
    ClaimCheck,
    PolicyDecision,
    QueryPlan,
    VerificationResult,
)

CASES = json.loads(Path(__file__).with_name("cau_cases.json").read_text())


class CorpusChecks(unittest.TestCase):
    def test_download_url_belongs_to_its_table_row(self):
        page = CatalogueLinks()
        page.feed(
            '<table><tr><td>구매</td><td><a href="/bbs/file/downloadRule/42">다운로드</a></td></tr>'
            '<tr><td>학생</td><td><a href="https://example.com/43">다운로드</a></td></tr></table>'
        )
        self.assertEqual(set(page.rows), {"42"})
        self.assertIn("구매", page.rows["42"])

    def test_edition_mismatch_is_reported(self):
        with self.assertRaisesRegex(ValueError, "판본"):
            verify_pdf(DOCS["10667"], b"%PDF-replacement")

    def test_failed_synchronization_keeps_the_active_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            (home / "CURRENT").write_text("original")
            with patch(
                "internal_policy_rag.cau.corpus.read_url", return_value=b"<html></html>"
            ):
                with self.assertRaisesRegex(ValueError, "공식 규정집"):
                    sync(home, force=True)
            self.assertEqual((home / "CURRENT").read_text(), "original")


class ScriptedRuntime:
    """Fixed responses let the real orchestrator execute a RETRY and verify the final citation."""

    token_usage = None

    def __init__(self, engine):
        self.engine, self.call_count, self.verifications = engine, 0, 0

    async def analyze(self, question):
        self.call_count += 1
        return QueryPlan(
            domain="학생·연구인력",
            intent="계상기준",
            search_queries=[question, "학생인건비 계상기준", "석박사통합과정 계상률"],
            specialist_domains=["학생·연구인력"],
        )

    async def retrieve(self, plan):
        self.call_count += 1
        return self.engine.search_plan(plan)

    async def advise(self, *_):
        self.call_count += 1
        return []

    async def decide(self, question, plan, retrieval, advice):
        self.call_count += 1
        hit = next(
            e
            for e in retrieval.evidence
            if e.source_file == "10673.pdf" and e.article.startswith("제13조(")
        )
        claim = "계상률 100%일 때 석사과정 학생인건비 기준은 월 220만원입니다."
        return PolicyDecision(
            applicable_rules=[
                ApplicableRule(claim=claim, evidence_ids=[hit.evidence_id])
            ],
            decision="검증되지 않은 자유서술 문장",
            confidence="HIGH",
        )

    async def verify(self, retrieval, decision):
        self.call_count += 1
        self.verifications += 1
        if self.verifications == 1:
            return VerificationResult(status="RETRY", retry_queries=["석사과정 계상률"])
        rule = decision.applicable_rules[0]
        return VerificationResult(
            status="PASS",
            claim_checks=[
                ClaimCheck(
                    claim=rule.claim,
                    status="SUPPORTED",
                    evidence_ids=rule.evidence_ids,
                    reason="원문 대조",
                )
            ],
        )


@unittest.skipUnless(
    (default_home() / "CURRENT").exists(), "cau-rag sync 후 실제 규정으로 검증"
)
class LiveEditionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ResearchSearch(default_home())

    def test_reference_questions(self):
        for case in CASES:
            with self.subTest(question=case["q"]):
                result = asyncio.run(ask(self.engine, case["q"]))
                if "status" in case:
                    self.assertEqual(result["status"], case["status"])
                else:
                    target = {(case["doc"], case["article"])} | {
                        tuple(pair) for pair in case.get("also", [])
                    }
                    self.assertEqual(result["status"], "EXCERPT")
                    self.assertTrue(
                        any(
                            (ref["doc_id"], ref["number"]) in target
                            for ref in result["citations"][:3]
                        )
                    )

    def test_all_citations_resolve_to_the_registered_edition(self):
        seen = set()
        for c in self.engine.chunks:
            eid = self.engine.evidence_id_for(c)
            citation = self.engine.citation(eid)
            self.assertEqual(citation["text"], c.content)
            self.assertEqual(citation["sha256"], DOCS[citation["doc_id"]]["sha256"])
            self.assertGreaterEqual(citation["end_page"], citation["page"])
            self.assertEqual(citation["edition"], CATALOG["edition"])
            self.assertTrue(
                citation["official_url"].endswith(f"#page={citation['page']}")
            )
            self.assertNotIn(eid, seen)
            seen.add(eid)
        self.assertEqual(
            {self.engine.locations[c.chunk_id]["doc_id"] for c in self.engine.chunks},
            set(DOCS),
        )

    def test_original_source_location_and_threshold_words(self):
        result = asyncio.run(
            ask(self.engine, "산학협력단 구매자산관리규정 제6조 중앙구매 기준")
        )
        ref = result["citations"][0]
        self.assertEqual((ref["page"], ref["end_page"]), (2, 3))
        text = "".join(ref["text"].split())
        for amount in ("100만원이상", "500만원이상", "300만원이상", "2,200만원초과"):
            self.assertIn(amount, text)

    def test_comparison_cites_each_retention_clock(self):
        result = asyncio.run(
            ask(
                self.engine,
                "연구비 영수증과 실험노트는 각각 언제부터 몇 년 보관하나요?",
            )
        )
        self.assertEqual(result["status"], "EXCERPT")
        self.assertEqual(
            {(c["doc_id"], c["number"]) for c in result["citations"]},
            {("10678", "9"), ("10668", "28")},
        )
        self.assertTrue(all(r["evidence_ids"] for r in result["claims"]))

    def test_applicability_and_duplicate_article_numbers(self):
        query = "산학협력단 연구원 임용 규정 제5조"
        self.assertIn(
            "2026-11-01",
            asyncio.run(ask(self.engine, query))["citations"][0]["application_note"],
        )
        matches = self.engine.search_policy(
            "산학협력단 산업자문 운영에 관한 내규 제8조"
        )
        self.assertEqual(len({e.article for e in matches}), 2)
        result = asyncio.run(ask(self.engine, query, as_of="2025-11-30"))
        self.assertEqual(result["status"], "REVIEW")

    def test_shared_orchestrator_retry_and_claim_rendering(self):
        rt = ScriptedRuntime(self.engine)
        answer = asyncio.run(
            ask(
                self.engine,
                "석사과정 학생인건비 계상률 100% 기준은?",
                crew=True,
                runtime=rt,
            )
        )
        self.assertEqual(
            (answer["status"], answer["retries"], rt.verifications), ("VERIFIED", 1, 2)
        )
        self.assertNotIn("자유서술", answer["answer"])
        self.assertEqual(
            answer["claims"][0]["evidence_ids"], [answer["citations"][0]["evidence_id"]]
        )

    def test_verifier_rejects_unknown_ids_missing_checks_and_unsupported_amount(self):
        rt = ScriptedRuntime(self.engine)
        plan = asyncio.run(rt.analyze("학생인건비 계상률"))
        evidence = asyncio.run(rt.retrieve(plan))
        decision = asyncio.run(rt.decide("", plan, evidence, []))
        asyncio.run(rt.verify(evidence, decision))
        checked = asyncio.run(rt.verify(evidence, decision))
        self.assertEqual(check_decision(evidence, decision, checked).status, "PASS")
        self.assertEqual(
            check_decision(
                evidence, decision, checked.model_copy(update={"claim_checks": []})
            ).status,
            "ESCALATE",
        )
        original = decision.applicable_rules[0]
        for claim, ids in [
            (original.claim, ["EV-FAKE"]),
            ("기준은 999만원입니다.", original.evidence_ids),
        ]:
            forged = decision.model_copy(
                update={
                    "applicable_rules": [ApplicableRule(claim=claim, evidence_ids=ids)]
                }
            )
            check = checked.model_copy(
                update={
                    "claim_checks": [
                        ClaimCheck(
                            claim=claim,
                            status="SUPPORTED",
                            evidence_ids=ids,
                            reason="시험",
                        )
                    ]
                }
            )
            self.assertEqual(check_decision(evidence, forged, check).status, "ESCALATE")


if __name__ == "__main__":
    unittest.main()
