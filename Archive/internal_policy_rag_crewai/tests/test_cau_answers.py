"""Regressions for visible answers, complete clauses and reviewed references."""
import asyncio
import json
import unittest
from pathlib import Path
from internal_policy_rag.cau.answers import ask
from internal_policy_rag.cau.corpus import compact, default_home
from internal_policy_rag.cau.search import ResearchSearch

@unittest.skipUnless((default_home() / "CURRENT").exists(), "Requires cau-rag sync")
class AnswerCompletenessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ResearchSearch(default_home())

    def test_frozen_50_answer_requirements(self):
        cases = json.loads(Path(__file__).with_name("cau_answer_cases.json").read_text())
        for case in cases:
            with self.subTest(question=case["q"]):
                result = asyncio.run(ask(self.engine, case["q"]))
                self.assertEqual(result["status"], "EXCERPT")
                for fact in case["required"]:
                    self.assertIn(compact(fact), compact(result["answer"]))

    def test_every_rendered_claim_is_an_exact_source_excerpt(self):
        from internal_policy_rag.cau.answers import highlights
        for query in (
            "중앙구매 요청 시 제출할 서류와 사전승인 절차를 알려주세요.",
            "산학협력단 정관상 회계연도는 언제 시작해서 언제 끝나나요?",
        ):
            result = asyncio.run(ask(self.engine, query))
            sources = {c["evidence_id"]: c for c in result["citations"]}
            self.assertGreater(len(result["claims"]), 1)
            for claim in result["claims"]:
                source = sources[claim["evidence_ids"][0]]
                self.assertEqual(claim["claim"], highlights(source["text"]))
                self.assertTrue(source["sha256"])
                self.assertGreater(source["page"], 0)

    def test_unrelated_questions_still_require_clarification(self):
        for question in ("오늘 서울 날씨는?", "점심 메뉴 추천해줘", "주말 여행지는 어디가 좋아?"):
            with self.subTest(question=question):
                self.assertEqual(asyncio.run(ask(self.engine, question))["status"], "REVIEW")

if __name__ == "__main__":
    unittest.main()
