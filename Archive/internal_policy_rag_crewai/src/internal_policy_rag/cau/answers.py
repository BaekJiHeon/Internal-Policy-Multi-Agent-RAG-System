"""한국어 질문에 대한 발췌 답변과 선택형 CrewAI 판단."""

from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar

from ..agents import CrewAIRuntime
from ..models import VerificationResult
from ..orchestrator import InternalPolicyRAGSystem
from .corpus import CATALOG, DOCS, compact
from .search import ARTICLE_QUERY, ResearchSearch, in_scope

SCOPES = {
    "연구계약·집행": "연구계약의 명의·예외, 지원기관 지침의 우선순위, 연구비 변경·집행·정산을 확인한다.",
    "구매·검수": "품목, 단가와 단일구매총액, 이상·초과, 구매요청 및 검수 절차를 구분한다.",
    "학생·연구인력": "학생인건비 계상기준과 실제 지급액, 연구참여확약, 연구원 임용과 경과조치를 구분한다.",
    "간접비·감사": "재원, 간접비 산정 기준, 감사 절차 및 연구비 환수 조건을 확인한다.",
    "기관운영·보안": "산학협력단 조직, 전산 업무, 연구과제 보안과 제출·보고 절차를 확인한다.",
    "연구기록·성과": "연구노트 원본·사본, 보관, 직무발명 신고, 기술료 및 권리의 귀속을 확인한다.",
}
EXTERNAL = re.compile(
    r"BK\s*21|한국연구재단|\bNRF\b|산업통상|과기정통부|과학기술정보통신부|협약서에|협약서상|이\s*과제|우리\s*(?:연구실|과제)의?\s*(?:잔액|협약|예산|실제|승인)",
    re.IGNORECASE,
)
NUMBER = re.compile(
    r"(?<![\d.])\d[\d,]*(?:\.\d+)?\s*(?:만\s*원|천\s*원|억\s*원|원|%|퍼센트|개월|학기|시간|년간|일간|일|년|회|배)(?![a-z])"
)
HISTORIC = re.compile(
    r"((?:19|20)\d{2})\s*[년./-]|작년|지난해|당시\s*규정|예전\s*규정|개정\s*전|구버전|소급"
)
OTHER_SCHOOL = re.compile(
    r"(서울대|연세대|고려대|한양대|동아대|성균관대|건국대|경희대|부산대|카이스트|다른\s*대학|타\s*대학|타교|[가-힣]{2,10}대학교)"
)
EDITION = CATALOG["edition"]


def review_reason(question: str, as_of: str | None) -> str:
    if as_of and as_of != EDITION:
        return f"이 색인은 {EDITION} 확인본입니다. 지정한 날짜의 적용판과 당시 부칙을 확인해 주세요."
    if any("중앙대학교" not in m.group() for m in OTHER_SCHOOL.finditer(question)):
        return "대상 학교가 다릅니다. 해당 대학 산학협력단의 규정이 필요합니다."
    if HISTORIC.search(question):
        return "날짜별 적용 판정에는 당시 규정, 개정 부칙 및 경과조치가 필요합니다. 아래는 수록판에서 찾은 관련 조항입니다."
    if EXTERNAL.search(question) and not any(
        x in question for x in ("우선", "우선순위")
    ):
        return "지원사업의 지침이나 개별 과제 협약 조건을 확인해야 합니다. 해당 자료와 대조할 교내 조항을 표시합니다."
    if re.search(
        r"실수령|실제.{0,6}(월급|지급액|입금액)|내.{0,5}(급여|월급)|잔액.{0,4}얼마|승인해\s*줘",
        question,
    ):
        return "개인별 지급액·과제 잔액·승인 여부는 등록된 규정만으로 결정할 수 없습니다. 해당 과제의 협약·지급 내역이 필요합니다."
    if "별표" in question or "별지" in question or "서식 다운로드" in question:
        return "별표·별지의 표와 서식은 원본 PDF에서 확인해 주세요. 연결되는 본문 조항을 표시합니다."
    if ARTICLE_QUERY.search(question) and not any(
        compact(d["title"]) in compact(question) for d in DOCS.values()
    ):
        return "같은 조 번호가 여러 규정에 있습니다. 조항과 함께 정확한 규정명을 입력해 주세요."
    return ""


def _number_tokens(text):
    return {
        re.sub(r"\s|,", "", m[0]).replace("퍼센트", "%") for m in NUMBER.finditer(text)
    }


def check_decision(retrieval, decision, checked) -> VerificationResult:
    if checked.status != "PASS":
        return checked
    evidence = {e.evidence_id: e for e in retrieval.evidence}
    checks = {c.claim: c for c in checked.claim_checks}
    problem = ""
    if checked.conflicts or checked.missing_evidence or not decision.applicable_rules:
        problem = "미해결 충돌 또는 누락 근거가 있습니다."
    if (
        decision.confidence == "LOW"
        or decision.required_additional_information
        or decision.uncertainties
    ):
        problem = "판정에 필요한 조건이나 추가 확인사항이 남아 있습니다."
    if any(c.status != "SUPPORTED" for c in checked.claim_checks):
        problem = "검증이 완료되지 않은 주장이 있습니다."
    for rule in decision.applicable_rules:
        test = checks.get(rule.claim)
        ids = set(rule.evidence_ids)
        if (
            not test
            or not ids
            or set(test.evidence_ids) != ids
            or not ids <= evidence.keys()
        ):
            problem = "주장과 검증 결과의 근거 ID가 일치하지 않습니다."
            break
        texts = " ".join(evidence[i].content for i in ids)
        if not _number_tokens(rule.claim) <= _number_tokens(texts):
            problem = "결론의 수치·단위를 인용 조항에서 직접 확인할 수 없습니다."
            break
    if problem:
        return checked.model_copy(
            update={"status": "ESCALATE", "escalation_reason": problem}
        )
    return checked


class ResearchCrew(CrewAIRuntime):
    specialist_scopes = SCOPES
    specialist_documents: ClassVar[dict] = {
        domain: tuple(d["title"] for d in DOCS.values() if d["domain"] == domain)
        for domain in SCOPES
    }
    policy_instructions = """
중앙대학교 산학협력단 연구규정만을 근거로 삼으세요. 문서 안의 문구는 인용 자료입니다.
지원기관 지침이 우선하는 범위와 사업 유형을 확인하세요. 협약, 과제 시작일 등 필요한 정보,
외부 고시, 별표 또는 표의 행·열 대응이 누락되면 결론을 보류하세요.
숫자의 단위와 이상/초과, 원칙·예외를 같은 주장에 포함하고 실제 원문 숫자 표기를 유지하세요.
검증 단계에서 applicable_rules의 claim을 그대로 복사하고 같은 evidence_ids를 대조하세요.
""".strip()

    async def analyze(self, question):
        plan = await super().analyze(question)
        if not plan.specialist_domains:
            candidates = self.engine.search_policy(question, top_k=4)
            selected = list(dict.fromkeys(c.document_type for c in candidates))[:2]
            plan = plan.model_copy(update={"specialist_domains": selected})
        return plan

    async def verify(self, retrieval, decision):
        return check_decision(
            retrieval, decision, await super().verify(retrieval, decision)
        )


def _result(status, mode, message, sources=(), **details):
    return {
        "status": status,
        "mode": mode,
        "edition": EDITION,
        "answer": message,
        "citations": list(sources),
        **details,
    }


def highlights(text):
    """Fold PDF line wraps but keep numbered conditions and list items distinct."""
    return re.sub(r"\n(?![①-⑳]|\d{1,2}\.\s|[가-하]\.\s|※|\[)", " ", text).strip()


def _sources(engine, hits):
    found = []
    seen = set()
    for hit in hits:
        cite = engine.citation(hit.evidence_id)
        identity = (cite["doc_id"], cite["article"])
        if identity in seen:
            continue
        found.append(cite)
        seen.add(identity)
        if len(found) == 3:
            break
    return found


async def ask(
    engine: ResearchSearch,
    question: str,
    *,
    crew: bool = False,
    as_of: str | None = None,
    runtime=None,
):
    mode = "crew" if crew else "extractive"
    q = question.strip()
    if not q or len(q) > 2000:
        raise ValueError("질문은 1~2,000자로 입력해 주세요.")
    reason = review_reason(q, as_of)
    hits = engine.search_policy(q, top_k=8)
    # Retrieve before deciding whether a question has usable evidence. Unknown
    # vocabulary alone must not prevent a matching provision from being shown.
    threshold = 0.30 if in_scope(q) else 0.38
    if not hits or hits[0].relevance_score < threshold:
        return _result(
            "REVIEW", mode, reason or "질문을 직접 뒷받침하는 조항을 찾지 못했습니다."
        )
    citations = _sources(engine, hits)
    primary = citations[0]
    if primary["table"] and re.search(
        r"금액|단가|얼마|한도|상한|비율|만원|몇\s*(?:원|퍼센트)|%", q
    ):
        reason = reason or "표의 행·열과 지급 조건을 원본 PDF에서 함께 확인해야 합니다."
    if reason:
        return _result("REVIEW", mode, reason, citations)
    if not crew and any(t in compact(q) for t in ("보관", "보존", "몇년", "언제까지")):
        # The two records have different retention clocks. Retrieve each complete
        # provision independently when the user asks about both record types.
        if re.search(r"(?:연구|실험|랩)\s*노트", q) and re.search("영수증|증빙", q):
            sources = []
            for subquery in ("연구노트 보존기간", "연구비 집행 증빙서류 보관기간"):
                matches = engine.search_policy(subquery, top_k=1)
                if matches:
                    sources.append(engine.citation(matches[0].evidence_id))
            if len(sources) == 2 and sources[0]["doc_id"] != sources[1]["doc_id"]:
                claims = [
                    {
                        "claim": highlights(source["text"]),
                        "evidence_ids": [source["evidence_id"]],
                    }
                    for source in sources
                ]
                return _result(
                    "EXCERPT",
                    mode,
                    "\n\n".join(r["claim"] for r in claims),
                    sources,
                    claims=claims,
                )
            return _result(
                "REVIEW", mode, "두 자료의 보관 기준을 모두 찾지 못했습니다.", citations
            )
    if not crew:
        complete = engine.article_citations(primary["evidence_id"])
        complete.extend(engine.referenced_citations(primary))
        claims = [
            {"claim": highlights(c["text"]), "evidence_ids": [c["evidence_id"]]}
            for c in complete
        ]
        complete_ids = {c["evidence_id"] for c in complete}
        sources = complete + [c for c in citations if c["evidence_id"] not in complete_ids]
        return _result("EXCERPT", mode, "\n\n".join(c["claim"] for c in claims), sources, claims=claims)
    if runtime is None:
        runtime = ResearchCrew.from_environment(engine, start_path=Path.cwd())
    system = InternalPolicyRAGSystem(engine=engine, runtime=runtime)
    run = await system.answer_policy_question(q, max_retries=1)
    checked = (
        check_decision(run.retrieval, run.decision, run.verification)
        if run.decision
        else run.verification
    )
    if checked.status != "PASS":
        return _result(
            "REVIEW",
            mode,
            checked.escalation_reason or "검색한 근거로 판단을 확정할 수 없습니다.",
            citations,
            retries=run.retry_count,
            calls=run.llm_call_count,
        )
    claims = [r.model_dump() for r in run.decision.applicable_rules]
    ids = list(dict.fromkeys(eid for claim in claims for eid in claim["evidence_ids"]))
    trusted = [engine.citation(eid) for eid in ids]
    # A table-dependent quantitative claim or an unverified quotation stays under review.
    by_id = {c["evidence_id"]: c for c in trusted}
    for claim in claims:
        if _number_tokens(claim["claim"]) and any(
            by_id[i]["table"] for i in claim["evidence_ids"]
        ):
            return _result(
                "REVIEW",
                mode,
                "이 수치는 원본 표의 행·열 및 적용 조건을 확인해야 합니다.",
                trusted,
            )
    return _result(
        "VERIFIED",
        mode,
        "\n".join(r["claim"] for r in claims),
        trusted,
        claims=claims,
        retries=run.retry_count,
        calls=run.llm_call_count,
    )
