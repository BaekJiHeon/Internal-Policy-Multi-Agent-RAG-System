"""조항 제목·본문 BM25와 원본 저장소의 Chroma 검색을 결합한다."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from ..models import Evidence
from ..rag import PolicySearchEngine
from .corpus import CATALOG, DOCS, compact, current_snapshot, open_store, url

WORD = re.compile(r"[가-힣a-zA-Z0-9]+")
PARTICLE = re.compile(
    r"(?:에서는|으로부터|에게서|에게|에서|으로|까지|부터|에도|에는|하고|이나|라도|의|은|는|이|가|을|를|와|과|로|에|도)$"
)
ARTICLE_QUERY = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
STOP = set(
    "어떻게 어떤 어떻게되나요 기준 알려줘 주세요 되는지 되나요 하나요 해요 있나요 무엇인가요 필요한가요 대한 관련 대해 거야 알려주세요 언제 어떤가요 할 수 건가요 경우 우리 해당 좀 무엇 무엇을 궁금합니다 궁금해".split()
)
# Everyday laboratory vocabulary and the terms used in the official documents.
CONCEPTS = (
    (("실험일지", "실험노트", "연구노트"), "연구노트"),
    (("틀리게", "지우고", "정정"), "수정 작성방법"),
    (("완료사진", "완료 사진", "관계서류", "발주", "인수 전"), "검수 절차 증빙자료 통합연구관리시스템"),
    (("누구 재산", "소유권", "기자재 귀속", "누구 소유"), "결과물 부산물 귀속"),
    (("사적인 일", "사적 업무", "개인 심부름"), "업무범위 제한 사적 업무 동원"),
    (("시정을 요구할", "거부할", "거절"), "부당업무 거부권 시정 요구"),
    (("다른 학생", "타 학생", "개인정보", "정보 공개"), "재정운영 정보 공개 개인정보"),
    (("연구계약", "계약을 맺"), "연구계약 명의"),
    (("과제비", "송금 전", "예산을 배정"), "연구비 선배정"),
    (("월급", "랩 공용"), "학생연구자 인건비"),
    (("실험노트", "연구노트", "랩노트", "실험기록장"), "연구노트"),
    (("보존", "보관", "보관기간", "몇년", "몇 년", "얼마나 오래"), "보관 보존기간"),
    (("원본", "가져가", "가져갈", "소유", "누구것", "누구 것"), "원본 소유"),
    (("고쳐", "오기", "정정", "고칠", "틀린"), "수정 작성방법"),
    (("증빙", "영수증"), "증빙서류 증빙"),
    (("인건비", "학생급여", "석사월급", "박사월급"), "인건비"),
    (("석사", "학부생", "학사과정", "박사", "계상률"), "학생인건비 계상기준"),
    (("통장", "계좌"), "계좌 지급"),
    (("돌려", "반납", "공동관리", "걷어", "회수해"), "회수 부당회수"),
    (("참여확약", "확약서"), "연구참여확약"),
    (
        ("중앙구매", "직접 구매", "직접구매", "직접 사", "직접사", "자체구매"),
        "중앙구매 기준",
    ),
    (("장비", "기자재"), "기계기구 장비"),
    (("시약", "소모품", "재료비"), "연구재료 소모품"),
    (("검수", "납품검사"), "검수"),
    (("연구계획", "계획변경", "예산변경", "계획 변경"), "연구계획 변경"),
    (("개인명의", "개인 명의", "교수 명의", "제 명의", "누구 명의"), "연구계약 명의"),
    (("선배정", "입금 전", "입금전", "입금 지연"), "선배정 연구비"),
    (("집행중지", "집행 중지", "지급 중지"), "연구비 지급중지 회수"),
    (("지침과", "우선순위", "우선", "충돌"), "지원기관 적용 우선순위"),
    (("검수항목", "검수사항", "점검항목", "어떤 사항"), "검수사항"),
    (("신고", "제보"), "신고"),
    (("특허", "발명신고", "직무발명"), "발명 직무발명"),
    (("기술이전", "기술료"), "기술실시계약 기술료"),
    (("간접비율", "간접비", "오버헤드"), "연구간접비 간접비"),
    (("교원자문", "산업자문", "산업 자문"), "산업자문"),
    (("계약해지", "계약 해지"), "계약 해지"),
    (("외주", "외부에 맡", "외부 위탁", "아웃소싱"), "외부용역 위탁"),
    (("연구원 채용", "재임용", "연구원 임용"), "연구원 임용"),
    (("결과보고서", "결과 보고서", "결과보고"), "연구결과보고"),
    (("권리보호", "거부권", "부당업무", "사적 업무"), "부당업무 거부권"),
)
DOMAIN_WORDS = tuple(
    "연구비 연구과제 연구계약 연구계획 연구개발 연구활동 학생연구 연구장비 연구자 연구원 실험노트 연구노트 확약 인건비 간접비 직접비 연구실 산학 특허 발명 감사 검수 구매 기술이전 기술료 기술실시 협약 자문 기자재 비목 장비심의 연구성과 계상 연구재료 시약 소모품 회의비 학회등록비 연구수당 연구기자재 실험기록장 랩노트 연구보조원 교수창업 연구보안 보안사고 산학협력 운영위원회 지원기관 연구지원 시행세칙 여비 선배정 대응자금 집행증빙".split()
)


def words(text):
    result = []
    for word in WORD.findall(text.lower()):
        if word in STOP:
            continue
        stem = PARTICLE.sub("", word) if len(word) > 2 else word
        if len(stem) > 1 and stem not in STOP:
            result.append(stem)
    return result


def features(text):
    bag = Counter()
    for word in words(text):
        bag[word] += 1.0
        if len(word) >= 3:
            for n in (2, 3):
                for start in range(len(word) - n + 1):
                    bag["~" + word[start : start + n]] += 0.55
    return bag


def expand(question):
    q = compact(question)
    return " ".join(
        dict.fromkeys(
            word
            for aliases, terms in CONCEPTS
            if any(compact(alias) in q for alias in aliases)
            for word in terms.split()
        )
    )


def in_scope(question):
    q = compact(question)
    return (
        any(w in q for w in DOMAIN_WORDS)
        or (
            "계약" in q
            and any(term in q for term in ("교수", "교직원", "명의", "연구소"))
        )
        or any(compact(d["title"]) in q for d in DOCS.values())
    )


class ResearchSearch(PolicySearchEngine):
    def __init__(self, home: Path):
        index = current_snapshot(home)
        self.locations = json.loads((index / "locations.json").read_bytes())["by_id"]
        store = open_store(index)
        super().__init__(store.list_chunks(), store=store)
        if set(self.locations) != {c.chunk_id for c in self.chunks}:
            raise ValueError(
                "근거 목록과 색인이 다릅니다. cau-rag sync --force로 재생성해 주세요."
            )
        self.bags, self.headings, self.bodies = {}, {}, {}
        self.article_chunks = {}
        df = Counter()
        for c in self.chunks:
            loc = self.locations[c.chunk_id]
            self.article_chunks.setdefault((loc["doc_id"], loc["number"]), []).append(c)
            title = c.article.partition("(")[2].rstrip(")")
            bag = features(c.content)
            bag.update({t: 5 * v for t, v in features(title).items()})
            bag.update(features(c.document_name))
            self.bags[c.chunk_id] = bag
            self.headings[c.chunk_id] = compact(title)
            self.bodies[c.chunk_id] = compact(c.content)
            df.update(bag.keys())
        count = len(self.chunks)
        self.idf = {t: math.log1p((count - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.lengths = {k: sum(b.values()) for k, b in self.bags.items()}
        self.average = sum(self.lengths.values()) / count
        for siblings in self.article_chunks.values():
            siblings.sort(key=lambda c: self.locations[c.chunk_id]["part"])

    def normalize_document_types(self, requested):
        if not requested:
            return None
        types = {
            d["domain"]
            for d in DOCS.values()
            if any(
                compact(x) in (compact(d["domain"]), compact(d["title"]))
                for x in requested
            )
        }
        return sorted(types) or None

    def search_policy(self, query, document_types=None, access_level="ALL", top_k=5):
        if not 1 <= top_k <= 20:
            raise ValueError("검색 건수는 1~20 범위입니다.")
        if not words(query):
            return []
        domains = self.normalize_document_types(document_types)
        extra = expand(query)
        vector = self.store.search(
            query + " " + extra,
            document_types=domains,
            access_level=access_level,
            top_k=20,
            min_score=0,
        )
        similarity = {hit.chunk.chunk_id: hit.score for hit in vector}
        qbag = features(query)
        qbag.update({word: value * 0.65 for word, value in features(extra).items()})
        weights = {
            t: min(2, freq) * self.idf[t] for t, freq in qbag.items() if t in self.idf
        }
        terms = set(words(query)) | set(words(extra))
        flat = compact(query)
        named = [d for d in DOCS.values() if compact(d["title"]) in flat]
        named = {
            d["id"]
            for d in named
            if not any(
                d["id"] != other["id"]
                and compact(d["title"]) in compact(other["title"])
                for other in named
            )
        }
        asked_articles = {
            n + ("의" + b if b else "") for n, b in ARTICLE_QUERY.findall(query)
        }
        ranked = []
        for chunk in self.chunks:
            ident = chunk.chunk_id
            pos = self.locations[ident]
            if (domains and chunk.document_type not in domains) or (
                named and pos["doc_id"] not in named
            ):
                continue
            if asked_articles and pos["number"] not in asked_articles:
                continue
            tf = self.bags[ident]
            k = 1.25 * (0.55 + 0.45 * self.lengths[ident] / self.average)
            bm = sum(
                w * (2.25 * tf[t]) / (tf[t] + k) for t, w in weights.items() if t in tf
            )
            heading, body = self.headings[ident], self.bodies[ident]
            title_hits = sum(len(w) ** 0.5 for w in terms if w in heading)
            body_hits = sum(1 for w in terms if w in body)
            if not (title_hits or body_hits or (named and asked_articles)):
                continue
            raw = (
                bm
                + 8 * title_hits
                + 2 * min(5, body_hits)
                + 22 * similarity.get(ident, 0)
            )
            if pos["number"] == "부칙" and not any(
                w in flat for w in ("부칙", "시행", "적용례", "경과")
            ):
                raw *= 0.45
            score = raw / (raw + 65)
            ranked.append((score, chunk))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [
            Evidence(
                evidence_id=self.evidence_id_for(c),
                **c.model_dump(exclude={"chunk_id"}),
                relevance_score=round(score, 5),
                matched_queries=[query],
            )
            for score, c in ranked[:top_k]
        ]

    def citation(self, evidence_id):
        c = self.trusted_evidence(evidence_id)
        if c is None:
            raise ValueError("검색 원문에 없는 근거 ID입니다.")
        loc = self.locations[c.chunk_id]
        doc = DOCS[loc["doc_id"]]
        return {
            **loc,
            "evidence_id": evidence_id,
            "document": c.document_name,
            "article": c.article,
            "effective": c.effective_date,
            "edition": CATALOG["edition"],
            "sha256": doc["sha256"],
            "official_url": url(doc["id"]) + f"#page={loc['page']}",
            "application_note": doc.get("application_note", ""),
            "text": c.content,
        }

    def article_citations(self, evidence_id):
        """Return every source chunk of a matched article in PDF order."""
        citation = self.citation(evidence_id)
        siblings = self.article_chunks[(citation["doc_id"], citation["number"])]
        return [self.citation(self.evidence_id_for(chunk)) for chunk in siblings]

    def referenced_citations(self, citation):
        result = []
        source = [citation["doc_id"], citation["number"]]
        for reference in CATALOG.get("references", []):
            if reference["from"] == source:
                for chunk in self.article_chunks.get(tuple(reference["to"]), []):
                    result.append(self.citation(self.evidence_id_for(chunk)))
        return result
