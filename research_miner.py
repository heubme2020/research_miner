# -*- coding: utf-8 -*-
"""
Research miner for a focused medical/AI topic.

Default use case:
    python research_miner.py

It searches public metadata APIs, ranks papers by relevance/value/recency, and
downloads open-access PDFs when a direct legal PDF URL is available. Paywalled or
unreachable files are recorded and skipped.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


USER_AGENT = "thyroid-research-miner/1.0 (mailto:research@example.com)"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
CURRENT_YEAR = datetime.now().year
API_TIMEOUT = 15
ARXIV_TIMEOUT = 60
ARXIV_RETRIES = 7
ARXIV_BACKOFF = 3.0
SEMANTIC_SCHOLAR_RETRIES = 7
SEMANTIC_SCHOLAR_BACKOFF = 3.0
MAX_LINKED_FOLLOWS = 6
MAX_TOTAL_ATTEMPTS = 12

DEFAULT_QUERY = (
    "thyroid nodule cancer ultrasound artificial intelligence deep learning "
    "detection diagnosis"
)
DEFAULT_PATENT_QUERY = (
    "thyroid cancer ultrasound artificial intelligence detection diagnosis"
)
DEFAULT_EPMC_QUERY = (
    '(thyroid nodule OR thyroid cancer OR thyroid carcinoma) AND '
    '(ultrasound OR ultrasonography OR sonography) AND '
    '("artificial intelligence" OR "deep learning" OR radiomics OR "machine learning")'
)

HIGH_VALUE_TERMS = {
    "review": 7,
    "systematic review": 10,
    "meta-analysis": 10,
    "guideline": 8,
    "multicenter": 8,
    "external validation": 8,
    "prospective": 6,
    "benchmark": 5,
}

JOURNAL_TIERS = [
    ("clinical top four", "the new england journal of medicine", 45),
    ("clinical top four", "new england journal of medicine", 45),
    ("clinical top four", "nejm", 45),
    ("clinical top four", "the lancet", 42),
    ("clinical top four", "lancet", 42),
    ("clinical top four", "jama", 40),
    ("clinical top four", "journal of the american medical association", 40),
    ("clinical top four", "the bmj", 38),
    ("clinical top four", "bmj", 38),
    ("basic CNS", "cell", 38),
    ("basic CNS", "nature", 40),
    ("basic CNS", "science", 40),
    ("oncology", "nature reviews cancer", 38),
    ("oncology", "cancer cell", 36),
    ("oncology", "journal of clinical oncology", 36),
    ("oncology", "jco", 36),
    ("oncology", "lancet oncology", 38),
    ("oncology", "jama oncology", 36),
    ("cardiology", "circulation", 30),
    ("cardiology", "european heart journal", 30),
    ("cardiology", "journal of the american college of cardiology", 30),
    ("cardiology", "jacc", 30),
    ("cardiology", "nature reviews cardiology", 32),
    ("radiology", "radiology", 35),
    ("radiology", "european radiology", 28),
    ("radiology", "journal of the american college of radiology", 24),
    ("radiology", "jacr", 24),
    ("ultrasound", "ultrasound in medicine & biology", 30),
    ("ultrasound", "ultrasound in medicine and biology", 30),
    ("ultrasound", "journal of ultrasound in medicine", 28),
    ("ultrasound", "ultraschall in der medizin", 26),
    ("ultrasound", "european journal of ultrasound", 24),
    ("ultrasound", "ultrasonics", 22),
    ("ultrasound engineering", "ieee transactions on ultrasonics, ferroelectrics, and frequency control", 24),
    ("ultrasound engineering", "ieee transactions on ultrasonics ferroelectrics and frequency control", 24),
    ("medical imaging ai", "medical image analysis", 36),
    ("medical imaging ai", "ieee transactions on medical imaging", 35),
    ("medical imaging ai", "npj digital medicine", 34),
    ("medical imaging ai", "lancet digital health", 38),
    ("medical imaging ai", "the lancet digital health", 38),
    ("medical imaging ai conference", "miccai", 28),
    ("medical imaging ai conference", "medical image computing and computer assisted intervention", 28),
    ("medical imaging ai conference", "cvpr", 24),
    ("medical imaging ai conference", "computer vision and pattern recognition", 24),
    ("medical imaging ai conference", "isbi", 22),
    ("medical imaging ai conference", "biomedical imaging", 22),
    ("medical imaging ai conference", "midl", 22),
    ("surgery", "annals of surgery", 30),
    ("surgery", "jama surgery", 30),
    ("surgery", "british journal of surgery", 28),
    ("neurology", "lancet neurology", 34),
    ("neurology", "jama neurology", 32),
    ("neurology", "neurology", 26),
    ("neurology", "brain", 30),
    ("gastroenterology", "gastroenterology", 32),
    ("gastroenterology", "gut", 30),
    ("gastroenterology", "hepatology", 28),
]


@dataclass
class Record:
    kind: str
    source: str
    title: str
    year: int | None = None
    date: str = ""
    authors: str = ""
    venue: str = ""
    doi: str = ""
    pmid: str = ""
    pmcid: str = ""
    patent_number: str = ""
    url: str = ""
    pdf_url: str = ""
    abstract: str = ""
    citations: int = 0
    is_open_access: bool = False
    score: float = 0.0
    downloaded_file: str = ""
    download_status: str = ""
    notes: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class SearchQueryPlan:
    prompt: str
    query: str
    patent_query: str
    europe_pmc_query: str
    terms: list[str]
    optimized: bool = True


def http_request(
    url: str,
    *,
    method: str = "GET",
    data: dict[str, Any] | None = None,
    timeout: int = API_TIMEOUT,
) -> bytes:
    body = None
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def get_json(url: str, *, timeout: int = API_TIMEOUT) -> dict[str, Any]:
    payload = http_request(url, timeout=timeout).decode("utf-8", "replace")
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"non-JSON response: {payload[:160]!r}") from exc


def post_json(url: str, data: dict[str, Any], *, timeout: int = API_TIMEOUT) -> dict[str, Any]:
    payload = http_request(url, method="POST", data=data, timeout=timeout).decode(
        "utf-8", "replace"
    )
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"non-JSON response: {payload[:160]!r}") from exc


def _looks_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_letters = [c for c in letters if c.isascii()]
    return len(ascii_letters) / len(letters) > 0.6


def translate_to_chinese(text: str, timeout: int = 8) -> str:
    """Best-effort English → 简体中文 translation via Google Translate's public gtx endpoint.

    Returns an empty string on any failure or if the input already looks Chinese.
    Chunks over-long texts so the URL stays within limits.
    """
    text = (text or "").strip()
    if not text or not _looks_english(text):
        return ""

    chunks: list[str] = []
    remaining = text
    max_chunk = 1800
    while len(remaining) > max_chunk:
        cut = remaining.rfind(". ", 0, max_chunk)
        if cut < max_chunk // 2:
            cut = max_chunk
        else:
            cut += 1
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)

    translated_parts: list[str] = []
    for chunk in chunks:
        url = "https://translate.googleapis.com/translate_a/single?" + urllib.parse.urlencode(
            {
                "client": "gtx",
                "sl": "auto",
                "tl": "zh-CN",
                "dt": "t",
                "q": chunk,
            }
        )
        request = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read().decode("utf-8", "replace")
        except Exception:
            return ""
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return ""
        if not (isinstance(data, list) and data and isinstance(data[0], list)):
            return ""
        pieces: list[str] = []
        for seg in data[0]:
            if isinstance(seg, list) and seg and seg[0]:
                pieces.append(str(seg[0]))
        translated_parts.append("".join(pieces))
    return "".join(translated_parts).strip()


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(clean_text(item) for item in value if item)
    return re.sub(r"\s+", " ", str(value)).strip()


def safe_name(value: str, limit: int = 130) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = re.sub(r"\s+", " ", value).strip(" .")
    return (value[:limit].rstrip(" .") or "untitled")


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def decode_openalex_abstract(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in index.items():
        for position in positions:
            pairs.append((position, word))
    return " ".join(word for _, word in sorted(pairs))


def year_from_date(value: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", value or "")
    return int(match.group(0)) if match else None


def first_author_list(items: list[dict[str, Any]], max_authors: int = 6) -> str:
    names = []
    for item in items[:max_authors]:
        author = item.get("author") or item
        name = author.get("display_name") or author.get("name")
        if name:
            names.append(clean_text(name))
    if len(items) > max_authors:
        names.append("et al.")
    return "; ".join(names)


def _journal_tier_hits(venue_lower: str) -> dict[str, tuple[str, int]]:
    hits: dict[str, tuple[str, int]] = {}
    for category, journal, weight in JOURNAL_TIERS:
        if journal in venue_lower:
            current = hits.get(category)
            if not current or weight > current[1]:
                hits[category] = (journal, weight)
    return hits


_QUERY_STOPWORDS = {
    "and", "or", "not", "the", "a", "an", "of", "for", "in", "on", "to", "with",
    "by", "via", "vs", "using", "based", "from", "into", "at", "as", "is", "are",
}


def _extract_query_terms(query: str) -> list[str]:
    """Extract search terms and adjacent bigrams from a natural-language query.

    Returns a list preserving order: unigrams first (length >= 3, no stopwords),
    then adjacent bigrams. Used to make the arXiv fetcher and the scorer follow
    whatever the user actually typed — not the built-in thyroid defaults.
    """
    if not query:
        return []
    words = re.findall(r"[a-z0-9][a-z0-9-]{1,}", query.lower())
    unigrams: list[str] = []
    seen: set[str] = set()
    for w in words:
        if len(w) < 3 or w in _QUERY_STOPWORDS:
            continue
        if w not in seen:
            seen.add(w)
            unigrams.append(w)
    bigrams: list[str] = []
    for i in range(len(words) - 1):
        left = words[i]
        right = words[i + 1]
        if len(left) < 3 or len(right) < 3:
            continue
        if left in _QUERY_STOPWORDS or right in _QUERY_STOPWORDS:
            continue
        bg = f"{left} {right}"
        if bg not in seen:
            seen.add(bg)
            bigrams.append(bg)
    return unigrams + bigrams


_QUERY_CONCEPTS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("甲状腺", "thyroid"), ("thyroid",)),
    (("甲状腺结节", "thyroid nodule", "thyroid nodules"), ("thyroid nodule",)),
    (("甲状腺癌", "甲状腺恶性", "thyroid cancer", "thyroid carcinoma"), ("thyroid cancer", "thyroid carcinoma")),
    (("乳头状甲状腺癌", "ptc", "papillary thyroid"), ("papillary thyroid carcinoma", "PTC")),
    (("超声", "超声图像", "超声影像", "ultrasound", "ultrasonography", "sonography"), ("ultrasound", "ultrasonography")),
    (("人工智能", "ai", "artificial intelligence"), ("artificial intelligence",)),
    (("深度学习", "deep learning"), ("deep learning",)),
    (("机器学习", "machine learning"), ("machine learning",)),
    (("cnn", "卷积神经网络", "convolutional neural"), ("convolutional neural network", "CNN")),
    (("cad", "计算机辅助", "computer-aided", "computer aided"), ("computer-aided diagnosis", "CAD")),
    (("影像组学", "radiomics"), ("radiomics",)),
    (("诊断", "diagnosis", "diagnostic"), ("diagnosis",)),
    (("检测", "探测", "detection", "detect"), ("detection",)),
    (("分类", "classification", "classify"), ("classification",)),
    (("分割", "segmentation", "segment"), ("segmentation",)),
    (("良恶性", "benign malignant", "malignancy"), ("benign", "malignant", "malignancy")),
    (("ti-rads", "tirads"), ("TI-RADS",)),
    (("淋巴结转移", "lymph node metastasis", "clnm"), ("lymph node metastasis", "CLNM")),
    (("风险分层", "risk stratification"), ("risk stratification",)),
    (("yolo",), ("YOLO",)),
    (("transformer", "vit"), ("transformer", "vision transformer")),
    (("sam", "segment anything"), ("Segment Anything", "SAM")),
    (("foundation model", "基础模型", "大模型"), ("foundation model",)),
    (("multimodal", "多模态", "multi-modal"), ("multimodal",)),
    (("elastography", "弹性成像"), ("elastography",)),
    (("doppler", "多普勒"), ("Doppler",)),
]

_SEARCH_FILLER_WORDS = {
    "paper", "papers", "article", "articles", "literature", "research", "study", "studies",
    "review", "latest", "recent", "find", "search", "about", "related", "better", "best",
    "论文", "文献", "研究", "最新", "相关", "搜索", "检索", "综述",
}


def _contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _add_unique(items: list[str], value: str, seen: set[str]) -> None:
    value = clean_text(value)
    key = value.lower()
    if value and key not in seen:
        seen.add(key)
        items.append(value)


def _quoted_phrases(text: str) -> list[str]:
    phrases = re.findall(r'"([^"]{2,80})"|“([^”]{2,80})”|‘([^’]{2,80})’', text or "")
    return [clean_text(next(part for part in group if part)) for group in phrases]


def _free_prompt_terms(prompt: str, seen: set[str], max_terms: int = 5) -> list[str]:
    terms: list[str] = []
    for phrase in _quoted_phrases(prompt):
        if len(phrase) <= 80:
            _add_unique(terms, phrase, seen)
    for term in _extract_query_terms(prompt):
        if len(terms) >= max_terms:
            break
        if " " in term:
            continue
        if term in _SEARCH_FILLER_WORDS or term.lower() in _SEARCH_FILLER_WORDS:
            continue
        if any(term.lower() in alias for aliases, _ in _QUERY_CONCEPTS for alias in aliases):
            continue
        _add_unique(terms, term, seen)
    return terms


def _boolean_group(terms: tuple[str, ...]) -> str:
    quoted = [f'"{term}"' if " " in term else term for term in terms]
    return "(" + " OR ".join(quoted) + ")"


def optimize_search_queries(prompt: str, *, optimize: bool = True) -> SearchQueryPlan:
    original = clean_text(prompt) or DEFAULT_QUERY
    if not optimize:
        return SearchQueryPlan(
            prompt=original,
            query=original,
            patent_query=original or DEFAULT_PATENT_QUERY,
            europe_pmc_query=original or DEFAULT_EPMC_QUERY,
            terms=_extract_query_terms(original),
            optimized=False,
        )

    prompt_l = original.lower()
    terms: list[str] = []
    seen: set[str] = set()
    boolean_groups: list[tuple[str, ...]] = []

    for aliases, expanded in _QUERY_CONCEPTS:
        if any(alias.lower() in prompt_l for alias in aliases):
            boolean_groups.append(expanded)
            for term in expanded:
                _add_unique(terms, term, seen)

    has_thyroid = any(token in prompt_l for token in ("甲状腺", "thyroid"))
    has_nodule = any(token in prompt_l for token in ("结节", "nodule", "nodules"))
    if has_thyroid and has_nodule and "thyroid nodule" not in seen:
        expanded = ("thyroid nodule",)
        boolean_groups.append(expanded)
        for term in expanded:
            _add_unique(terms, term, seen)

    if (
        has_thyroid
        and any(word in prompt_l for word in ("癌", "恶性", "cancer", "carcinoma", "malign"))
        and "thyroid cancer" not in seen
    ):
        expanded = ("thyroid cancer", "thyroid carcinoma")
        boolean_groups.append(expanded)
        for term in expanded:
            _add_unique(terms, term, seen)

    free_terms = _free_prompt_terms(original, seen)
    if not terms and free_terms:
        terms.extend(free_terms)
    elif free_terms:
        terms.extend(free_terms[:3])

    if not terms:
        terms = _extract_query_terms(original)[:8] or _extract_query_terms(DEFAULT_QUERY)[:8]

    if {"thyroid nodule", "thyroid cancer", "thyroid carcinoma"} & {term.lower() for term in terms}:
        terms = [term for term in terms if term.lower() != "thyroid"]
        boolean_groups = [group for group in boolean_groups if tuple(term.lower() for term in group) != ("thyroid",)]

    # Broad metadata APIs work best with a concise bag of concepts, while
    # Europe PMC benefits from explicit OR groups for biomedical synonyms.
    query = " ".join(f'"{term}"' if " " in term and term.upper() != term else term for term in terms[:12])
    patent_terms = [term for term in terms if term.lower() not in {"diagnosis", "classification"}]
    patent_query = " ".join(patent_terms[:10]) or DEFAULT_PATENT_QUERY
    if boolean_groups:
        epmc_parts = [_boolean_group(group) for group in boolean_groups[:8]]
        if free_terms:
            epmc_parts.extend(f'"{term}"' if " " in term else term for term in free_terms[:3])
        europe_pmc_query = " AND ".join(epmc_parts)
    else:
        europe_pmc_query = query or DEFAULT_EPMC_QUERY

    return SearchQueryPlan(
        prompt=original,
        query=query or original,
        patent_query=patent_query,
        europe_pmc_query=europe_pmc_query,
        terms=terms,
        optimized=(query or patent_query or europe_pmc_query) != original,
    )


def apply_query_optimization(args: argparse.Namespace, *, verbose: bool = True) -> SearchQueryPlan:
    optimize = not getattr(args, "no_query_optimization", False)
    user_query = getattr(args, "query", "") or DEFAULT_QUERY
    plan = optimize_search_queries(user_query, optimize=optimize)
    args.original_query = plan.prompt
    args.query = plan.query
    if not getattr(args, "patent_query", "") or getattr(args, "patent_query", "") == DEFAULT_PATENT_QUERY:
        args.patent_query = plan.patent_query
    if not getattr(args, "europe_pmc_query", "") or getattr(args, "europe_pmc_query", "") == DEFAULT_EPMC_QUERY:
        args.europe_pmc_query = plan.europe_pmc_query
    args.query_plan = plan
    if not verbose:
        return plan
    if plan.optimized:
        print(f"[query] prompt: {plan.prompt}", flush=True)
        print(f"[query] optimized paper query: {args.query}", flush=True)
        print(f"[query] optimized Europe PMC query: {args.europe_pmc_query}", flush=True)
        print(f"[query] optimized patent query: {args.patent_query}", flush=True)
        print(f"[query] extracted terms: {', '.join(plan.terms[:30])}", flush=True)
    else:
        print(f"[query] optimization disabled; using query: {args.query}", flush=True)
    return plan


def format_processed_queries(args: argparse.Namespace) -> list[str]:
    plan = getattr(args, "query_plan", None)
    terms = getattr(plan, "terms", []) if plan else _extract_query_terms(getattr(args, "query", ""))
    return [
        "[query] processed search content:",
        f"[query]   prompt   = {getattr(args, 'original_query', '') or getattr(args, 'query', '')}",
        f"[query]   papers   = {getattr(args, 'query', '')}",
        f"[query]   EuropePMC= {getattr(args, 'europe_pmc_query', '')}",
        f"[query]   patents  = {getattr(args, 'patent_query', '')}",
        f"[query]   terms    = {', '.join(terms[:30])}",
    ]


def write_processed_queries(path: Path, args: argparse.Namespace) -> None:
    lines = [
        "# Processed Search Queries",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
    ]
    for line in format_processed_queries(args):
        lines.append(line.replace("[query] ", "- "))
    path = writable_output_path(path)
    path.write_text("\n".join(lines), encoding="utf-8")


def score_breakdown(record: Record, query: str) -> list[tuple[str, str, float]]:
    """Pure decomposition of the score. Returns (category, detail, delta) items whose sum equals score_record().

    The scorer follows the user's query — matches to query terms/bigrams drive relevance,
    while venue tier, recency, citations, OA status and known retraction flags remain
    universal. There is no built-in bias toward any specific research domain.
    """
    text = f"{record.title} {record.abstract} {record.venue}".lower()
    title_l = record.title.lower()
    venue_l = record.venue.lower()
    items: list[tuple[str, str, float]] = []

    query_terms = _extract_query_terms(query)
    total_terms = len(query_terms) or 1
    hit_count = 0
    for term in query_terms:
        is_bigram = " " in term
        w_title = 14.0 if is_bigram else 9.0
        w_body = 7.0 if is_bigram else 3.5
        if term in title_l:
            items.append(("查询命中", f"标题命中 '{term}'{'（词组）' if is_bigram else ''}", w_title))
            hit_count += 1
        elif term in text:
            items.append(("查询命中", f"摘要/正文命中 '{term}'{'（词组）' if is_bigram else ''}", w_body))
            hit_count += 1

    if query_terms:
        ratio = hit_count / total_terms
        if hit_count == 0:
            items.append(("扣分", f"未命中任何查询词（0/{total_terms}）", -60.0))
        elif ratio >= 0.5:
            items.append(
                ("查询覆盖", f"查询覆盖率 {hit_count}/{total_terms} ({int(ratio * 100)}%)", round(20.0 * ratio, 2))
            )

    for term, weight in HIGH_VALUE_TERMS.items():
        if term in text:
            items.append(("高价值证据", f"'{term}'", float(weight)))

    tier_hits = _journal_tier_hits(venue_l)
    for category, (journal, weight) in sorted(tier_hits.items()):
        items.append(("期刊分级", f"{category}: {journal}", float(weight)))

    if record.year:
        age = max(0, CURRENT_YEAR - record.year)
        if age <= 2:
            items.append(("时效性", f"{record.year} 年（近 2 年）", 25.0))
        elif age <= 5:
            items.append(("时效性", f"{record.year} 年（近 5 年）", 17.0))
        elif age <= 10:
            items.append(("时效性", f"{record.year} 年（近 10 年）", 7.0))
        decay = round(max(0.0, 12.0 - age * 1.2), 2)
        if decay:
            items.append(("时效性", f"年龄线性衰减奖励（age={age}）", decay))

    years_alive = max(1, CURRENT_YEAR - record.year + 1) if record.year else 5
    cite_log = round(min(35.0, math.log1p(max(0, record.citations)) * 5.0), 2)
    if cite_log:
        items.append(("引用量", f"log 加权（累计 {record.citations} 引用）", cite_log))
    cite_rate = round(min(20.0, record.citations / years_alive * 2.0), 2)
    if cite_rate:
        items.append(("引用量", f"年均引用 ≈ {record.citations / years_alive:.1f}/年", cite_rate))

    if record.is_open_access or record.pdf_url:
        items.append(("开放获取", "OA / 直接 PDF 链接", 8.0))
    if record.kind == "patent":
        items.append(("类型", "专利记录", 5.0))

    if any(t in text for t in ["retracted article", "retraction notice"]):
        items.append(("扣分", "疑似撤稿", -200.0))
    return items


def score_record(record: Record, query: str) -> float:
    items = score_breakdown(record, query)
    tier_hits = _journal_tier_hits(record.venue.lower())
    if tier_hits:
        label = "期刊分级: " + "; ".join(
            f"{category}={journal}" for category, (journal, _) in sorted(tier_hits.items())
        )
        if label not in record.notes:
            record.notes = f"{record.notes}; {label}".strip("; ")
    text = f"{record.title} {record.abstract} {record.venue}".lower()
    if any(t in text for t in ["retracted article", "retraction notice"]):
        record.notes = "疑似撤稿论文"
    return round(sum(delta for _, _, delta in items), 2)


def search_openalex(query: str, limit: int, from_year: int | None) -> list[Record]:
    filters = []
    if from_year:
        filters.append(f"from_publication_date:{from_year}-01-01")
    params = {
        "search": query,
        "per-page": str(min(limit, 200)),
        "sort": "relevance_score:desc",
    }
    if filters:
        params["filter"] = ",".join(filters)
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    data = get_json(url)

    records = []
    for item in data.get("results", []):
        primary = item.get("primary_location") or {}
        source = primary.get("source") or {}
        oa = item.get("open_access") or {}
        ids = item.get("ids") or {}
        doi = clean_text(ids.get("doi", "")).replace("https://doi.org/", "")
        pdf_url = clean_text(oa.get("oa_url") or primary.get("pdf_url"))
        records.append(
            Record(
                kind="paper",
                source="OpenAlex",
                title=clean_text(item.get("title")),
                year=item.get("publication_year"),
                date=clean_text(item.get("publication_date")),
                authors=first_author_list(item.get("authorships") or []),
                venue=clean_text(source.get("display_name")),
                doi=doi,
                url=clean_text(ids.get("doi") or item.get("id")),
                pdf_url=pdf_url,
                abstract=decode_openalex_abstract(item.get("abstract_inverted_index")),
                citations=int(item.get("cited_by_count") or 0),
                is_open_access=bool(oa.get("is_oa") or pdf_url),
                raw=item,
            )
        )
    return records


def search_semantic_scholar(query: str, limit: int, from_year: int | None) -> list[Record]:
    fields = ",".join(
        [
            "title",
            "year",
            "authors",
            "venue",
            "abstract",
            "citationCount",
            "externalIds",
            "openAccessPdf",
            "url",
        ]
    )
    params = {
        "query": query,
        "limit": str(min(limit, 100)),
        "fields": fields,
    }
    if from_year:
        params["year"] = f"{from_year}-"
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
        params
    )
    data: dict[str, Any] | None = None
    last_error: Exception | None = None
    for attempt in range(1, SEMANTIC_SCHOLAR_RETRIES + 1):
        try:
            data = get_json(url, timeout=API_TIMEOUT)
            break
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504}:
                raise
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            last_error = exc
        print(
            f"[retry] Semantic Scholar attempt {attempt}/{SEMANTIC_SCHOLAR_RETRIES} failed; retrying",
            flush=True,
        )
        time.sleep(SEMANTIC_SCHOLAR_BACKOFF * attempt)
    if data is None:
        if last_error:
            raise last_error
        raise RuntimeError("Semantic Scholar request failed without an error")

    records = []
    for item in data.get("data", []):
        external = item.get("externalIds") or {}
        pdf = item.get("openAccessPdf") or {}
        authors = item.get("authors") or []
        author_names = "; ".join(clean_text(a.get("name")) for a in authors[:6] if a.get("name"))
        if len(authors) > 6:
            author_names += "; et al."
        records.append(
            Record(
                kind="paper",
                source="Semantic Scholar",
                title=clean_text(item.get("title")),
                year=item.get("year"),
                authors=author_names,
                venue=clean_text(item.get("venue")),
                doi=clean_text(external.get("DOI")),
                pmid=clean_text(external.get("PubMed")),
                pmcid=clean_text(external.get("PubMedCentral")),
                url=clean_text(item.get("url")),
                pdf_url=clean_text(pdf.get("url")),
                abstract=clean_text(item.get("abstract")),
                citations=int(item.get("citationCount") or 0),
                is_open_access=bool(pdf.get("url")),
                raw=item,
            )
        )
    return records


def search_google_scholar(query: str, limit: int, from_year: int | None) -> list[Record]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    records: list[Record] = []
    seen_titles = set()
    per_page = 10
    max_pages = max(1, math.ceil(max(limit, 1) / per_page))

    for page_index in range(max_pages):
        if len(records) >= limit:
            break
        params = {
            "q": query,
            "hl": "en",
            "num": str(per_page),
            "start": str(page_index * per_page),
        }
        if from_year:
            params["as_ylo"] = str(from_year)
        url = "https://scholar.google.com/scholar?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=8) as response:
            page = response.read().decode("utf-8", "replace")

        lower = page.lower()
        if "sorry/index" in lower or "unusual traffic" in lower or "captcha" in lower:
            raise RuntimeError("Google Scholar blocked the lightweight request")

        blocks = re.findall(r'<div class="gs_ri">(.*?)</div>\s*</div>', page, flags=re.S)
        if not blocks:
            blocks = re.findall(r'<h3 class="gs_rt".*?</h3>.*?(?=<h3 class="gs_rt"|</body>)', page, flags=re.S)
        if not blocks:
            break

        before = len(records)
        for block in blocks:
            if len(records) >= limit:
                break
            title_match = re.search(r'<h3 class="gs_rt".*?>(.*?)</h3>', block, flags=re.S)
            if not title_match:
                continue
            title_html = title_match.group(1)
            title = clean_text(re.sub(r"<.*?>", " ", html.unescape(title_html)))
            title = re.sub(r"^\[[^\]]+\]\s*", "", title)
            norm = normalize_title(title)
            if not title or norm in seen_titles:
                continue
            seen_titles.add(norm)

            link_match = re.search(r'<h3 class="gs_rt".*?<a[^>]+href="([^"]+)"', block, flags=re.S)
            result_url = html.unescape(link_match.group(1)) if link_match else ""
            pdf_url = ""
            pdf_match = re.search(r'href="([^"]+\.pdf[^"]*)"', block, flags=re.I)
            if pdf_match:
                pdf_url = html.unescape(pdf_match.group(1))
            elif result_url.lower().endswith(".pdf"):
                pdf_url = result_url

            meta = clean_text(re.sub(r"<.*?>", " ", html.unescape(" ".join(re.findall(r'<div class="gs_a">(.*?)</div>', block, flags=re.S)))))
            snippet = clean_text(re.sub(r"<.*?>", " ", html.unescape(" ".join(re.findall(r'<div class="gs_rs">(.*?)</div>', block, flags=re.S)))))
            cite_match = re.search(r"Cited by\s+(\d+)", html.unescape(block))
            year = year_from_date(meta)

            records.append(
                Record(
                    kind="paper",
                    source="Google Scholar",
                    title=title,
                    year=year,
                    authors=meta,
                    venue="Google Scholar",
                    url=result_url,
                    pdf_url=pdf_url,
                    abstract=snippet,
                    citations=int(cite_match.group(1)) if cite_match else 0,
                    is_open_access=bool(pdf_url),
                    notes="google scholar lightweight scrape; no captcha bypass",
                    raw={"search_url": url},
                )
            )
        if len(records) == before:
            break
        time.sleep(0.8)
    return records


def search_pubmed(query: str, limit: int, from_year: int | None) -> list[Record]:
    term = query
    if from_year:
        term = f"({query}) AND {from_year}:3000[pdat]"
    esearch_params = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "retmax": str(min(limit, 200)),
        "sort": "relevance",
    }
    esearch_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
        + urllib.parse.urlencode(esearch_params)
    )
    esearch = get_json(esearch_url)
    ids = esearch.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    time.sleep(0.35)

    esummary_params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "json",
    }
    esummary_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
        + urllib.parse.urlencode(esummary_params)
    )
    data = get_json(esummary_url)
    result = data.get("result", {})

    records = []
    for pmid in ids:
        item = result.get(pmid) or {}
        article_ids = item.get("articleids") or []
        doi = ""
        pmcid = ""
        for article_id in article_ids:
            id_type = article_id.get("idtype")
            value = article_id.get("value")
            if id_type == "doi":
                doi = clean_text(value)
            elif id_type == "pmc":
                pmcid = clean_text(value).upper()
        pdf_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/" if pmcid else ""
        records.append(
            Record(
                kind="paper",
                source="PubMed",
                title=clean_text(item.get("title")),
                year=year_from_date(clean_text(item.get("pubdate"))),
                date=clean_text(item.get("pubdate")),
                authors=clean_text(
                    [a.get("name") for a in (item.get("authors") or [])[:6]]
                ),
                venue=clean_text(item.get("fulljournalname") or item.get("source")),
                doi=doi,
                pmid=pmid,
                pmcid=pmcid,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                pdf_url=pdf_url,
                is_open_access=bool(pmcid),
                raw=item,
            )
        )
    return records


def search_europe_pmc(query: str, limit: int, from_year: int | None) -> list[Record]:
    epmc_query = query
    if from_year:
        epmc_query = f"({query}) AND FIRST_PDATE:[{from_year}-01-01 TO 3000-12-31]"
    params = {
        "query": epmc_query,
        "format": "json",
        "pageSize": str(min(limit, 100)),
        "resultType": "core",
    }
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        params
    )
    data = get_json(url)

    records = []
    for item in (data.get("resultList") or {}).get("result", []):
        full_text_urls = (item.get("fullTextUrlList") or {}).get("fullTextUrl") or []
        pdf_url = ""
        landing_url = ""
        for entry in full_text_urls:
            entry_url = clean_text(entry.get("url"))
            style = clean_text(entry.get("documentStyle")).lower()
            availability = clean_text(entry.get("availabilityCode")).lower()
            if not landing_url and entry_url:
                landing_url = entry_url
            if entry_url and ("pdf" in style or entry_url.lower().endswith(".pdf")):
                pdf_url = entry_url
                break
            if entry_url and availability in {"oa", "free"} and "pdf" in entry_url.lower():
                pdf_url = entry_url
                break

        pmcid = clean_text(item.get("pmcid")).upper()
        if not pdf_url and pmcid:
            pdf_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"

        records.append(
            Record(
                kind="paper",
                source="Europe PMC",
                title=clean_text(item.get("title")),
                year=year_from_date(clean_text(item.get("firstPublicationDate") or item.get("pubYear"))),
                date=clean_text(item.get("firstPublicationDate")),
                authors=clean_text(item.get("authorString")),
                venue=clean_text(item.get("journalTitle") or item.get("bookOrReportDetails")),
                doi=clean_text(item.get("doi")),
                pmid=clean_text(item.get("pmid")),
                pmcid=pmcid,
                url=landing_url
                or (
                    f"https://europepmc.org/article/{clean_text(item.get('source'))}/{clean_text(item.get('id'))}"
                    if item.get("source") and item.get("id")
                    else ""
                ),
                pdf_url=pdf_url,
                abstract=clean_text(item.get("abstractText")),
                citations=int(item.get("citedByCount") or 0),
                is_open_access=clean_text(item.get("isOpenAccess")).upper() == "Y" or bool(pdf_url),
                raw=item,
            )
        )
    return records


def fetch_arxiv_payload(search_query: str, limit: int) -> bytes:
    last_error: Exception | None = None
    per_attempt_limit = max(1, min(limit, 100))
    for attempt in range(1, ARXIV_RETRIES + 1):
        current_limit = max(10, min(per_attempt_limit, 100))
        params = {
            "search_query": search_query,
            "start": "0",
            "max_results": str(current_limit),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
        try:
            return http_request(url, timeout=ARXIV_TIMEOUT)
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            last_error = exc
            print(
                f"[retry] arXiv attempt {attempt}/{ARXIV_RETRIES} timed out or failed; "
                f"retrying with max_results={max(10, current_limit // 2)}",
                flush=True,
            )
            per_attempt_limit = max(10, current_limit // 2)
            time.sleep(ARXIV_BACKOFF * attempt)
    if last_error:
        raise last_error
    raise RuntimeError("arXiv request failed without an error")


def build_arxiv_search_queries(query: str) -> list[str]:
    terms = _extract_query_terms(query)
    unigrams = [t for t in terms if " " not in t][:4]
    queries: list[str] = []
    if unigrams:
        queries.append(" AND ".join(f'all:"{term}"' for term in unigrams))
    bigrams = [t for t in terms if " " in t][:3]
    if bigrams:
        queries.append(" OR ".join(f'all:"{term}"' for term in bigrams))
    fallback_terms = [t for t in terms if " " not in t][:2]
    if fallback_terms:
        queries.append(" AND ".join(f'all:"{term}"' for term in fallback_terms))
    fallback = clean_text(query)
    if fallback:
        queries.append(f'all:"{fallback}"')
    queries.append("cat:cs.CV OR cat:eess.IV OR cat:cs.LG OR cat:stat.ML")
    deduped: list[str] = []
    seen: set[str] = set()
    for item in queries:
        if item and item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def search_arxiv(query: str, limit: int, from_year: int | None) -> list[Record]:
    payload = b""
    search_query = ""
    errors: list[str] = []
    for candidate_query in build_arxiv_search_queries(query):
        search_query = candidate_query
        try:
            payload = fetch_arxiv_payload(candidate_query, limit)
            break
        except Exception as exc:
            errors.append(f"{candidate_query}: {type(exc).__name__}: {exc}")
            print(f"[retry] arXiv query fallback after failure: {type(exc).__name__}: {exc}", flush=True)
    if not payload:
        raise RuntimeError("arXiv failed after query fallbacks: " + " | ".join(errors[-3:]))
    root = ET.fromstring(payload)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    records = []
    for entry in root.findall("atom:entry", ns):
        title = clean_text(entry.findtext("atom:title", namespaces=ns))
        summary = clean_text(entry.findtext("atom:summary", namespaces=ns))
        published = clean_text(entry.findtext("atom:published", namespaces=ns))
        year = year_from_date(published)
        if from_year and year and year < from_year:
            continue

        authors = []
        for author in entry.findall("atom:author", ns):
            name = author.findtext("atom:name", namespaces=ns)
            if name:
                authors.append(clean_text(name))
        arxiv_id = clean_text(entry.findtext("atom:id", namespaces=ns)).rsplit("/", 1)[-1]
        doi = clean_text(entry.findtext("arxiv:doi", namespaces=ns))
        pdf_url = ""
        url_link = ""
        for link in entry.findall("atom:link", ns):
            attrs = link.attrib
            href = attrs.get("href", "")
            if attrs.get("title") == "pdf" or attrs.get("type") == "application/pdf":
                pdf_url = href
            elif attrs.get("rel") == "alternate":
                url_link = href
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        records.append(
            Record(
                kind="paper",
                source="arXiv",
                title=title,
                year=year,
                date=published[:10],
                authors="; ".join(authors[:6]) + ("; et al." if len(authors) > 6 else ""),
                venue="arXiv",
                doi=doi,
                url=url_link or f"https://arxiv.org/abs/{arxiv_id}",
                pdf_url=pdf_url,
                abstract=summary,
                is_open_access=bool(pdf_url),
                raw={"arxiv_id": arxiv_id},
            )
        )
    return records


def search_patentsview(query: str, limit: int, from_year: int | None) -> list[Record]:
    endpoint = "https://api.patentsview.org/patents/query"
    request = {
        "q": {
            "_text_any": {
                "patent_title": query,
                "patent_abstract": query,
            }
        },
        "f": [
            "patent_number",
            "patent_title",
            "patent_date",
            "patent_abstract",
            "patent_type",
            "assignees.assignee_organization",
        ],
        "o": {"per_page": min(limit, 100)},
    }
    if from_year:
        request["q"] = {
            "_and": [
                request["q"],
                {"_gte": {"patent_date": f"{from_year}-01-01"}},
            ]
        }
    data = post_json(endpoint, request)

    records = []
    for item in data.get("patents", []):
        number = clean_text(item.get("patent_number"))
        assignees = item.get("assignees") or []
        records.append(
            Record(
                kind="patent",
                source="PatentsView",
                title=clean_text(item.get("patent_title")),
                year=year_from_date(clean_text(item.get("patent_date"))),
                date=clean_text(item.get("patent_date")),
                authors=clean_text(
                    [
                        a.get("assignee_organization")
                        for a in assignees
                        if a.get("assignee_organization")
                    ]
                ),
                patent_number=number,
                url=f"https://patents.google.com/patent/US{number}",
                pdf_url=f"https://patents.google.com/patent/US{number}/pdf",
                abstract=clean_text(item.get("patent_abstract")),
                is_open_access=True,
                raw=item,
            )
        )
    return records


def patent_search_fallback(query: str, reason: str) -> list[Record]:
    search_url = "https://patents.google.com/?" + urllib.parse.urlencode({"q": query})
    return [
        Record(
            kind="patent",
            source="Google Patents search",
            title=f"Patent search fallback: {query}",
            url=search_url,
            abstract=(
                "The automated patent search did not return machine-readable patent records. "
                "Use this search link as a manual fallback; patent PDFs are downloaded only "
                "when a direct patent PDF URL is found."
            ),
            download_status="skipped: no direct patent pdf url",
            notes=reason,
        )
    ]


def search_google_patents(query: str, limit: int, from_year: int | None) -> list[Record]:
    params = {
        "q": query,
        "num": str(min(max(limit, 1), 20)),
    }
    if from_year:
        params["dups"] = "language"
    url = "https://patents.google.com/?" + urllib.parse.urlencode(params)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        page = response.read().decode("utf-8", "replace")

    if "captcha" in page.lower() or "unusual traffic" in page.lower():
        raise RuntimeError("Google Patents blocked the lightweight request")

    records = []
    seen = set()
    for match in re.finditer(r"/patent/([A-Z]{2}[A-Z0-9]+[A-Z0-9]?)", page):
        patent_id = match.group(1)
        if patent_id in seen:
            continue
        seen.add(patent_id)
        title = extract_nearby_patent_title(page, match.start()) or f"Patent {patent_id}"
        if from_year:
            patent_year = year_from_date(title)
            if patent_year and patent_year < from_year:
                continue
        records.append(
            Record(
                kind="patent",
                source="Google Patents",
                title=title,
                year=year_from_date(title),
                patent_number=patent_id,
                url=f"https://patents.google.com/patent/{patent_id}",
                pdf_url=f"https://patents.google.com/patent/{patent_id}/pdf",
                is_open_access=True,
                notes="google patents lightweight scrape; no captcha bypass",
                raw={"search_url": url},
            )
        )
        if len(records) >= limit:
            break
    return records


def extract_nearby_patent_title(page: str, position: int) -> str:
    window = page[max(0, position - 2500): position + 2500]
    candidates = []
    for pattern in [
        r"<span[^>]+class=[\"'][^\"']*result-title[^\"']*[\"'][^>]*>(.*?)</span>",
        r"<h[34][^>]*>(.*?)</h[34]>",
        r"<a[^>]+href=[\"'][^\"']*/patent/[^\"']+[\"'][^>]*>(.*?)</a>",
    ]:
        candidates.extend(re.findall(pattern, window, flags=re.I | re.S))
    for candidate in candidates:
        title = clean_text(re.sub(r"<.*?>", " ", html.unescape(candidate)))
        title = re.sub(r"^\[[^\]]+\]\s*", "", title)
        if len(title) > 12 and "patent" not in title.lower():
            return title
    return ""


def dedupe(records: list[Record]) -> list[Record]:
    by_key: dict[str, Record] = {}
    for record in records:
        if not record.title:
            continue
        key = (
            record.doi.lower()
            or record.pmid
            or record.pmcid
            or record.patent_number
            or normalize_title(record.title)
        )
        existing = by_key.get(key)
        if not existing:
            by_key[key] = record
            continue

        if record.citations > existing.citations:
            existing.citations = record.citations
        if not existing.pdf_url and record.pdf_url:
            existing.pdf_url = record.pdf_url
        if not existing.abstract and record.abstract:
            existing.abstract = record.abstract
        if not existing.venue and record.venue:
            existing.venue = record.venue
        if record.source not in existing.source:
            existing.source += f"; {record.source}"
        existing.is_open_access = existing.is_open_access or record.is_open_access
    return list(by_key.values())


def augment_open_access(records: list[Record], email: str, limit: int = 400) -> None:
    checked = 0
    for record in records:
        if checked >= limit:
            return
        if record.pdf_url or not record.doi:
            continue
        doi = record.doi.strip()
        if not doi:
            continue
        checked += 1
        url = "https://api.unpaywall.org/v2/" + urllib.parse.quote(doi, safe="") + "?" + urllib.parse.urlencode({"email": email})
        try:
            data = get_json(url, timeout=8)
        except Exception:
            continue
        best = data.get("best_oa_location") or {}
        locations = [best] + list(data.get("oa_locations") or [])
        for location in locations:
            pdf_url = clean_text(location.get("url_for_pdf"))
            landing_url = clean_text(location.get("url"))
            if pdf_url:
                record.pdf_url = pdf_url
                record.is_open_access = True
                record.notes = f"{record.notes}; pdf via Unpaywall".strip("; ")
                break
            if landing_url and not record.url:
                record.url = landing_url
        if not record.pdf_url and bool(data.get("is_oa")):
            record.is_open_access = True


_KNOWN_OA_DOI_PREFIXES = (
    "10.48550/arxiv.",   # arXiv
    "10.1101/",          # bioRxiv / medRxiv
    "10.21203/",         # Research Square
    "10.3389/",          # Frontiers
    "10.1186/",          # BMC / SpringerOpen
    "10.1371/",          # PLOS
    "10.7717/",          # PeerJ
    "10.3390/",          # MDPI
    "10.1155/",          # Hindawi
    "10.7554/",          # eLife
    "10.1038/s41467",    # Nature Communications (fully OA)
    "10.1038/s41598",    # Scientific Reports (fully OA)
    "10.1038/sdata",     # Scientific Data (fully OA)
    "10.1038/ncomms",    # legacy Nature Communications
    "10.1038/srep",      # legacy Scientific Reports
    "10.1002/open",      # Wiley OnlineOpen
    "10.1088/2632-2153", # IOP Machine Learning: Science and Technology
    "10.7150/",          # Ivyspring / Theranostics 等
    "10.2196/",          # JMIR
    "10.3346/",          # Journal of Korean Medical Science
    "10.4103/",          # Medknow OA
)


def has_download_hook(record: Record) -> bool:
    """Whether the record has a **strong** open-access signal.

    Deliberately strict — anything short of "very likely to download successfully"
    is filtered out so the user is not asked to click through paywalls.
    Accepted signals:
      • Europe PMC / PMC-hosted full text (pmcid)
      • arXiv (arxiv_id in raw, or DOI 前缀 10.48550/arxiv.)
      • Patents with patent_number (Google Patents PDF)
      • DOI whose prefix belongs to a known fully-OA publisher/journal
      • An OA flag confirmed by any source (OpenAlex / Semantic Scholar / Europe PMC / Unpaywall)
    Rejected on purpose:
      • DOI-only records without OA info (typically paywalled)
      • pdf_url without an OA flag (often broken publisher links)
      • Google Scholar results (usually landing pages, not PDFs)
    """
    if record.pmcid:
        return True
    if isinstance(record.raw, dict) and record.raw.get("arxiv_id"):
        return True
    if record.kind == "patent" and record.patent_number:
        return True
    doi = (record.doi or "").lower()
    if doi.startswith(_KNOWN_OA_DOI_PREFIXES):
        return True
    if record.is_open_access:
        return True
    return False


def pdf_target_path(record: Record, out_dir: Path) -> Path:
    filename_bits = []
    if record.year:
        filename_bits.append(str(record.year))
    if record.kind == "patent" and record.patent_number:
        filename_bits.append(record.patent_number)
    filename_bits.append(record.title)
    return out_dir / f"{safe_name('_'.join(filename_bits))}.pdf"


def already_downloaded(record: Record, out_dir: Path) -> Path | None:
    target = pdf_target_path(record, out_dir)
    try:
        if target.exists() and target.stat().st_size > 1024:
            return target
    except OSError:
        return None
    return None


def try_download_pdf(record: Record, out_dir: Path, timeout: int = 45) -> None:
    candidate_urls = build_pdf_candidates(record)
    if not candidate_urls:
        record.download_status = "skipped: no open pdf url"
        return

    target = pdf_target_path(record, out_dir)
    if target.exists() and target.stat().st_size > 1024:
        record.downloaded_file = str(target)
        record.download_status = "exists"
        return

    tried: list[str] = []
    attempts = 0
    for url in unique_urls(candidate_urls):
        if attempts >= MAX_TOTAL_ATTEMPTS:
            break
        attempts += 1
        result = fetch_pdf_or_links(url, timeout)
        tried.append(f"{url[:70]}: {result['status']}")
        if result["pdf"]:
            target.write_bytes(result["payload"])
            record.pdf_url = url
            record.downloaded_file = str(target)
            record.download_status = f"downloaded ({len(result['payload'])} bytes)"
            return
        for linked_url in result["links"][:MAX_LINKED_FOLLOWS]:
            if attempts >= MAX_TOTAL_ATTEMPTS:
                break
            attempts += 1
            linked_result = fetch_pdf_or_links(linked_url, timeout)
            tried.append(f"{linked_url[:70]}: {linked_result['status']}")
            if linked_result["pdf"]:
                target.write_bytes(linked_result["payload"])
                record.pdf_url = linked_url
                record.downloaded_file = str(target)
                record.download_status = f"downloaded ({len(linked_result['payload'])} bytes)"
                return
    record.download_status = "skipped: " + " | ".join(tried[-3:])


def is_download_confirmed(record: Record) -> bool:
    if not record.downloaded_file:
        return False
    try:
        return Path(record.downloaded_file).exists() and Path(record.downloaded_file).stat().st_size > 1024
    except OSError:
        return False


def verify_downloadable_records(
    ranked: list[Record],
    args: argparse.Namespace,
    pdf_dir: Path,
) -> tuple[list[Record], list[Record]]:
    target = max(0, args.top)
    selected = ranked[:target] if target else ranked
    candidates = [record for record in selected if has_download_hook(record)]
    verified: list[Record] = []
    failed: list[Record] = []
    print(
        f"[select] scored top {len(selected)} records; {len(candidates)} have a strong download hook",
        flush=True,
    )

    for record in selected:
        if not has_download_hook(record):
            record.download_status = record.download_status or "skipped: no strong open pdf signal in top set"
            failed.append(record)
            continue
        if args.no_download:
            record.download_status = record.download_status or "not verified: --no-download"
            failed.append(record)
            continue
        existing = already_downloaded(record, pdf_dir)
        if existing:
            record.download_status = f"skipped: already downloaded at {existing}"
            failed.append(record)
            candidate_index = len(verified) + sum(1 for item in failed if has_download_hook(item))
            print(
                f"[skip] already downloaded; candidate {candidate_index}/{len(candidates)}: "
                f"{record.title[:90]}",
                flush=True,
            )
            continue
        if not record.pdf_url and "google scholar" in record.source.lower() and record.url:
            record.pdf_url = record.url
        try_download_pdf(record, pdf_dir, timeout=args.download_timeout)
        candidate_index = len(verified) + sum(1 for item in failed if has_download_hook(item)) + 1
        print(
            f"[verify] downloaded {len(verified)}/{len(candidates)}; "
            f"candidate {candidate_index}/{len(candidates)}: "
            f"{record.download_status}: {record.title[:90]}",
            flush=True,
        )
        if is_download_confirmed(record):
            verified.append(record)
        else:
            failed.append(record)
        time.sleep(max(0.15, args.polite_sleep * 0.5))

    for record in ranked[len(selected):]:
        record.download_status = record.download_status or "skipped: below scored top set"
        failed.append(record)

    return verified, failed


def build_pdf_candidates(record: Record) -> list[str]:
    urls: list[str] = []
    if record.pdf_url:
        urls.append(record.pdf_url)
        low = record.pdf_url.lower()
        # SpringerOpen / BMC 的 /counter/pdf/DOI 或 /track/pdf/DOI 有时缺 .pdf 后缀就返回
        # HTML 计数器页；补齐后缀 + 换另一种前缀通常能直接拿到 PDF。
        if "/counter/pdf/" in low and not low.endswith(".pdf"):
            urls.append(record.pdf_url + ".pdf")
        if "/track/pdf/" in low and not low.endswith(".pdf"):
            urls.append(record.pdf_url + ".pdf")
        if "/counter/pdf/" in low:
            urls.append(record.pdf_url.replace("/counter/pdf/", "/track/pdf/"))
            if not low.endswith(".pdf"):
                urls.append(record.pdf_url.replace("/counter/pdf/", "/track/pdf/") + ".pdf")
        if "/track/pdf/" in low:
            urls.append(record.pdf_url.replace("/track/pdf/", "/counter/pdf/"))

    pmcid = (record.pmcid or "").strip().upper()
    if pmcid:
        if not pmcid.startswith("PMC"):
            pmcid = "PMC" + pmcid
        urls.append(f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf")
        resolved = resolve_pmc_pdf_url(pmcid)
        if resolved:
            urls.append(resolved)
        urls.append(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/")
        urls.append(f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/pdf/")

    arxiv_id = ""
    if isinstance(record.raw, dict):
        arxiv_id = clean_text(record.raw.get("arxiv_id"))
    doi_raw = (record.doi or "").strip()
    doi = doi_raw.lower()
    if doi:
        if doi.startswith("10.48550/arxiv."):
            arxiv_id = arxiv_id or doi.split("arxiv.", 1)[1]
        if doi.startswith("10.1101/"):
            urls.append(f"https://www.biorxiv.org/content/{doi_raw}v1.full.pdf")
            urls.append(f"https://www.medrxiv.org/content/{doi_raw}v1.full.pdf")
            urls.append(f"https://www.biorxiv.org/content/{doi_raw}v2.full.pdf")
            urls.append(f"https://www.biorxiv.org/content/{doi_raw}.full.pdf")
        if doi.startswith("10.21203/"):
            urls.append(f"https://www.researchsquare.com/article/{doi_raw.split('/', 1)[1]}/v1.pdf")
        if doi.startswith("10.3389/"):
            urls.append(f"https://www.frontiersin.org/articles/{doi_raw}/pdf")
        if doi.startswith("10.1186/"):
            # SpringerLink 直供 PDF 通常没有 subdomain cookie 校验，比子刊 counter/pdf 更稳。
            urls.append(f"https://link.springer.com/content/pdf/{doi_raw}.pdf")
        if doi.startswith("10.3390/"):
            # MDPI: article page 有 citation_pdf_url meta，让 extract 抓；直连也试一下。
            urls.append(f"https://www.mdpi.com/{doi_raw.split('/', 1)[1]}/pdf")
        if doi.startswith("10.1371/"):
            plos_map = {
                "pone": "plosone",
                "pcbi": "ploscompbiol",
                "pgen": "plosgenetics",
                "pmed": "plosmedicine",
                "pbio": "plosbiology",
                "ppat": "plospathogens",
                "pntd": "plosntds",
                "pdig": "digitalhealth",
            }
            m = re.match(r"10\.1371/journal\.([a-z]+)\.", doi)
            code = m.group(1) if m else "pone"
            journal = plos_map.get(code, "plosone")
            urls.append(
                f"https://journals.plos.org/{journal}/article/file?"
                f"id={doi_raw}&type=printable"
            )
        if doi.startswith("10.7554/"):
            urls.append(f"https://elifesciences.org/download/{doi_raw}")
        if doi.startswith("10.7717/"):
            urls.append(f"https://peerj.com/articles/{doi_raw.split('.', 2)[-1]}.pdf")
    if arxiv_id:
        urls.append(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
        urls.append(f"https://arxiv.org/pdf/{arxiv_id}")

    if doi_raw:
        urls.append(f"https://doi.org/{doi_raw}")

    if record.url and record.url not in urls:
        urls.append(record.url)

    return urls


def unique_urls(urls: list[str]) -> list[str]:
    seen = set()
    out = []
    for url in urls:
        if url and url not in seen:
            seen.add(url)
            out.append(url)
    return out


def unique_records(records: list[Record]) -> list[Record]:
    seen = set()
    out = []
    for record in records:
        marker = id(record)
        if marker in seen:
            continue
        seen.add(marker)
        out.append(record)
    return out


def fetch_pdf_or_links(url: str, timeout: int) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(url)
    referer = f"{parsed.scheme}://{parsed.netloc}/" if parsed.scheme and parsed.netloc else ""
    headers = {
        "User-Agent": BROWSER_UA,
        "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "identity",
    }
    if referer:
        headers["Referer"] = referer
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            payload = response.read()
            final_url = response.geturl()
    except Exception as exc:
        return {"pdf": False, "payload": b"", "links": [], "status": f"{type(exc).__name__}: {exc}"}

    looks_pdf = (
        payload.startswith(b"%PDF")
        or "pdf" in content_type
        or "octet-stream" in content_type
        or final_url.lower().split("?", 1)[0].endswith(".pdf")
    )
    if looks_pdf and b"<html" not in payload[:500].lower():
        if payload.startswith(b"%PDF") or len(payload) > 2048:
            return {"pdf": True, "payload": payload, "links": [], "status": "pdf"}
    if "html" in content_type or b"<html" in payload[:1000].lower():
        page = payload.decode("utf-8", "replace")
        links = extract_pdf_links(page, final_url)
        return {
            "pdf": False,
            "payload": b"",
            "links": links,
            "status": f"html page; found {len(links)} pdf links",
        }
    return {
        "pdf": False,
        "payload": b"",
        "links": [],
        "status": f"response is not pdf ({content_type or 'unknown'})",
    }


def extract_pdf_links(page: str, base_url: str) -> list[str]:
    pdf_hints = (
        "pdf",
        "/download",
        "/fulltext",
        "/full.pdf",
        "articlepdf",
        "renderpdf",
        "getpdf",
        "epdf",
    )
    links: list[str] = []
    meta_refresh = re.search(
        r'<meta[^>]+http-equiv=["\']?refresh["\']?[^>]+url=([^"\'>\s]+)',
        page,
        flags=re.I,
    )
    if meta_refresh:
        links.append(urllib.parse.urljoin(base_url, html.unescape(meta_refresh.group(1))))

    # citation_pdf_url meta tag; attributes may appear in either order.
    for pattern in (
        r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']citation_pdf_url["\']',
    ):
        m = re.search(pattern, page, flags=re.I)
        if m:
            links.append(urllib.parse.urljoin(base_url, html.unescape(m.group(1))))
            break

    # 抓所有 href/src/data-url/data-href 里含 pdf 提示词的链接
    for match in re.finditer(r'(?:href|src|data-url|data-href)=["\']([^"\']+)["\']', page, flags=re.I):
        href = html.unescape(match.group(1))
        lower = href.lower()
        if not any(hint in lower for hint in pdf_hints):
            continue
        if lower.startswith("mailto:") or lower.startswith("javascript:"):
            continue
        links.append(urllib.parse.urljoin(base_url, href))

    # BMC / SpringerLink / Wiley 等站点的 "Download PDF" 按钮，链接本身可能不含 pdf 关键字
    # (e.g. /content/pdf/DOI, /articles/DOI/download)。用 <a>...文本... 的可见文字兜底。
    anchor_pattern = re.compile(
        r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
        flags=re.I | re.S,
    )
    for match in anchor_pattern.finditer(page):
        href = html.unescape(match.group(1))
        lower = href.lower()
        if lower.startswith("mailto:") or lower.startswith("javascript:"):
            continue
        text = re.sub(r"<[^>]+>", " ", html.unescape(match.group(2))).lower()
        if ("download pdf" in text or "download the pdf" in text
                or "full text pdf" in text or "下载 pdf" in text
                or "下载全文" in text or "download full text" in text
                or (("download" in text or "pdf" in text) and "epub" not in text and len(text) < 60)):
            links.append(urllib.parse.urljoin(base_url, href))

    for match in re.finditer(r'https?://[^\s"\'<>]+\.pdf(?:\?[^\s"\'<>]+)?', page, flags=re.I):
        links.append(html.unescape(match.group(0)))

    ranked = sorted(
        unique_urls(links),
        key=lambda link: (
            0 if link.lower().endswith(".pdf") or "citation_pdf" in link.lower() else 1,
            0 if "/pdf/" in link.lower() or "pdf?" in link.lower() else 1,
        ),
    )
    return ranked


def resolve_pmc_pdf_url(pmcid: str) -> str:
    url = (
        "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?"
        + urllib.parse.urlencode({"id": pmcid})
    )
    try:
        payload = http_request(url, timeout=30)
    except Exception:
        return ""
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return ""
    for link in root.findall(".//link"):
        if link.attrib.get("format", "").lower() == "pdf":
            href = link.attrib.get("href", "")
            if href:
                return href
    return ""


def write_csv(path: Path, records: list[Record]) -> None:
    fields = [
        "kind",
        "score",
        "source",
        "title",
        "year",
        "date",
        "authors",
        "venue",
        "citations",
        "doi",
        "pmid",
        "pmcid",
        "patent_number",
        "is_open_access",
        "url",
        "pdf_url",
        "downloaded_file",
        "download_status",
        "notes",
    ]
    path = writable_output_path(path)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = asdict(record)
            row.pop("raw", None)
            writer.writerow({field: row.get(field, "") for field in fields})


def _row_to_record(row: dict[str, str]) -> Record:
    def to_int(value: str) -> int | None:
        try:
            return int(float(value)) if str(value).strip() else None
        except (TypeError, ValueError):
            return None

    def to_bool(value: str) -> bool:
        return str(value).strip().lower() in {"1", "true", "yes", "y"}

    record = Record(
        kind=clean_text(row.get("kind")) or "paper",
        source=clean_text(row.get("source")) or "Local PDF",
        title=clean_text(row.get("title")) or "Local PDF",
        year=to_int(row.get("year", "")),
        date=clean_text(row.get("date")),
        authors=clean_text(row.get("authors")),
        venue=clean_text(row.get("venue")),
        doi=clean_text(row.get("doi")),
        pmid=clean_text(row.get("pmid")),
        pmcid=clean_text(row.get("pmcid")),
        patent_number=clean_text(row.get("patent_number")),
        url=clean_text(row.get("url")),
        pdf_url=clean_text(row.get("pdf_url")),
        citations=to_int(row.get("citations", "")) or 0,
        is_open_access=to_bool(row.get("is_open_access", "")),
        downloaded_file=clean_text(row.get("downloaded_file")),
        download_status=clean_text(row.get("download_status")) or "exists",
        notes=clean_text(row.get("notes")),
    )
    try:
        record.score = float(row.get("score", "") or 0)
    except (TypeError, ValueError):
        record.score = 0.0
    return record


PDF_READ_MAX_PAGES = 8
PDF_READ_MAX_CHARS = 14000


def _clean_pdf_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def extract_pdf_text(pdf_path: Path, max_pages: int = PDF_READ_MAX_PAGES) -> tuple[str, int]:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as exc:
        return f"[PDF text extraction unavailable: install pypdf. {type(exc).__name__}: {exc}]", 0

    pieces: list[str] = []
    pages_read = 0
    try:
        reader = PdfReader(str(pdf_path))
        for page in reader.pages[:max_pages]:
            pages_read += 1
            try:
                pieces.append(page.extract_text() or "")
            except Exception:
                continue
            if sum(len(part) for part in pieces) >= PDF_READ_MAX_CHARS:
                break
    except Exception as exc:
        return f"[PDF text extraction failed: {type(exc).__name__}: {exc}]", pages_read
    return _clean_pdf_text("\n".join(pieces))[:PDF_READ_MAX_CHARS], pages_read


def _section_snippet(text: str, headings: tuple[str, ...], limit: int = 1200) -> str:
    if not text:
        return ""
    heading_pat = "|".join(re.escape(h) for h in headings)
    next_pat = (
        r"abstract|keywords?|introduction|background|materials?\s+and\s+methods?|methods?|"
        r"results?|discussion|conclusions?|references|摘要|关键词|引言|背景|方法|结果|讨论|结论|参考文献"
    )
    match = re.search(
        rf"(?is)(?:^|\n)\s*(?:\d+\.?\s*)?(?:{heading_pat})\s*[:.\n ]+(.*?)(?=\n\s*(?:\d+\.?\s*)?(?:{next_pat})\s*[:.\n ]+|\Z)",
        text,
    )
    if not match:
        return ""
    snippet = clean_text(match.group(1))
    return snippet[:limit].rstrip()


def _first_meaningful_snippet(text: str, limit: int = 1400) -> str:
    lines = [clean_text(line) for line in text.splitlines()]
    lines = [
        line for line in lines
        if len(line) >= 40
        and not re.fullmatch(r"[\d\s|.,;:()/\\-]+", line)
        and "copyright" not in line.lower()
        and "creative commons" not in line.lower()
    ]
    return clean_text(" ".join(lines[:8]))[:limit].rstrip()


def _pdf_tags(text: str) -> list[str]:
    lower = text.lower()
    rules = [
        ("review/meta-analysis", ("systematic review", "meta-analysis", "scoping review", "narrative review")),
        ("segmentation", ("segmentation", "segment", "mask", "dice coefficient")),
        ("classification/diagnosis", ("classification", "diagnosis", "diagnostic", "benign", "malignant")),
        ("lymph-node/metastasis", ("lymph node", "metastasis", "clnm", "lnm")),
        ("radiomics", ("radiomics", "radiomic")),
        ("deep learning", ("deep learning", "cnn", "transformer", "vision transformer", "yolo")),
        ("multimodal/video/CEUS", ("multimodal", "video", "cine", "contrast-enhanced", "ceus", "doppler", "elastography")),
        ("external validation", ("external validation", "multicenter", "multi-center", "prospective")),
    ]
    tags = [label for label, needles in rules if any(needle in lower for needle in needles)]
    return tags or ["PDF text"]


def build_pdf_reading_summary(pdf_path: Path) -> tuple[str, str]:
    text, pages_read = extract_pdf_text(pdf_path)
    if not text:
        return "", "PDF local reader: no extractable text found."
    if text.startswith("[PDF text extraction"):
        return "", text

    abstract = _section_snippet(text, ("abstract", "摘要"), limit=1800)
    intro = _section_snippet(text, ("introduction", "background", "引言", "背景"), limit=1200)
    methods = _section_snippet(
        text,
        ("materials and methods", "material and methods", "methods", "methodology", "方法"),
        limit=1000,
    )
    conclusion = _section_snippet(
        text,
        ("conclusion", "conclusions", "discussion", "结论", "讨论"),
        limit=1000,
    )
    if not abstract:
        abstract = _first_meaningful_snippet(text, limit=1800)

    tags = ", ".join(_pdf_tags(text))
    parts = [
        "【PDF本地阅读】",
        f"文件: {pdf_path.name}",
        f"读取: 前 {pages_read} 页，约 {len(text)} 字符",
        f"标签: {tags}",
        "",
        "【这篇讲什么】",
        abstract or "未能从 PDF 中抽取出可读正文。",
    ]
    if methods:
        parts.extend(["", "【方法/模型线索】", methods])
    if conclusion:
        parts.extend(["", "【结论/讨论线索】", conclusion])

    notes = f"PDF local reader extracted first {pages_read} pages; tags: {tags}."
    return "\n".join(parts), notes


def load_pdf_records(pdf_dir: Path, metadata_path: Path | None = None) -> list[Record]:
    if not pdf_dir.exists():
        return []

    cache_path = metadata_path.with_name("pdf_read_cache.json") if metadata_path else pdf_dir.parent / "pdf_read_cache.json"
    try:
        pdf_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        if not isinstance(pdf_cache, dict):
            pdf_cache = {}
    except Exception:
        pdf_cache = {}
    cache_dirty = False

    def cached_pdf_summary(pdf: Path) -> tuple[str, str]:
        nonlocal cache_dirty
        try:
            stat = pdf.stat()
            resolved = str(pdf.resolve())
        except OSError:
            return "", "PDF local reader: file disappeared before reading."
        cache_key = resolved.lower()
        cached = pdf_cache.get(cache_key)
        if (
            isinstance(cached, dict)
            and cached.get("mtime") == stat.st_mtime
            and cached.get("size") == stat.st_size
        ):
            return str(cached.get("abstract") or ""), clean_text(cached.get("notes"))
        abstract, notes = build_pdf_reading_summary(pdf)
        pdf_cache[cache_key] = {
            "path": resolved,
            "mtime": stat.st_mtime,
            "size": stat.st_size,
            "abstract": abstract,
            "notes": notes,
        }
        cache_dirty = True
        return abstract, notes

    metadata_by_path: dict[str, Record] = {}
    metadata_by_name: dict[str, Record] = {}
    if metadata_path and metadata_path.exists():
        try:
            with metadata_path.open("r", newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    record = _row_to_record(row)
                    if not record.downloaded_file:
                        continue
                    path = Path(record.downloaded_file)
                    metadata_by_name[path.name.lower()] = record
                    try:
                        metadata_by_path[str(path.resolve()).lower()] = record
                    except OSError:
                        pass
        except Exception:
            metadata_by_path = {}
            metadata_by_name = {}

    records: list[Record] = []
    seen: set[str] = set()
    for pdf in sorted(pdf_dir.glob("*.pdf"), key=lambda item: item.name.lower()):
        try:
            if pdf.stat().st_size <= 1024:
                continue
            resolved_key = str(pdf.resolve()).lower()
        except OSError:
            continue
        if resolved_key in seen:
            continue
        seen.add(resolved_key)

        record = metadata_by_path.get(resolved_key) or metadata_by_name.get(pdf.name.lower())
        if record:
            record.downloaded_file = str(pdf)
            record.download_status = "exists"
            if not record.abstract:
                record.abstract, pdf_notes = cached_pdf_summary(pdf)
                if pdf_notes:
                    record.notes = f"{record.notes}; {pdf_notes}".strip("; ")
            records.append(record)
            continue

        title = re.sub(r"^\d{4}[_\s-]+", "", pdf.stem)
        pdf_summary, pdf_notes = cached_pdf_summary(pdf)
        records.append(
            Record(
                kind="paper",
                source="Local PDF",
                title=title or pdf.stem,
                year=year_from_date(pdf.name),
                url=str(pdf),
                pdf_url=str(pdf),
                is_open_access=True,
                downloaded_file=str(pdf),
                download_status="exists",
                abstract=pdf_summary,
                notes=pdf_notes or "Loaded from local PDF folder without metadata.",
            )
        )
    if cache_dirty:
        try:
            cache_path.write_text(json.dumps(pdf_cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return records


def write_markdown(path: Path, records: list[Record], query: str, original_query: str = "") -> None:
    lines = [
        f"# Ranked Research Results",
        "",
        f"Query: `{query}`",
    ]
    if original_query and original_query != query:
        lines.append(f"Original prompt: `{original_query}`")
    lines.extend(
        [
            f"Generated: {datetime.now().isoformat(timespec='seconds')}",
            "",
        ]
    )
    for index, record in enumerate(records, 1):
        title = record.title.replace("[", "(").replace("]", ")")
        link = record.url or record.pdf_url
        lines.append(f"## {index}. {title}")
        lines.append("")
        lines.append(
            f"- Score: {record.score} | Year: {record.year or ''} | Source: {record.source} | Citations: {record.citations}"
        )
        if record.venue:
            lines.append(f"- Venue/assignee: {record.venue or record.authors}")
        if record.authors:
            lines.append(f"- Authors/assignees: {record.authors}")
        if record.doi:
            lines.append(f"- DOI: {record.doi}")
        if record.pmid or record.pmcid:
            lines.append(f"- PMID/PMCID: {record.pmid} {record.pmcid}".rstrip())
        if record.patent_number:
            lines.append(f"- Patent: {record.patent_number}")
        if link:
            lines.append(f"- Link: {link}")
        if record.pdf_url:
            lines.append(f"- PDF URL: {record.pdf_url}")
        lines.append(f"- Download: {record.download_status or 'not attempted'}")
        if record.abstract:
            abstract = record.abstract[:650].rstrip()
            if len(record.abstract) > 650:
                abstract += "..."
            lines.append(f"- Abstract: {abstract}")
        lines.append("")
    path = writable_output_path(path)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_raw_json(path: Path, records: list[Record]) -> None:
    payload = []
    for record in records:
        row = asdict(record)
        payload.append(row)
    path = writable_output_path(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_search_links(
    path: Path,
    query: str,
    patent_query: str,
    europe_pmc_query: str = "",
    original_query: str = "",
) -> None:
    europe_pmc_query = europe_pmc_query or query
    scholar_url = "https://scholar.google.com/scholar?" + urllib.parse.urlencode({"q": query})
    pubmed_url = "https://pubmed.ncbi.nlm.nih.gov/?" + urllib.parse.urlencode({"term": query})
    epmc_url = "https://europepmc.org/search?" + urllib.parse.urlencode({"query": europe_pmc_query})
    semantic_url = "https://www.semanticscholar.org/search?" + urllib.parse.urlencode({"q": query})
    medrxiv_url = "https://www.medrxiv.org/search/" + urllib.parse.quote(query)
    biorxiv_url = "https://www.biorxiv.org/search/" + urllib.parse.quote(query)
    patent_url = "https://patents.google.com/?" + urllib.parse.urlencode({"q": patent_query})
    cnki_url = "https://kns.cnki.net/kns8s/defaultresult/index"
    sinomed_url = "https://www.sinomed.ac.cn/"
    clinical_trials_url = "https://clinicaltrials.gov/search?" + urllib.parse.urlencode({"term": query})
    radiopaedia_url = "https://radiopaedia.org/search?" + urllib.parse.urlencode({"q": query})
    connected_papers_url = "https://www.connectedpapers.com/search?q=" + urllib.parse.quote(query)
    elicit_url = "https://elicit.com/search?q=" + urllib.parse.quote(query)
    nejm_url = "https://www.nejm.org/search?q=" + urllib.parse.quote(query)
    lancet_url = "https://www.thelancet.com/action/doSearch?" + urllib.parse.urlencode({"text1": query})
    jama_url = "https://jamanetwork.com/searchresults?" + urllib.parse.urlencode({"q": query})
    bmj_url = "https://www.bmj.com/search/advanced/" + urllib.parse.quote(query)
    cell_url = "https://www.cell.com/action/doSearch?" + urllib.parse.urlencode({"text1": query})
    nature_url = "https://www.nature.com/search?" + urllib.parse.urlencode({"q": query})
    science_url = "https://www.science.org/action/doSearch?" + urllib.parse.urlencode({"AllField": query})
    nr_cancer_url = "https://www.nature.com/search?" + urllib.parse.urlencode({"q": query, "journal": "nrc"})
    cancer_cell_url = "https://www.cell.com/cancer-cell/action/doSearch?" + urllib.parse.urlencode({"text1": query})
    jco_url = "https://ascopubs.org/action/doSearch?" + urllib.parse.urlencode({"AllField": query})
    radiology_url = "https://pubs.rsna.org/action/doSearch?" + urllib.parse.urlencode({"AllField": query})
    european_radiology_url = "https://link.springer.com/search?" + urllib.parse.urlencode({"query": query})
    umb_url = "https://www.umbjournal.org/action/doSearch?" + urllib.parse.urlencode({"text1": query})
    jum_url = "https://onlinelibrary.wiley.com/action/doSearch?" + urllib.parse.urlencode({"AllField": query})
    media_url = "https://www.sciencedirect.com/search?" + urllib.parse.urlencode({"qs": query, "pub": "Medical Image Analysis"})
    tmi_url = "https://ieeexplore.ieee.org/search/searchresult.jsp?" + urllib.parse.urlencode({"queryText": query})
    npj_dm_url = "https://www.nature.com/search?" + urllib.parse.urlencode({"q": query, "journal": "npjdigmed"})
    miccai_url = "https://papers.miccai.org/miccai-" + str(CURRENT_YEAR) + "/"
    arxiv_url = "https://arxiv.org/search/advanced?" + urllib.parse.urlencode(
        {
            "advanced": "1",
            "terms-0-operator": "AND",
            "terms-0-term": query,
            "terms-0-field": "all",
            "classification-physics_archives": "all",
            "classification-include_cross_list": "include",
            "date-filter_by": "all_dates",
            "size": "50",
            "order": "-announced_date_first",
        }
    )
    lines = [
        "# Manual Search Links",
        "",
    ]
    if original_query and original_query != query:
        lines.append(f"- Original prompt: `{original_query}`")
    lines.extend(
        [
            f"- Optimized paper query: `{query}`",
            f"- Optimized Europe PMC query: `{europe_pmc_query}`",
            f"- Optimized patent query: `{patent_query}`",
            "",
        ]
    )
    lines.extend([
        "Google Scholar is queried only with one lightweight best-effort request.",
        "If it blocks automation, use the manual link below; the script will not bypass captcha.",
        "",
        "## English literature and preprints",
        "",
        f"- PubMed: {pubmed_url}",
        f"- Europe PMC: {epmc_url}",
        f"- Semantic Scholar: {semantic_url}",
        f"- Google Scholar: {scholar_url}",
        f"- arXiv advanced search: {arxiv_url}",
        f"- medRxiv: {medrxiv_url}",
        f"- bioRxiv: {biorxiv_url}",
        "",
    ])
    lines.extend([
        "## Premier journal supplements",
        "",
        f"- NEJM: {nejm_url}",
        f"- The Lancet: {lancet_url}",
        f"- JAMA: {jama_url}",
        f"- BMJ: {bmj_url}",
        f"- Cell: {cell_url}",
        f"- Nature: {nature_url}",
        f"- Science: {science_url}",
        "",
        "## Specialty journal supplements",
        "",
        f"- Nature Reviews Cancer: {nr_cancer_url}",
        f"- Cancer Cell: {cancer_cell_url}",
        f"- Journal of Clinical Oncology: {jco_url}",
        f"- Radiology / RSNA: {radiology_url}",
        f"- European Radiology / Springer: {european_radiology_url}",
        f"- Ultrasound in Medicine & Biology: {umb_url}",
        f"- Journal of Ultrasound in Medicine / Wiley: {jum_url}",
        f"- Medical Image Analysis / ScienceDirect: {media_url}",
        f"- IEEE TMI / UFFC / ISBI search: {tmi_url}",
        f"- npj Digital Medicine: {npj_dm_url}",
        f"- MICCAI proceedings: {miccai_url}",
        "",
        "## Patents and trials",
        "",
        f"- Google Patents: {patent_url}",
        f"- ClinicalTrials.gov: {clinical_trials_url}",
        "",
        "## Chinese and clinical/teaching supplements",
        "",
        f"- CNKI: {cnki_url}",
        f"- SinoMed: {sinomed_url}",
        f"- Radiopaedia: {radiopaedia_url}",
        "",
        "## AI-assisted exploration",
        "",
        f"- Connected Papers: {connected_papers_url}",
        f"- Elicit: {elicit_url}",
        "",
    ])
    path = writable_output_path(path)
    path.write_text("\n".join(lines), encoding="utf-8")


def writable_output_path(path: Path) -> Path:
    if not path.exists():
        return path
    try:
        with path.open("a", encoding="utf-8"):
            return path
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return path.with_name(f"{path.stem}_{stamp}{path.suffix}")


def download_priority(record: Record) -> tuple[int, float]:
    url = (record.pdf_url or "").lower()
    source = record.source.lower()
    doi = (record.doi or "").lower()
    priority = 5
    if record.kind == "patent":
        priority = 7
    elif "arxiv" in source or "arxiv.org/pdf" in url or doi.startswith("10.48550/arxiv."):
        priority = 0
    elif record.pmcid or "pmc.ncbi.nlm.nih.gov" in url or "europepmc.org" in url:
        priority = 1
    elif any(host in url for host in ["frontiersin.org", "springer.com", "biomedcentral.com"]):
        priority = 2
    elif doi.startswith("10.1101/") or doi.startswith("10.21203/"):
        priority = 2
    elif doi.startswith(("10.3389/", "10.1186/", "10.1038/", "10.7717/")):
        priority = 3
    elif any(host in url for host in ["mdpi.com", "hindawi.com"]):
        priority = 4
    elif "google scholar" in source and record.url:
        priority = 6
    elif not url and record.doi:
        priority = 4
    return (priority, -record.score)


def collect_records(args: argparse.Namespace) -> list[Record]:
    tasks = [
        ("OpenAlex", lambda: search_openalex(args.query, args.max_results, args.from_year)),
        (
            "Semantic Scholar",
            lambda: search_semantic_scholar(args.query, args.max_results, args.from_year),
        ),
        ("PubMed", lambda: search_pubmed(args.query, args.max_results, args.from_year)),
    ]
    if not args.no_google_scholar:
        tasks.append(
            (
                "Google Scholar",
                lambda: search_google_scholar(args.query, args.google_scholar_results, args.from_year),
            )
        )
    if not args.no_europe_pmc:
        tasks.append(
            (
                "Europe PMC",
                lambda: search_europe_pmc(args.europe_pmc_query, args.max_results, args.from_year),
            )
        )
    if not args.no_arxiv:
        tasks.append(("arXiv", lambda: search_arxiv(args.query, args.max_results, args.from_year)))
    patent_query = args.patent_query or args.query or DEFAULT_PATENT_QUERY
    if not args.no_patents:
        tasks.append(
            (
                "Google Patents",
                lambda: search_google_patents(patent_query, args.google_patents_results, args.from_year),
            )
        )
        if args.live_patents:
            tasks.append(
                (
                    "PatentsView",
                    lambda: search_patentsview(patent_query, args.max_patents, args.from_year),
                )
            )
        else:
            print("[info] Patents: querying Google Patents lightly; add --live-patents to also query PatentsView", flush=True)

    records: list[Record] = []
    for name, task in tasks:
        try:
            found = task()
            print(f"[ok] {name}: {len(found)} records", flush=True)
            records.extend(found)
        except urllib.error.HTTPError as exc:
            print(f"[skip] {name}: HTTP {exc.code} {exc.reason}", flush=True)
        except urllib.error.URLError as exc:
            print(f"[skip] {name}: network error {exc.reason}", flush=True)
            if name == "PatentsView":
                records.extend(patent_search_fallback(patent_query, f"network error: {exc.reason}"))
        except Exception as exc:
            print(f"[skip] {name}: {type(exc).__name__}: {exc}", flush=True)
            if name == "PatentsView":
                records.extend(patent_search_fallback(patent_query, f"{type(exc).__name__}: {exc}"))
            if name == "Google Patents":
                records.extend(patent_search_fallback(patent_query, f"{type(exc).__name__}: {exc}"))
        time.sleep(args.polite_sleep)

    if not args.no_patents and not any(record.kind == "patent" for record in records):
        records.extend(patent_search_fallback(patent_query, "no patent records found"))

    records = dedupe(records)
    if not args.no_unpaywall:
        for record in records:
            record.score = score_record(record, args.query)
        records.sort(key=lambda item: item.score, reverse=True)
        # Unpaywall 用来给 DOI-only 记录补上 pdf_url / is_open_access —— 直接影响后续 OA 过滤
        # 通过率，所以预算给足；接口本身按 email 免费。
        unpaywall_budget = max(args.top * 8, 400)
        augment_open_access(records, args.unpaywall_email, limit=unpaywall_budget)
    for record in records:
        record.score = score_record(record, args.query)
    return sorted(records, key=lambda item: item.score, reverse=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find, rank, and download open papers/patents for a research topic."
    )
    parser.add_argument("--query", default=DEFAULT_QUERY, help="paper search query")
    parser.add_argument(
        "--patent-query",
        default=DEFAULT_PATENT_QUERY,
        help="patent search query; used by default unless --no-patents is set",
    )
    parser.add_argument(
        "--europe-pmc-query",
        default=DEFAULT_EPMC_QUERY,
        help="Europe PMC search query; defaults to a medical Boolean query",
    )
    parser.add_argument(
        "--no-query-optimization",
        action="store_true",
        help="use --query verbatim instead of optimizing prompt keywords into source-specific search queries",
    )
    parser.add_argument(
        "--out",
        default="research/thyroid_cancer_detection",
        help="output directory",
    )
    parser.add_argument("--max-results", type=int, default=200, help="per-source paper limit")
    parser.add_argument("--max-patents", type=int, default=20, help="patent limit")
    parser.add_argument("--top", type=int, default=127, help="records to keep in reports (hard cap)")
    parser.add_argument(
        "--google-patents-results",
        type=int,
        default=5,
        help="maximum Google Patents records to parse from one lightweight request",
    )
    parser.add_argument(
        "--google-scholar-results",
        type=int,
        default=50,
        help="maximum Google Scholar records to parse across lightweight paginated requests",
    )
    parser.add_argument(
        "--from-year",
        type=int,
        default=2021,
        help="discard older records when the source supports date filtering",
    )
    parser.add_argument(
        "--download-limit",
        type=int,
        default=0,
        help="try downloading PDFs for the top N open records (0 = all top records)",
    )
    parser.add_argument(
        "--patent-download-limit",
        type=int,
        default=15,
        help="also try downloading PDFs for the top N patent records",
    )
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=31,
        help="seconds to wait for each PDF download before skipping",
    )
    parser.add_argument(
        "--no-patents",
        action="store_true",
        help="skip patent search; by default patents are included",
    )
    parser.add_argument(
        "--live-patents",
        action="store_true",
        help="query PatentsView live instead of only adding a stable Google Patents fallback link",
    )
    parser.add_argument(
        "--no-arxiv",
        action="store_true",
        help="skip arXiv search; by default arXiv is included",
    )
    parser.add_argument(
        "--no-europe-pmc",
        action="store_true",
        help="skip Europe PMC search; by default Europe PMC is included",
    )
    parser.add_argument(
        "--no-google-scholar",
        action="store_true",
        help="skip lightweight Google Scholar search; useful if it is rate-limited",
    )
    parser.add_argument(
        "--no-unpaywall",
        action="store_true",
        help="skip DOI-based open-access PDF lookup via Unpaywall",
    )
    parser.add_argument(
        "--unpaywall-email",
        default="research@example.com",
        help="email parameter required by Unpaywall API",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="do not verify or download PDFs; final ranked report will be empty because only confirmed PDFs are presented",
    )
    parser.add_argument(
        "--polite-sleep",
        type=float,
        default=0.4,
        help="seconds to wait between API calls",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="launch the tkinter GUI (default when no CLI args are given)",
    )
    return parser.parse_args()


def main_pipeline(args: argparse.Namespace) -> Path:
    if not hasattr(args, "query_plan"):
        apply_query_optimization(args)
    out_dir = Path(args.out)
    pdf_dir = out_dir / "pdfs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    ranked = collect_records(args)
    selected = ranked[: max(0, args.top)] if args.top else ranked
    downloadable = [rec for rec in selected if has_download_hook(rec)]
    records, failed_downloads = verify_downloadable_records(ranked, args, pdf_dir)
    skipped_no_hook = len(selected) - len(downloadable)
    print(
        f"[filter] ranked {len(ranked)} → downloadable {len(downloadable)} "
        f"→ top {len(records)} (skipped {skipped_no_hook} without any PDF/DOI/PMCID/arXiv-id)",
        flush=True,
    )

    write_csv(out_dir / "metadata.csv", records)
    write_markdown(out_dir / "ranked_results.md", records, args.query, getattr(args, "original_query", ""))
    write_raw_json(out_dir / "raw_results.json", records)
    write_processed_queries(out_dir / "processed_search_queries.md", args)
    write_search_links(
        out_dir / "search_links.md",
        args.query,
        args.patent_query,
        args.europe_pmc_query,
        getattr(args, "original_query", ""),
    )
    write_csv(out_dir / "skipped_downloads.csv", failed_downloads)

    downloaded = sum(1 for record in records if record.downloaded_file)
    print("", flush=True)
    print(f"Done. Records: {len(records)}; downloaded PDFs: {downloaded}", flush=True)
    print(f"Report: {out_dir / 'ranked_results.md'}", flush=True)
    print(f"Metadata: {out_dir / 'metadata.csv'}", flush=True)
    print(f"PDF dir: {pdf_dir}", flush=True)
    return pdf_dir


def build_gui_args(
    query: str,
    out_dir: str,
    from_year: int,
    top: int,
    timeout: int,
    include_patents: bool,
    include_arxiv: bool,
    include_scholar: bool,
    include_unpaywall: bool,
    include_epmc: bool = True,
    unpaywall_email: str = "research@example.com",
) -> argparse.Namespace:
    args = argparse.Namespace(
        query=query,
        patent_query="",
        europe_pmc_query="",
        out=out_dir or "research/downloads",
        # 严格 OA 过滤后仍需凑够 top N，所以每个源多拉一些原始记录（会被各 API 上限截断）
        max_results=max(200, top * 3),
        max_patents=max(15, top // 2 or 15),
        top=top,
        google_patents_results=8,
        google_scholar_results=max(50, top * 2),
        from_year=from_year,
        download_limit=0,
        patent_download_limit=15,
        download_timeout=timeout,
        no_patents=not include_patents,
        live_patents=False,
        no_arxiv=not include_arxiv,
        no_europe_pmc=not include_epmc,
        no_google_scholar=not include_scholar,
        no_unpaywall=not include_unpaywall,
        unpaywall_email=unpaywall_email,
        no_download=False,
        polite_sleep=0.4,
        no_query_optimization=False,
    )
    apply_query_optimization(args, verbose=False)
    return args


def open_path_in_explorer(path: str) -> None:
    p = Path(path)
    if not p.exists():
        return
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            os.system(f'open "{p}"')
        else:
            os.system(f'xdg-open "{p}"')
    except Exception:
        pass


def run_gui() -> None:
    import queue as _queue
    import threading
    import webbrowser
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Research Miner — 论文 / 专利逐篇分析")
    root.geometry("1200x820")
    try:
        root.tk.call("tk", "scaling", 1.2)
    except tk.TclError:
        pass

    log_queue: "_queue.Queue[str]" = _queue.Queue()
    translations_cache: dict[str, str] = {}
    render_token = [0]  # 每次 render_current 自增，用于丢弃过期的异步翻译回调
    state: dict[str, Any] = {
        "records": [],       # 逐篇分析面板可见的记录（已过滤掉不可下载的）
        "all_records": [],   # 检索得到的全量记录，用于 CSV / JSON 报告
        "index": 0,
        "args": None,
        "pdf_dir": None,
        "out_dir": None,
        "query": "",
        "downloading": False,
    }

    class GuiWriter:
        def __init__(self, q: "_queue.Queue[str]") -> None:
            self.q = q
            self.buf = ""

        def write(self, s: str) -> int:
            self.buf += s
            while "\n" in self.buf:
                line, self.buf = self.buf.split("\n", 1)
                stripped = line.rstrip()
                if stripped:
                    self.q.put(stripped)
            return len(s)

        def flush(self) -> None:
            if self.buf.strip():
                self.q.put(self.buf.strip())
            self.buf = ""

    nb = ttk.Notebook(root)
    nb.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))

    # ===== Tab 1: 搜索参数 =====
    search_tab = ttk.Frame(nb, padding=10)
    nb.add(search_tab, text="① 搜索参数")

    ttk.Label(search_tab, text="搜索关键词 / prompt（自然语言即可）：").pack(anchor="w")
    query_txt = tk.Text(search_tab, height=4, wrap="word")
    query_txt.pack(fill=tk.X, pady=(2, 8))
    query_txt.insert("1.0", DEFAULT_QUERY)

    opt_frm = ttk.LabelFrame(search_tab, text="参数", padding=8)
    opt_frm.pack(fill=tk.X, pady=(0, 6))
    ttk.Label(opt_frm, text="起始年份:").grid(row=0, column=0, sticky="w")
    from_year_var = tk.IntVar(value=2021)
    ttk.Spinbox(opt_frm, from_=1990, to=2100, textvariable=from_year_var, width=8).grid(row=0, column=1, padx=(4, 20))
    ttk.Label(opt_frm, text="Top N 记录:").grid(row=0, column=2, sticky="w")
    top_var = tk.IntVar(value=127)
    ttk.Spinbox(opt_frm, from_=5, to=500, textvariable=top_var, width=8).grid(row=0, column=3, padx=(4, 20))
    ttk.Label(opt_frm, text="单次下载超时(秒):").grid(row=0, column=4, sticky="w")
    timeout_var = tk.IntVar(value=31)
    ttk.Spinbox(opt_frm, from_=5, to=180, textvariable=timeout_var, width=8).grid(row=0, column=5, padx=(4, 0))

    tog_frm = ttk.LabelFrame(search_tab, text="数据源开关", padding=8)
    tog_frm.pack(fill=tk.X, pady=(0, 6))
    patents_var = tk.BooleanVar(value=True)
    arxiv_var = tk.BooleanVar(value=True)
    scholar_var = tk.BooleanVar(value=True)
    epmc_var = tk.BooleanVar(value=True)
    unpaywall_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(tog_frm, text="Google Patents 专利", variable=patents_var).grid(row=0, column=0, sticky="w", padx=(0, 12))
    ttk.Checkbutton(tog_frm, text="arXiv 预印本", variable=arxiv_var).grid(row=0, column=1, sticky="w", padx=(0, 12))
    ttk.Checkbutton(tog_frm, text="Google Scholar", variable=scholar_var).grid(row=0, column=2, sticky="w", padx=(0, 12))
    ttk.Checkbutton(tog_frm, text="Europe PMC", variable=epmc_var).grid(row=0, column=3, sticky="w", padx=(0, 12))
    ttk.Checkbutton(tog_frm, text="Unpaywall 兜底找 OA", variable=unpaywall_var).grid(row=0, column=4, sticky="w")

    out_frm = ttk.LabelFrame(search_tab, text="输出目录", padding=8)
    out_frm.pack(fill=tk.X, pady=(0, 6))
    out_var = tk.StringVar(value=str(Path("research") / "downloads"))
    out_entry = ttk.Entry(out_frm, textvariable=out_var)
    out_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def browse_out() -> None:
        chosen = filedialog.askdirectory(initialdir=out_var.get() or ".")
        if chosen:
            out_var.set(chosen)

    ttk.Button(out_frm, text="浏览…", command=browse_out).pack(side=tk.LEFT, padx=(6, 0))
    ttk.Button(out_frm, text="打开", command=lambda: open_path_in_explorer(out_var.get())).pack(side=tk.LEFT, padx=(6, 0))

    action_frm = ttk.Frame(search_tab)
    action_frm.pack(fill=tk.X, pady=(6, 0))
    start_btn = ttk.Button(action_frm, text="🚀 开始检索（不自动下载）")
    start_btn.pack(side=tk.LEFT)
    ttk.Label(
        action_frm,
        text="检索完成后自动切换到「逐篇分析」，在每一篇上手动决定是否下载 PDF。",
        foreground="#666",
    ).pack(side=tk.LEFT, padx=12)

    # ===== Tab 2: 日志 =====
    log_tab = ttk.Frame(nb, padding=6)
    nb.add(log_tab, text="② 运行日志")
    log_wrap = ttk.Frame(log_tab)
    log_wrap.pack(fill=tk.BOTH, expand=True)
    log_txt = tk.Text(log_wrap, wrap="word", state="disabled", font=("Consolas", 10))
    log_scroll = ttk.Scrollbar(log_wrap, command=log_txt.yview)
    log_txt.configure(yscrollcommand=log_scroll.set)
    log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    log_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # ===== Tab 3: 逐篇分析 =====
    analysis_tab = ttk.Frame(nb, padding=8)
    nb.add(analysis_tab, text="③ 逐篇分析 & 下载")

    nav = ttk.Frame(analysis_tab)
    nav.pack(fill=tk.X)
    prev_btn = ttk.Button(nav, text="⬅ 上一篇")
    prev_btn.pack(side=tk.LEFT)
    counter_var = tk.StringVar(value="第 0 / 0 篇")
    ttk.Label(nav, textvariable=counter_var, font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT, padx=12)
    next_btn = ttk.Button(nav, text="下一篇 ➡")
    next_btn.pack(side=tk.LEFT)
    ttk.Separator(nav, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=8)
    download_btn = ttk.Button(nav, text="⬇ 下载此篇 PDF")
    download_btn.pack(side=tk.LEFT)
    download_btn.configure(text="删除此篇 PDF")
    open_url_btn = ttk.Button(nav, text="🌐 打开原文页")
    open_url_btn.pack(side=tk.LEFT, padx=(6, 0))
    ttk.Label(nav, text="快捷键: ← / → 翻页，Ctrl+D 删除当前 PDF", foreground="#888").pack(side=tk.RIGHT)

    title_var = tk.StringVar(value="（尚未检索）")
    title_lbl = ttk.Label(
        analysis_tab, textvariable=title_var, font=("Segoe UI", 13, "bold"),
        wraplength=1120, justify="left",
    )
    title_lbl.pack(anchor="w", pady=(10, 2), fill=tk.X)

    title_zh_var = tk.StringVar(value="")
    title_zh_lbl = ttk.Label(
        analysis_tab, textvariable=title_zh_var,
        font=("Microsoft YaHei UI", 11), foreground="#557",
        wraplength=1120, justify="left",
    )
    title_zh_lbl.pack(anchor="w", pady=(0, 6), fill=tk.X)

    meta_var = tk.StringVar(value="")
    ttk.Label(
        analysis_tab, textvariable=meta_var,
        foreground="#222", font=("Segoe UI", 10, "bold"),
    ).pack(anchor="w")

    meta2_var = tk.StringVar(value="")
    meta2_lbl = ttk.Label(
        analysis_tab, textvariable=meta2_var,
        foreground="#444", wraplength=1120, justify="left",
    )
    meta2_lbl.pack(anchor="w", pady=(2, 6), fill=tk.X)

    body = ttk.PanedWindow(analysis_tab, orient=tk.HORIZONTAL)
    body.pack(fill=tk.BOTH, expand=True, pady=(6, 6))

    score_frm = ttk.LabelFrame(body, text="评分明细（总分 = 各项之和）", padding=6)
    body.add(score_frm, weight=1)
    score_tree = ttk.Treeview(score_frm, columns=("category", "detail", "delta"), show="headings", height=14)
    score_tree.heading("category", text="类别")
    score_tree.heading("detail", text="明细")
    score_tree.heading("delta", text="分值")
    score_tree.column("category", width=110, anchor="w")
    score_tree.column("detail", width=340, anchor="w")
    score_tree.column("delta", width=70, anchor="e")
    score_scroll = ttk.Scrollbar(score_frm, command=score_tree.yview)
    score_tree.configure(yscrollcommand=score_scroll.set)
    score_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    score_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    score_tree.tag_configure("neg", foreground="#b00020")
    score_tree.tag_configure("pos", foreground="#0a6b34")

    abs_frm = ttk.LabelFrame(body, text="摘要 & 备注", padding=6)
    body.add(abs_frm, weight=1)
    abs_txt = tk.Text(abs_frm, wrap="word", height=14, font=("Segoe UI", 10))
    abs_scroll = ttk.Scrollbar(abs_frm, command=abs_txt.yview)
    abs_txt.configure(yscrollcommand=abs_scroll.set)
    abs_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    abs_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    dl_status_var = tk.StringVar(value="下载状态: —")
    ttk.Label(
        analysis_tab, textvariable=dl_status_var,
        foreground="#333", font=("Segoe UI", 10),
    ).pack(anchor="w", pady=(4, 0), fill=tk.X)

    status_bar = ttk.Frame(root)
    status_bar.pack(fill=tk.X, side=tk.BOTTOM)
    status_var = tk.StringVar(value="待命")
    ttk.Label(status_bar, textvariable=status_var, foreground="#555", padding=(8, 4)).pack(side=tk.LEFT)

    def poll_logs() -> None:
        drained = False
        while True:
            try:
                msg = log_queue.get_nowait()
            except _queue.Empty:
                break
            drained = True
            log_txt.configure(state="normal")
            log_txt.insert("end", msg + "\n")
            log_txt.see("end")
            log_txt.configure(state="disabled")
        root.after(120, poll_logs)
        if drained:
            root.update_idletasks()

    def _cached_zh(text: str) -> str | None:
        """Return cached translation, empty string means the source is not English."""
        if not text or not _looks_english(text):
            return ""
        return translations_cache.get(text)  # None => not yet fetched

    def _spawn_translation(text: str, expected_token: int) -> None:
        if not text or not _looks_english(text) or text in translations_cache:
            return

        def bg() -> None:
            result = translate_to_chinese(text)
            translations_cache[text] = result

            def apply() -> None:
                # If user has already navigated away, silently skip UI refresh — the
                # translation is still cached and will be reused on the next visit.
                if expected_token != render_token[0]:
                    return
                if not state["records"]:
                    return
                _fill_translated_widgets(state["records"][state["index"]])

            root.after(0, apply)

        threading.Thread(target=bg, daemon=True).start()

    def _fill_translated_widgets(r: Record) -> None:
        # Title 中译
        title_zh = _cached_zh(r.title or "")
        if title_zh is None:
            title_zh_var.set("（中译）翻译中…")
        elif title_zh:
            title_zh_var.set("（中译）" + title_zh)
        else:
            title_zh_var.set("")

        # Abstract + notes body
        abs_txt.configure(state="normal")
        abs_txt.delete("1.0", "end")
        abs_txt.insert("end", "【原文摘要】\n")
        abs_txt.insert("end", r.abstract or "（暂无摘要）")
        if r.abstract:
            abstract_zh = _cached_zh(r.abstract)
            if abstract_zh is None:
                abs_txt.insert("end", "\n\n【中译】翻译中…（后台请求 Google Translate）")
            elif abstract_zh:
                abs_txt.insert("end", "\n\n【中译】\n" + abstract_zh)
        if r.notes:
            abs_txt.insert("end", "\n\n──\n【备注】" + r.notes)
            notes_zh = _cached_zh(r.notes)
            if notes_zh is None:
                abs_txt.insert("end", "\n【备注中译】翻译中…")
            elif notes_zh:
                abs_txt.insert("end", "\n【备注中译】" + notes_zh)
        abs_txt.configure(state="disabled")

    def render_current() -> None:
        render_token[0] += 1
        my_token = render_token[0]
        recs = state["records"]
        if not recs:
            title_var.set("（暂无记录，请先在「搜索参数」页发起检索）")
            title_zh_var.set("")
            meta_var.set("")
            meta2_var.set("")
            counter_var.set("第 0 / 0 篇")
            for row in score_tree.get_children():
                score_tree.delete(row)
            abs_txt.configure(state="normal")
            abs_txt.delete("1.0", "end")
            abs_txt.configure(state="disabled")
            dl_status_var.set("下载状态: —")
            prev_btn.configure(state="disabled")
            next_btn.configure(state="disabled")
            download_btn.configure(state="disabled")
            open_url_btn.configure(state="disabled")
            return
        idx = state["index"]
        r = recs[idx]
        top = state["args"].top if state["args"] else len(recs)
        counter_var.set(f"第 {idx + 1} / {len(recs)} 篇  (top {top})")
        title_var.set(r.title or "（无标题）")
        meta_var.set(
            f"⭐ 综合评分 {r.score}   |   {r.year or '-'}   |   来源: {r.source}   |   "
            f"引用: {r.citations}   |   {'开放获取' if r.is_open_access else '非开放获取'}   |   "
            f"{'论文' if r.kind == 'paper' else '专利'}"
        )
        detail_bits: list[str] = []
        if r.venue:
            detail_bits.append(f"期刊/来源: {r.venue}")
        if r.authors:
            detail_bits.append(f"作者/受让方: {r.authors}")
        ids = []
        if r.doi:
            ids.append(f"DOI={r.doi}")
        if r.pmid:
            ids.append(f"PMID={r.pmid}")
        if r.pmcid:
            ids.append(f"PMCID={r.pmcid}")
        if r.patent_number:
            ids.append(f"Patent={r.patent_number}")
        if ids:
            detail_bits.append("   ".join(ids))
        if r.url:
            detail_bits.append(f"URL: {r.url}")
        if r.pdf_url:
            detail_bits.append(f"PDF: {r.pdf_url}")
        meta2_var.set("\n".join(detail_bits))

        for row in score_tree.get_children():
            score_tree.delete(row)
        for category, detail, delta in score_breakdown(r, state["query"]):
            tag = "neg" if delta < 0 else "pos"
            score_tree.insert("", "end", values=(category, detail, f"{delta:+g}"), tags=(tag,))

        _fill_translated_widgets(r)
        for text in (r.title, r.abstract, r.notes):
            _spawn_translation(text or "", my_token)

        if r.downloaded_file:
            dl_status_var.set(f"下载状态: ✅ 已保存 → {r.downloaded_file}")
        elif r.download_status:
            dl_status_var.set(f"下载状态: {r.download_status}")
        else:
            dl_status_var.set("下载状态: 尚未尝试")

        prev_btn.configure(state="normal" if idx > 0 else "disabled")
        next_btn.configure(state="normal" if idx < len(recs) - 1 else "disabled")
        download_btn.configure(
            state="normal" if (not state["downloading"] and r.downloaded_file) else "disabled"
        )
        open_url_btn.configure(state="normal" if (r.url or r.pdf_url) else "disabled")

    def go_prev(*_ignored: Any) -> None:
        if state["records"] and state["index"] > 0:
            state["index"] -= 1
            render_current()

    def go_next(*_ignored: Any) -> None:
        if state["records"] and state["index"] < len(state["records"]) - 1:
            state["index"] += 1
            render_current()

    def open_url_in_browser(*_ignored: Any) -> None:
        if not state["records"]:
            return
        r = state["records"][state["index"]]
        url = r.url or r.pdf_url
        if url:
            try:
                webbrowser.open(url)
            except Exception as exc:
                log_queue.put(f"[warn] 无法打开浏览器: {exc}")

    def download_current(*_ignored: Any) -> None:
        if not state["records"] or state["downloading"]:
            return
        idx = state["index"]
        r = state["records"][idx]
        pdf_dir: Path | None = state["pdf_dir"]
        if not pdf_dir:
            messagebox.showwarning("提示", "请先运行检索以确定输出目录")
            return
        timeout = state["args"].download_timeout if state["args"] else 25
        state["downloading"] = True
        download_btn.configure(state="disabled")
        dl_status_var.set("下载状态: 正在尝试下载… (可能需要数十秒)")
        status_var.set(f"下载第 {idx + 1} 篇…")

        def bg() -> None:
            if not r.pdf_url and "google scholar" in r.source.lower() and r.url:
                r.pdf_url = r.url
            try:
                try_download_pdf(r, pdf_dir, timeout=timeout)
            except Exception as exc:
                r.download_status = f"error: {type(exc).__name__}: {exc}"
            log_queue.put(f"[pdf] {r.download_status}: {r.title[:90]}")

            def done() -> None:
                state["downloading"] = False
                status_var.set("待命")
                succeeded = bool(r.downloaded_file)
                try:
                    if state["out_dir"]:
                        full = state["all_records"] or state["records"]
                        write_csv(state["out_dir"] / "metadata.csv", full)
                        write_raw_json(state["out_dir"] / "raw_results.json", full)
                except Exception as exc:
                    log_queue.put(f"[warn] 更新元数据失败: {exc}")
                if not succeeded and state["index"] < len(state["records"]) - 1:
                    log_queue.put(f"[skip] 下载失败，自动跳到下一篇")
                    state["index"] += 1
                render_current()

            root.after(0, done)

        threading.Thread(target=bg, daemon=True).start()

    def delete_current(*_ignored: Any) -> None:
        if not state["records"] or state["downloading"]:
            return
        idx = state["index"]
        r = state["records"][idx]
        if not r.downloaded_file:
            messagebox.showwarning("提示", "当前论文没有已下载的 PDF")
            return

        path = Path(r.downloaded_file)
        pdf_dir: Path | None = state["pdf_dir"]
        try:
            resolved = path.resolve()
            if pdf_dir:
                pdf_root = pdf_dir.resolve()
                if pdf_root not in resolved.parents and resolved != pdf_root:
                    messagebox.showerror("删除已取消", f"PDF 不在输出目录内，未删除：\n{path}")
                    return
            if path.exists():
                path.unlink()
        except Exception as exc:
            messagebox.showerror("删除失败", str(exc))
            return

        r.download_status = "deleted by user"
        r.downloaded_file = ""
        removed = state["records"].pop(idx)
        state["all_records"] = [
            item for item in state["all_records"]
            if item is not removed and item.downloaded_file
        ]
        if state["index"] >= len(state["records"]):
            state["index"] = max(0, len(state["records"]) - 1)
        try:
            if state["out_dir"]:
                current = state["records"]
                write_csv(state["out_dir"] / "metadata.csv", current)
                write_markdown(
                    state["out_dir"] / "ranked_results.md",
                    current,
                    state["query"],
                    getattr(state["args"], "original_query", "") if state["args"] else "",
                )
                write_raw_json(state["out_dir"] / "raw_results.json", current)
        except Exception as exc:
            log_queue.put(f"[warn] 更新元数据失败: {exc}")
        log_queue.put(f"[delete] removed PDF and record: {removed.title[:90]}")
        render_current()

    prev_btn.configure(command=go_prev)
    next_btn.configure(command=go_next)
    download_btn.configure(command=delete_current)
    open_url_btn.configure(command=open_url_in_browser)

    root.bind("<Left>", go_prev)
    root.bind("<Right>", go_next)
    root.bind("<Control-d>", delete_current)

    def merge_downloaded_records(first: list[Record], second: list[Record]) -> list[Record]:
        merged: list[Record] = []
        seen: set[str] = set()
        for record in first + second:
            key = ""
            if record.downloaded_file:
                try:
                    key = str(Path(record.downloaded_file).resolve()).lower()
                except OSError:
                    key = record.downloaded_file.lower()
            key = key or record.doi.lower() or normalize_title(record.title)
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(record)
        return merged

    def load_existing_pdfs_for_analysis(args: argparse.Namespace | None = None, *, select_tab: bool = False) -> list[Record]:
        out_dir = Path(args.out) if args else Path(out_var.get().strip() or "research/downloads")
        pdf_dir = out_dir / "pdfs"
        records = load_pdf_records(pdf_dir, out_dir / "metadata.csv")
        state["all_records"] = records
        state["records"] = records
        state["index"] = 0
        state["args"] = args
        state["pdf_dir"] = pdf_dir
        state["out_dir"] = out_dir
        state["query"] = args.query if args else ""
        render_current()
        if records:
            status_var.set(f"已从 PDF 目录加载 {len(records)} 篇")
            log_queue.put(f"[local] loaded {len(records)} PDFs from {pdf_dir}")
            if select_tab:
                nb.select(analysis_tab)
        return records

    def worker(args: argparse.Namespace) -> None:
        old_stdout = sys.stdout
        writer = GuiWriter(log_queue)
        sys.stdout = writer  # type: ignore[assignment]
        records: list[Record] = []
        out_dir = Path(args.out)
        pdf_dir = out_dir / "pdfs"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            pdf_dir.mkdir(parents=True, exist_ok=True)
            existing_records = load_pdf_records(pdf_dir, out_dir / "metadata.csv")
            if existing_records:
                log_queue.put(f"[local] using {len(existing_records)} existing PDFs from {pdf_dir}")
            ranked = collect_records(args)
            # 只保留有下载入口的，再切 top N —— 保证选出的 N 篇都能尝试下载
            selected = ranked[: max(0, args.top)] if args.top else ranked
            downloadable = [rec for rec in selected if has_download_hook(rec)]
            new_records, failed_downloads = verify_downloadable_records(ranked, args, pdf_dir)
            records = merge_downloaded_records(existing_records, new_records)
            write_csv(out_dir / "metadata.csv", records)
            write_markdown(out_dir / "ranked_results.md", records, args.query, getattr(args, "original_query", ""))
            write_raw_json(out_dir / "raw_results.json", records)
            write_processed_queries(out_dir / "processed_search_queries.md", args)
            write_search_links(
                out_dir / "search_links.md",
                args.query,
                args.patent_query,
                args.europe_pmc_query,
                getattr(args, "original_query", ""),
            )
            write_csv(
                out_dir / "skipped_downloads.csv",
                failed_downloads,
            )
            skipped_no_hook = len(selected) - len(downloadable)
            log_queue.put(
                f"[done] 原始 {len(ranked)} 条 → 有下载入口 {len(downloadable)} 条 "
                f"→ 取分数最高的 {len(records)} 条（跳过 {skipped_no_hook} 条无下载入口）"
            )
        except Exception as exc:
            log_queue.put(f"[error] {type(exc).__name__}: {exc}")
        finally:
            writer.flush()
            sys.stdout = old_stdout

        def finish() -> None:
            state["all_records"] = records
            state["records"] = records
            state["index"] = 0
            state["args"] = args
            state["pdf_dir"] = pdf_dir
            state["out_dir"] = out_dir
            state["query"] = args.query
            render_current()
            start_btn.configure(state="normal")
            msg = f"检索完成，全部 {len(records)} 条均有下载入口"
            status_var.set(msg)
            if records:
                nb.select(analysis_tab)

        root.after(0, finish)

    def start() -> None:
        query = query_txt.get("1.0", "end").strip()
        if not query:
            messagebox.showwarning("提示", "请先输入搜索关键词 / prompt")
            return
        try:
            args = build_gui_args(
                query=query,
                out_dir=out_var.get().strip(),
                from_year=int(from_year_var.get()),
                top=int(top_var.get()),
                timeout=int(timeout_var.get()),
                include_patents=patents_var.get(),
                include_arxiv=arxiv_var.get(),
                include_scholar=scholar_var.get(),
                include_unpaywall=unpaywall_var.get(),
                include_epmc=epmc_var.get(),
            )
        except (TypeError, ValueError) as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        args.no_download = False

        start_btn.configure(state="disabled")
        status_var.set("运行中… 正在检索并排序")
        log_txt.configure(state="normal")
        log_txt.delete("1.0", "end")
        log_txt.configure(state="disabled")
        existing_records = load_existing_pdfs_for_analysis(args, select_tab=True)
        if not existing_records:
            nb.select(log_tab)
        log_queue.put(f"[start] prompt = {query[:120]}")
        for line in format_processed_queries(args):
            log_queue.put(line)
        log_queue.put(f"[start] out    = {args.out}")
        log_queue.put(f"[start] top    = {args.top}   from_year = {args.from_year}   timeout = {args.download_timeout}s")
        threading.Thread(target=worker, args=(args,), daemon=True).start()

    start_btn.configure(command=start)
    poll_logs()
    load_existing_pdfs_for_analysis(select_tab=False)
    root.mainloop()


def main() -> None:
    argv = sys.argv[1:]
    if not argv or any(arg == "--gui" for arg in argv):
        run_gui()
        return
    args = parse_args()
    main_pipeline(args)


if __name__ == "__main__":
    main()
