"""Dependency-free hybrid lexical retriever (BM25 + sparse TF-IDF + RRF)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import ParsedHandbook, SectionChunk

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "all",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "each",
        "every",
        "for",
        "from",
        "get",
        "got",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "many",
        "may",
        "me",
        "much",
        "must",
        "my",
        "need",
        "of",
        "on",
        "or",
        "our",
        "per",
        "should",
        "so",
        "take",
        "than",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "use",
        "used",
        "want",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

# Conservative query-side HR synonym expansion (applied at fractional weight).
_HR_SYNONYMS: dict[str, tuple[str, ...]] = {
    "abroad": ("outside", "india"),
    "accommodation": ("hotel", "stay"),
    "appraisal": ("performance", "review"),
    "attire": ("dress", "code", "clothes"),
    "badge": ("id", "card"),
    "bike": ("two-wheeler", "vehicle"),
    "broadband": ("internet", "home", "allowance"),
    "budget": ("limit", "allowance"),
    "cab": ("taxi", "transport"),
    "carryover": ("carry", "forward"),
    "childbirth": ("birth", "paternity", "maternity"),
    "clothes": ("dress", "code"),
    "commute": ("travel", "home", "office"),
    "compensation": ("salary", "ctc"),
    "comp-off": ("compensatory", "off"),
    "compoff": ("compensatory", "off"),
    "computer": ("laptop", "equipment"),
    "counselling": ("eap", "employee", "assistance"),
    "counseling": ("eap", "employee", "assistance"),
    "course": ("learning", "certification"),
    "dad": ("paternity", "male"),
    "death": ("bereavement", "family"),
    "dentist": ("dental",),
    "dependent": ("spouse", "children", "parents"),
    "developer": ("software", "engineer"),
    "dinner": ("meal", "meals", "client"),
    "dismiss": ("dismissal", "disciplinary"),
    "doctor": ("medical", "certificate"),
    "drink": ("alcohol", "pantry"),
    "encash": ("paid", "out", "unused"),
    "encashed": ("paid", "out", "unused"),
    "equipment": ("laptop", "chair"),
    "fast": ("working", "days", "aims", "answer"),
    "father": ("paternity", "parents"),
    "fathers": ("paternity",),
    "file": ("submit", "claim"),
    "fire": ("alarm", "drill", "safety"),
    "fix": ("correct", "correction"),
    "flight": ("flights", "air", "km"),
    "fly": ("flight", "flights", "economy"),
    "forget": ("forgot", "correct"),
    "funeral": ("bereavement",),
    "hospital": ("health", "insurance", "claim"),
    "ill": ("sick", "illness", "medical"),
    "illness": ("sick", "medical"),
    "increment": ("performance", "review", "salary"),
    "injury": ("accident", "sick", "first", "aid"),
    "internet": ("wifi", "broadband", "home"),
    "kid": ("child", "children"),
    "lodging": ("hotel", "stay"),
    "lose": ("lost", "stolen"),
    "lost": ("lost", "stolen", "report"),
    "lunch": ("meal", "meals", "break"),
    "marriage": ("wedding", "marriage"),
    "married": ("marriage", "spouse"),
    "meal": ("meal", "meals", "dinner"),
    "mental": ("counselling", "eap", "assistance"),
    "metro": ("mumbai", "delhi", "bengaluru", "uplift"),
    "mobile": ("phone", "mobile"),
    "mom": ("maternity",),
    "mother": ("maternity",),
    "mothers": ("maternity", "women"),
    "motorcycle": ("two-wheeler", "vehicle"),
    "notebook": ("laptop",),
    "overseas": ("outside", "india", "international"),
    "overtime": ("weekend", "compensatory", "night"),
    "parent": ("parents", "parents-in-law"),
    "password": ("passwords", "characters"),
    "paycheck": ("salary", "payslip"),
    "payout": ("bonus", "settlement", "paid"),
    "penalty": ("cost", "charge", "deducted"),
    "phone": ("mobile", "phone"),
    "pregnant": ("maternity", "pregnancy"),
    "pregnancy": ("maternity",),
    "pto": ("earned", "casual", "leave"),
    "quit": ("resign", "notice", "leaving"),
    "quitting": ("resign", "notice", "leaving"),
    "ram": ("memory", "gb", "laptop"),
    "reimburse": ("reimbursed", "claim", "allowance"),
    "reimbursement": ("claim", "allowance", "reimbursed"),
    "remote": ("work", "home", "remotely"),
    "remuneration": ("salary", "ctc"),
    "resign": ("resignation", "notice", "leaving"),
    "resigning": ("resign", "resignation", "notice"),
    "respond": ("answer", "tickets", "days"),
    "retire": ("gratuity", "leaving"),
    "scooter": ("two-wheeler", "vehicle"),
    "settled": ("settlement", "paid"),
    "sleep": ("night", "hotel"),
    "stay": ("hotel", "night"),
    "stolen": ("lost", "stolen", "police"),
    "tax": ("income", "tax", "form", "16"),
    "telework": ("work", "home"),
    "terminate": ("ends", "employment", "notice"),
    "theft": ("stolen", "police", "lost"),
    "training": ("learning", "mandatory", "courses"),
    "trip": ("travel", "business"),
    "unpaid": ("leave", "without", "pay", "lwp"),
    "unwell": ("sick", "illness"),
    "vacation": ("earned", "leave", "holiday"),
    "vehicle": ("car", "two-wheeler", "km"),
    "wedding": ("marriage",),
    "wifi": ("internet", "vpn", "network"),
}

_COMMA_NUM_RE = re.compile(r"(?<=\d),(?=\d)")
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:\?\s+|;\s+|\band\s+(?:also\s+)?)\s*", re.IGNORECASE)
_QUESTION_CUE_RE = re.compile(r"\b(?:what|when|where|which|who|how|can|do|does|is|are)\b", re.IGNORECASE)


@dataclass(frozen=True)
class RetrievedSection:
    """A retrieved handbook section along with its component and fused scores."""

    chunk: SectionChunk
    rrf_score: float
    bm25_score: float
    tfidf_score: float


def _normalize_stem(token: str) -> str:
    """Apply conservative English suffix normalization while preserving numbers and codes."""
    if len(token) <= 3 or token[0].isdigit():
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        stem = token[:-3]
        if len(stem) >= 4 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    if token.endswith("es") and len(token) > 5 and token[-3] in {"s", "x", "z", "h"}:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 4:
        return token[:-1]
    return token


def _tokenize(text: str, *, stem: bool = True) -> list[str]:
    """Tokenize text into normalized lowercase terms, stripping stopwords."""
    cleaned = _COMMA_NUM_RE.sub("", text.lower().replace("₹", " "))
    cleaned = cleaned.replace("f&f", " f&f fnf ")
    raw_tokens = re.findall(r"[a-z0-9&]+(?:\.[0-9]+)?", cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        norm = _normalize_stem(tok) if stem else tok
        if norm and norm not in _STOPWORDS:
            tokens.append(norm)
    return tokens


def _bigrams(tokens: list[str]) -> list[str]:
    return [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]


class HybridRetriever:
    """Hybrid lexical retriever combining BM25 and sparse TF-IDF cosine similarity via RRF."""

    def __init__(
        self,
        parsed: ParsedHandbook,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ) -> None:
        self.sections = parsed.sections
        self.abbreviations = parsed.abbreviations
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k

        self._n_docs = len(self.sections)
        self._doc_lens: list[int] = []
        self._doc_tf: list[Counter[str]] = []
        self._bm25_df: Counter[str] = Counter()
        self._bm25_idf: dict[str, float] = {}
        self._avg_dl = 1.0

        self._tfidf_vecs: list[dict[str, float]] = []
        self._tfidf_idf: dict[str, float] = {}

        self._build_index()

    def _build_index(self) -> None:
        if self._n_docs == 0:
            return

        tfidf_docs: list[list[str]] = []
        tfidf_df: Counter[str] = Counter()

        for sec in self.sections:
            header_tokens = _tokenize(f"{sec.section} {sec.chapter}")
            body_tokens = _tokenize(sec.body)
            doc_tokens = header_tokens + header_tokens + body_tokens
            self._doc_lens.append(len(doc_tokens))
            counts = Counter(doc_tokens)
            self._doc_tf.append(counts)
            for term in counts:
                self._bm25_df[term] += 1

            uni = header_tokens + body_tokens
            features = uni + _bigrams(uni)
            tfidf_docs.append(features)
            for feat in set(features):
                tfidf_df[feat] += 1

        self._avg_dl = sum(self._doc_lens) / self._n_docs if self._n_docs else 1.0

        for term, df in self._bm25_df.items():
            self._bm25_idf[term] = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)

        for feat, df in tfidf_df.items():
            self._tfidf_idf[feat] = math.log((self._n_docs + 1.0) / (df + 1.0)) + 1.0

        for features in tfidf_docs:
            tf_counts = Counter(features)
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for feat, cnt in tf_counts.items():
                weight = (1.0 + math.log(cnt)) * self._tfidf_idf.get(feat, 1.0)
                vec[feat] = weight
                norm_sq += weight * weight
            norm = math.sqrt(norm_sq) or 1.0
            self._tfidf_vecs.append({k: v / norm for k, v in vec.items()})

    def expand_query_weights(self, query: str) -> tuple[list[str], dict[str, float]]:
        """Return base tokens and term weights (original/abbreviation=1.0, synonym=0.35)."""
        raw_tokens = _tokenize(query, stem=False)
        base_tokens = _tokenize(query, stem=True)
        weights: dict[str, float] = {}

        for tok in base_tokens:
            weights[tok] = max(weights.get(tok, 0.0), 1.0)

        for tok in raw_tokens:
            if tok in self.abbreviations:
                for exp_tok in _tokenize(self.abbreviations[tok], stem=True):
                    weights[exp_tok] = max(weights.get(exp_tok, 0.0), 0.9)
            for cand in (tok, _normalize_stem(tok)):
                if cand in _HR_SYNONYMS:
                    for syn in _HR_SYNONYMS[cand]:
                        for syn_tok in _tokenize(syn, stem=True):
                            weights[syn_tok] = max(weights.get(syn_tok, 0.0), 0.35)

        return base_tokens, weights

    def _score_bm25(self, q_weights: dict[str, float]) -> list[float]:
        scores = [0.0] * self._n_docs
        if not q_weights:
            return scores
        for i in range(self._n_docs):
            dl = self._doc_lens[i]
            tf_map = self._doc_tf[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
            s = 0.0
            for term, q_w in q_weights.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._bm25_idf.get(term, 0.0)
                s += q_w * idf * ((tf * (self.k1 + 1.0)) / (tf + denom_base))
            scores[i] = s
        return scores

    def _score_tfidf(self, base_tokens: list[str], q_weights: dict[str, float]) -> list[float]:
        scores = [0.0] * self._n_docs
        if not q_weights:
            return scores

        q_vec: dict[str, float] = {}
        norm_sq = 0.0

        for term, q_w in q_weights.items():
            idf = self._tfidf_idf.get(term)
            if idf is None:
                continue
            w = q_w * idf
            q_vec[term] = w
            norm_sq += w * w

        for bg in _bigrams(base_tokens):
            idf = self._tfidf_idf.get(bg)
            if idf is None:
                continue
            w = 1.0 * idf
            q_vec[bg] = q_vec.get(bg, 0.0) + w
            norm_sq += w * w

        if norm_sq == 0.0:
            return scores
        norm = math.sqrt(norm_sq)
        for feat in q_vec:
            q_vec[feat] /= norm

        for i, doc_vec in enumerate(self._tfidf_vecs):
            dot = 0.0
            for feat, qw in q_vec.items():
                dw = doc_vec.get(feat)
                if dw is not None:
                    dot += qw * dw
            scores[i] = dot
        return scores

    def _rank_rrf(self, bm25_scores: list[float], tfidf_scores: list[float]) -> list[float]:
        bm25_order = sorted(range(self._n_docs), key=lambda i: bm25_scores[i], reverse=True)
        tfidf_order = sorted(range(self._n_docs), key=lambda i: tfidf_scores[i], reverse=True)

        bm25_rank = [0] * self._n_docs
        tfidf_rank = [0] * self._n_docs
        for rank, idx in enumerate(bm25_order, start=1):
            bm25_rank[idx] = rank
        for rank, idx in enumerate(tfidf_order, start=1):
            tfidf_rank[idx] = rank

        rrf = [0.0] * self._n_docs
        for i in range(self._n_docs):
            if bm25_scores[i] > 0.0:
                rrf[i] += 1.0 / (self.rrf_k + bm25_rank[i])
            if tfidf_scores[i] > 0.0:
                rrf[i] += 1.0 / (self.rrf_k + tfidf_rank[i])
        return rrf

    @staticmethod
    def _split_clauses(query: str) -> list[str]:
        parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(query) if p.strip()]
        meaningful = [
            p for p in parts if len(_tokenize(p)) >= 2 and _QUESTION_CUE_RE.search(p)
        ]
        return meaningful if len(meaningful) >= 2 else []

    def search(self, query: str, top_k: int = 5) -> list[RetrievedSection]:
        """Return the top_k most relevant non-superseded sections using BM25 + TF-IDF + RRF."""
        if self._n_docs == 0 or not query or not query.strip():
            return []

        base_tokens, q_weights = self.expand_query_weights(query)
        bm25_scores = self._score_bm25(q_weights)
        tfidf_scores = self._score_tfidf(base_tokens, q_weights)

        if max(bm25_scores, default=0.0) <= 0.0 and max(tfidf_scores, default=0.0) <= 0.0:
            return []

        rrf_scores = self._rank_rrf(bm25_scores, tfidf_scores)

        clauses = self._split_clauses(query)
        first_part_top: int | None = None
        if clauses:
            for c_idx, clause in enumerate(clauses[:2]):
                c_base, c_weights = self.expand_query_weights(clause)
                c_bm25 = self._score_bm25(c_weights)
                c_tfidf = self._score_tfidf(c_base, c_weights)
                if max(c_bm25, default=0.0) <= 0.0 and max(c_tfidf, default=0.0) <= 0.0:
                    continue
                c_rrf = self._rank_rrf(c_bm25, c_tfidf)
                weight = 0.85 if c_idx == 0 else 0.70
                for i in range(self._n_docs):
                    rrf_scores[i] += weight * c_rrf[i]
                if c_idx == 0:
                    first_part_top = max(range(self._n_docs), key=lambda i: c_rrf[i])

        ranked_indices = [
            i
            for i in sorted(range(self._n_docs), key=lambda i: rrf_scores[i], reverse=True)
            if rrf_scores[i] > 0.0
        ][:top_k]

        if first_part_top is not None and rrf_scores[first_part_top] > 0.0:
            if first_part_top in ranked_indices:
                ranked_indices.remove(first_part_top)
                ranked_indices.insert(0, first_part_top)
            elif ranked_indices:
                ranked_indices = [first_part_top] + ranked_indices[:-1]

        return [
            RetrievedSection(
                chunk=self.sections[i],
                rrf_score=rrf_scores[i],
                bm25_score=bm25_scores[i],
                tfidf_score=tfidf_scores[i],
            )
            for i in ranked_indices
        ]
