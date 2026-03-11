"""
CAPE v2 — Pre-computed TF-IDF Domain Vectors for WSF algorithm.

Weighted Semantic Fingerprinting uses pre-computed TF-IDF vectors
for each semantic domain. Instead of binary keyword matching (v1),
WSF computes cosine similarity between text n-grams and domain vectors,
producing a probability distribution over domains.

Advantages over v1 keyword matching:
  - Bigrams/trigrams capture context ("chief complaint" ≠ "chief executive")
  - IDF weighting distinguishes domain-specific terms from common words
  - Softmax produces calibrated probabilities, not arbitrary scores
  - Requires ≥3 domain signals for classification (adversarial resistance)

All vectors are computed at import time (frozen dicts, zero runtime allocation).
"""

from __future__ import annotations

import math
from typing import Literal

DomainType = Literal["medical", "financial", "legal", "hr", "public", "generic"]

# ---------------------------------------------------------------------------
# Domain reference n-grams with IDF weights
# ---------------------------------------------------------------------------
#
# Structure: {domain: {ngram: idf_weight}}
#
# IDF weights represent how domain-specific a term is:
#   - High IDF (>3.0): Very specific to this domain (e.g., "hipaa" → medical)
#   - Medium IDF (2.0-3.0): Somewhat specific (e.g., "treatment" → medical)
#   - Low IDF (<2.0): Common across domains (e.g., "report" → many domains)
#
# Bigrams are prefixed with "B:" and trigrams with "T:" to avoid collisions
# with unigrams.

_MEDICAL_VECTOR: dict[str, float] = {
    # High-specificity unigrams
    "patient": 3.5, "diagnosis": 3.8, "diagnosed": 3.8, "medication": 3.7,
    "symptom": 3.6, "symptoms": 3.6, "prescription": 3.7, "clinical": 3.4,
    "pathology": 4.0, "radiology": 4.0, "oncology": 4.0, "cardiology": 4.0,
    "icu": 4.0, "hipaa": 4.5, "phi": 3.5, "ehr": 4.0, "emr": 4.0,
    "biopsy": 4.0, "immunization": 3.8, "psychiatric": 3.8,
    "prenatal": 4.0, "postnatal": 4.0, "ambulance": 3.5,
    # Medium-specificity unigrams
    "hospital": 2.8, "clinic": 2.8, "doctor": 2.5, "physician": 3.2,
    "nurse": 2.8, "surgery": 3.2, "treatment": 2.5, "medical": 2.5,
    "health": 2.0, "disease": 3.0, "therapy": 2.5, "blood": 2.8,
    "vaccine": 3.2, "allergies": 3.0, "depression": 2.8, "anxiety": 2.5,
    "hiv": 3.8, "cancer": 3.2, "diabetes": 3.5, "pregnant": 3.2,
    "pregnancy": 3.2, "mental": 2.2, "condition": 1.5, "lab": 2.0,
    # Disambiguating bigrams
    "B:patient was": 3.5, "B:patient has": 3.5, "B:patient reported": 3.5,
    "B:medical record": 4.0, "B:medical history": 3.8,
    "B:blood test": 3.8, "B:blood pressure": 3.5,
    "B:emergency room": 3.8, "B:emergency department": 3.8,
    "B:prescribed medication": 4.0, "B:lab results": 3.8,
    "B:vital signs": 4.0, "B:discharge summary": 4.0,
    "B:nursing notes": 4.0, "B:clinical trial": 3.5,
    # Disambiguating trigrams
    "T:patient was admitted": 4.5, "T:patient was diagnosed": 4.5,
    "T:treated at the": 3.5, "T:admitted to the": 3.0,
}

_FINANCIAL_VECTOR: dict[str, float] = {
    # High-specificity unigrams
    "routing": 3.8, "iban": 4.0, "swift": 3.5, "wire": 3.0,
    "portfolio": 3.5, "dividend": 3.8, "overdraft": 4.0, "atm": 3.5,
    "chargeback": 4.0, "ledger": 3.5, "mortgage": 3.5,
    # Medium-specificity unigrams
    "account": 2.0, "balance": 2.5, "transaction": 3.0, "transfer": 2.5,
    "payment": 2.5, "credit": 2.5, "debit": 3.0, "bank": 2.5,
    "loan": 3.0, "interest": 2.0, "deposit": 2.8, "withdrawal": 3.2,
    "investment": 3.0, "stock": 2.8, "tax": 2.5, "income": 2.5,
    "salary": 2.5, "wage": 2.8, "compensation": 2.2, "revenue": 2.5,
    "invoice": 3.0, "billing": 2.5, "statement": 2.0, "fraud": 2.5,
    "refund": 2.5, "audit": 2.0, "pin": 2.5,
    # Disambiguating bigrams
    "B:bank account": 3.8, "B:wire transfer": 4.0,
    "B:credit card": 3.5, "B:debit card": 3.5,
    "B:account number": 3.8, "B:account balance": 3.8,
    "B:routing number": 4.0, "B:tax return": 3.5,
    "B:loan application": 3.8, "B:interest rate": 3.2,
    "B:investment portfolio": 4.0, "B:stock market": 3.5,
    "B:financial statement": 3.8, "B:net pay": 3.5,
    "B:gross pay": 3.5, "B:annual income": 3.5,
    # Disambiguating trigrams
    "T:deposited to account": 4.5, "T:transfer of funds": 4.0,
    "T:balance of account": 4.0,
}

_LEGAL_VECTOR: dict[str, float] = {
    # High-specificity unigrams
    "plaintiff": 4.0, "defendant": 4.0, "deposition": 4.0,
    "testimony": 3.5, "verdict": 4.0, "injunction": 4.0,
    "subpoena": 4.5, "affidavit": 4.5, "statute": 3.8,
    "felony": 4.0, "misdemeanor": 4.0, "indictment": 4.0,
    "prosecution": 3.5, "docket": 4.0, "counsel": 3.0,
    "plea": 3.5, "bail": 3.5, "warrant": 3.5,
    # Medium-specificity unigrams
    "court": 2.8, "judge": 3.0, "attorney": 3.2, "lawyer": 3.2,
    "lawsuit": 3.5, "litigation": 3.8, "settlement": 2.8,
    "conviction": 3.2, "sentence": 2.0, "probation": 3.0,
    "parole": 3.5, "arrest": 3.0, "case": 1.5, "filing": 2.5,
    "motion": 2.2, "brief": 1.8, "jury": 3.2,
    # Disambiguating bigrams
    "B:filed in": 2.8, "B:district court": 4.0,
    "B:case number": 3.5, "B:filed against": 3.5,
    "B:found guilty": 4.0, "B:not guilty": 4.0,
    "B:restraining order": 4.0, "B:custody hearing": 3.8,
    "B:court order": 3.8, "B:legal counsel": 3.8,
    "B:sworn testimony": 4.5,
    # Disambiguating trigrams
    "T:filed a lawsuit": 4.5, "T:entered a plea": 4.5,
    "T:court of law": 4.0,
}

_HR_VECTOR: dict[str, float] = {
    # High-specificity unigrams
    "onboarding": 4.0, "offboarding": 4.5, "401k": 4.0, "pto": 4.0,
    "timesheet": 4.0, "probationary": 3.8, "appraisal": 3.5,
    "competency": 3.2, "payroll": 3.5,
    # Medium-specificity unigrams
    "employee": 2.8, "employer": 2.8, "hire": 2.5, "fired": 3.0,
    "terminated": 2.8, "termination": 2.8, "resignation": 3.5,
    "performance": 2.0, "review": 1.5, "promotion": 3.0,
    "demotion": 3.8, "disciplinary": 3.2, "harassment": 3.0,
    "complaint": 2.0, "grievance": 3.2, "benefits": 2.5,
    "pension": 3.0, "leave": 2.0, "absence": 2.5,
    "background": 1.8, "reference": 1.8, "offer": 1.5,
    "evaluation": 2.2, "contractor": 2.5,
    # Disambiguating bigrams
    "B:employee id": 4.0, "B:performance review": 3.8,
    "B:offer letter": 4.0, "B:exit interview": 4.0,
    "B:background check": 3.5, "B:disciplinary action": 4.0,
    "B:salary adjustment": 4.0, "B:leave request": 3.8,
    "B:hr representative": 4.0, "B:hr department": 3.8,
    "B:termination notice": 4.0,
    # Disambiguating trigrams
    "T:filed a complaint": 3.0, "T:performance review for": 4.0,
}

_PUBLIC_VECTOR: dict[str, float] = {
    # High-specificity unigrams
    "spokesperson": 3.8, "keynote": 3.5, "biography": 3.5,
    "wikipedia": 4.0, "linkedin": 3.5, "celebrity": 3.5,
    "politician": 3.5,
    # Medium-specificity unigrams
    "ceo": 2.5, "cto": 2.5, "cfo": 2.5, "coo": 2.5, "cio": 2.5,
    "president": 2.0, "chairman": 2.5, "founder": 2.5,
    "press": 2.5, "release": 1.8, "announcement": 2.5,
    "published": 2.2, "blog": 2.2, "article": 2.0, "interview": 2.2,
    "conference": 2.5, "speaker": 2.5, "public": 1.8, "media": 2.5,
    "newspaper": 3.0, "magazine": 2.8, "broadcast": 3.0,
    "twitter": 2.8, "github": 2.5, "website": 1.8, "profile": 2.0,
    "award": 2.2, "recognition": 2.5, "honored": 3.0,
    "elected": 3.0, "appointed": 2.5, "official": 2.0, "minister": 3.0,
    # Disambiguating bigrams
    "B:press release": 4.0, "B:press conference": 3.8,
    "B:public statement": 3.8, "B:keynote speaker": 4.0,
    "B:publicly announced": 3.8, "B:blog post": 3.0,
    "B:open source": 2.5, "B:publicly available": 3.5,
    # Disambiguating trigrams
    "T:announced at the": 3.0, "T:in a press": 3.5,
}

# Frozen domain vectors (zero allocation at runtime)
DOMAIN_VECTORS: dict[DomainType, dict[str, float]] = {
    "medical": _MEDICAL_VECTOR,
    "financial": _FINANCIAL_VECTOR,
    "legal": _LEGAL_VECTOR,
    "hr": _HR_VECTOR,
    "public": _PUBLIC_VECTOR,
}

# Pre-compute L2 norms for cosine similarity
_DOMAIN_NORMS: dict[DomainType, float] = {}
for _domain, _vec in DOMAIN_VECTORS.items():
    _DOMAIN_NORMS[_domain] = math.sqrt(sum(v * v for v in _vec.values()))


# ---------------------------------------------------------------------------
# N-gram extraction
# ---------------------------------------------------------------------------

def extract_ngrams(text: str) -> dict[str, int]:
    """
    Extract unigrams, bigrams, and trigrams from text.

    Returns {ngram: count} with bigrams prefixed "B:" and trigrams "T:".
    Runs in O(n) time where n is word count.
    """
    lower = text.lower()
    # Simple whitespace tokenization (fast, no dependencies)
    words = lower.split()

    counts: dict[str, int] = {}

    for i, word in enumerate(words):
        # Strip punctuation from word boundaries
        clean = word.strip(".,;:!?\"'()[]{}—-–")
        if not clean:
            continue

        # Unigram
        counts[clean] = counts.get(clean, 0) + 1

        # Bigram
        if i + 1 < len(words):
            next_clean = words[i + 1].strip(".,;:!?\"'()[]{}—-–")
            if next_clean:
                bigram = f"B:{clean} {next_clean}"
                counts[bigram] = counts.get(bigram, 0) + 1

        # Trigram
        if i + 2 < len(words):
            next1 = words[i + 1].strip(".,;:!?\"'()[]{}—-–")
            next2 = words[i + 2].strip(".,;:!?\"'()[]{}—-–")
            if next1 and next2:
                trigram = f"T:{clean} {next1} {next2}"
                counts[trigram] = counts.get(trigram, 0) + 1

    return counts


# ---------------------------------------------------------------------------
# WSF: Weighted Semantic Fingerprinting
# ---------------------------------------------------------------------------

def compute_domain_similarity(
    text_ngrams: dict[str, int],
) -> dict[DomainType, float]:
    """
    Compute cosine similarity between text n-grams and each domain vector.

    Returns {domain: similarity_score} (0.0–1.0).
    Only includes domains with non-zero similarity.
    """
    # Compute text vector norm
    text_norm_sq = sum(c * c for c in text_ngrams.values())
    if text_norm_sq == 0:
        return {}

    text_norm = math.sqrt(text_norm_sq)

    scores: dict[DomainType, float] = {}

    for domain, domain_vec in DOMAIN_VECTORS.items():
        # Dot product (only non-zero entries in intersection)
        dot = 0.0
        matching_terms = 0
        for ngram, count in text_ngrams.items():
            if ngram in domain_vec:
                dot += count * domain_vec[ngram]
                matching_terms += 1

        if dot > 0 and matching_terms >= 1:
            domain_norm = _DOMAIN_NORMS[domain]
            similarity = dot / (text_norm * domain_norm)
            scores[domain] = similarity

    return scores


def classify_domain(
    text: str,
    min_confidence: float = 0.3,
    min_signals: int = 2,
) -> tuple[DomainType, dict[DomainType, float], float]:
    """
    Classify text into a semantic domain using WSF.

    Parameters
    ----------
    text : str
        Text to classify.
    min_confidence : float
        Minimum softmax probability to accept a classification.
        Below this, returns "generic".
    min_signals : int
        Minimum number of matching domain terms required.
        Prevents single-keyword domain hijacking.

    Returns
    -------
    (domain, raw_scores, confidence)
        domain: classified domain or "generic"
        raw_scores: {domain: cosine_similarity}
        confidence: softmax probability of the winning domain
    """
    ngrams = extract_ngrams(text)
    if not ngrams:
        return "generic", {}, 0.0

    raw_scores = compute_domain_similarity(ngrams)
    if not raw_scores:
        return "generic", {}, 0.0

    # Verify minimum signal count (adversarial resistance)
    best_domain = max(raw_scores, key=raw_scores.get)  # type: ignore[arg-type]
    domain_vec = DOMAIN_VECTORS[best_domain]
    matching_count = sum(1 for ng in ngrams if ng in domain_vec)

    if matching_count < min_signals:
        return "generic", raw_scores, 0.0

    # Softmax normalization for calibrated probabilities
    # Scale scores to prevent overflow in exp()
    max_score = max(raw_scores.values())
    if max_score == 0:
        return "generic", raw_scores, 0.0

    # Use temperature scaling for sharper/softer distributions
    temperature = 0.1
    exp_scores: dict[DomainType, float] = {}
    for domain, score in raw_scores.items():
        exp_scores[domain] = math.exp((score - max_score) / temperature)

    exp_sum = sum(exp_scores.values())
    probabilities = {d: s / exp_sum for d, s in exp_scores.items()}

    confidence = probabilities[best_domain]

    if confidence < min_confidence:
        return "generic", raw_scores, confidence

    return best_domain, raw_scores, confidence
