"""
Task-Aware PII Action Analyzer.

Classifies prompt task intent and determines the appropriate PII action:
- **strip**: Remove PII entirely (AI doesn't need identity)
- **mask**: Replace with realistic fakes (AI needs placeholders)
- **block**: Reject the request (credentials/secrets detected)

Uses keyword-based task intent detection combined with the existing
PromptClassifier data categories to make action decisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.pipeline.prompt_classifier import PromptClassifier


# ---------------------------------------------------------------------------
# Task intent definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _TaskIntent:
    """Definition of a task type with its PII action."""
    name: str
    keywords: tuple[str, ...]
    patterns: tuple[re.Pattern[str], ...]
    pii_action: str  # "strip", "mask", "block"
    reason: str


_TASK_INTENTS: tuple[_TaskIntent, ...] = (
    # --- Block: credentials/secrets detected ---
    _TaskIntent(
        name="credentials_detected",
        keywords=(),  # Detected via data category, not keywords
        patterns=(),
        pii_action="block",
        reason="Credentials or secrets detected. Cannot forward to external AI.",
    ),

    # --- Strip: AI doesn't need identity ---
    _TaskIntent(
        name="summarize",
        keywords=(
            "summarize", "summary", "summarise", "tldr", "tl;dr",
            "key points", "main points", "brief", "overview",
            "condense", "recap", "digest",
        ),
        patterns=(
            re.compile(r"(?i)\b(?:give|provide|write|create)\s+(?:a\s+)?(?:summary|overview|brief)\b"),
            re.compile(r"(?i)\bsummar(?:ize|ise|y)\b"),
        ),
        pii_action="strip",
        reason="Summarization does not require personal identifiers.",
    ),
    _TaskIntent(
        name="translate",
        keywords=(
            "translate", "translation", "convert to", "in spanish",
            "in french", "in german", "in chinese", "in japanese",
            "in portuguese", "in italian", "in korean", "in arabic",
            "in hindi", "in russian",
        ),
        patterns=(
            re.compile(r"(?i)\btranslat(?:e|ion)\b"),
            re.compile(r"(?i)\b(?:convert|change)\s+(?:this\s+)?(?:to|into)\s+\w+\b"),
        ),
        pii_action="strip",
        reason="Translation preserves meaning without needing real identities.",
    ),
    _TaskIntent(
        name="analyze",
        keywords=(
            "analyze", "analyse", "analysis", "evaluate", "assess",
            "review the data", "examine", "investigate", "audit",
            "sentiment", "classify", "categorize",
        ),
        patterns=(
            re.compile(r"(?i)\banalyz(?:e|is)\b"),
            re.compile(r"(?i)\bsentiment\s+analysis\b"),
            re.compile(r"(?i)\b(?:evaluate|assess)\s+(?:the|this)\b"),
        ),
        pii_action="strip",
        reason="Data analysis works on patterns, not individual identities.",
    ),
    _TaskIntent(
        name="code_review",
        keywords=(
            "code review", "review this code", "debug", "fix this code",
            "refactor", "optimize this", "find the bug",
            "what does this code", "explain this code",
        ),
        patterns=(
            re.compile(r"(?i)\b(?:review|debug|fix|refactor|optimize)\s+(?:this\s+)?code\b"),
            re.compile(r"(?i)\bcode\s+review\b"),
        ),
        pii_action="strip",
        reason="Code review does not require personal identifiers.",
    ),
    _TaskIntent(
        name="explain",
        keywords=(
            "explain", "what is", "what are", "how does", "how do",
            "tell me about", "describe", "clarify", "define",
        ),
        patterns=(
            re.compile(r"(?i)\b(?:explain|describe|clarify)\s+(?:this|the|what|how)\b"),
            re.compile(r"(?i)\bwhat\s+(?:is|are|does)\b"),
        ),
        pii_action="strip",
        reason="Explanations and definitions do not require personal identifiers.",
    ),

    # --- Mask: AI needs entity placeholders ---
    _TaskIntent(
        name="generate",
        keywords=(
            "write a letter", "draft a letter", "compose",
            "write an email", "draft an email", "write a message",
            "create a document", "generate a report",
            "write a recommendation", "draft a response",
            "write a reply",
        ),
        patterns=(
            re.compile(r"(?i)\b(?:write|draft|compose)\s+(?:a\s+)?(?:letter|email|message|document|report|recommendation|response|reply)\b"),
            re.compile(r"(?i)\b(?:generate|create)\s+(?:a\s+)?(?:letter|email|document|report)\b"),
        ),
        pii_action="mask",
        reason="Document generation needs entity placeholders to maintain structure.",
    ),
    _TaskIntent(
        name="extract",
        keywords=(
            "extract", "pull out", "find all", "list all",
            "parse", "get the", "identify the",
        ),
        patterns=(
            re.compile(r"(?i)\b(?:extract|parse|pull\s+out)\s+(?:the\s+)?(?:data|information|details|names|entities)\b"),
            re.compile(r"(?i)\b(?:find|list|identify)\s+all\b"),
        ),
        pii_action="mask",
        reason="Data extraction needs placeholder entities to show structure.",
    ),
    _TaskIntent(
        name="fill_form",
        keywords=(
            "fill", "complete the form", "fill in", "populate",
            "fill out", "form data",
        ),
        patterns=(
            re.compile(r"(?i)\b(?:fill|complete|populate)\s+(?:in\s+|out\s+)?(?:the\s+)?(?:form|template|fields)\b"),
        ),
        pii_action="mask",
        reason="Form filling requires placeholder values to demonstrate structure.",
    ),
    _TaskIntent(
        name="rewrite",
        keywords=(
            "rewrite", "rephrase", "paraphrase", "improve the writing",
            "make it more professional", "edit this",
        ),
        patterns=(
            re.compile(r"(?i)\b(?:rewrite|rephrase|paraphrase)\b"),
            re.compile(r"(?i)\bmake\s+(?:it|this)\s+more\s+\w+\b"),
        ),
        pii_action="mask",
        reason="Rewriting needs placeholder entities to preserve document structure.",
    ),
)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class TaskAnalysis:
    """Result of task-aware analysis."""
    task_type: str
    pii_action: str  # "strip", "mask", "block"
    reason: str
    confidence: float
    data_categories: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Task Analyzer
# ---------------------------------------------------------------------------

class TaskAnalyzer:
    """
    Analyzes prompt task intent and determines PII action.

    Combines task intent detection with existing PromptClassifier
    data categories to make informed decisions about how to handle PII.
    """

    def __init__(self) -> None:
        self._classifier = PromptClassifier()

    def analyze(self, text: str, pii_types: list[str] | None = None) -> TaskAnalysis:
        """
        Analyze prompt and determine task type + PII action.

        Parameters
        ----------
        text : str
            The prompt text to analyze.
        pii_types : list[str] | None
            PII entity types detected (e.g., ["PERSON", "US_SSN"]).

        Returns
        -------
        TaskAnalysis with task_type, pii_action, reason, confidence.
        """
        if not text or not text.strip():
            return TaskAnalysis(
                task_type="unknown",
                pii_action="strip",
                reason="Empty input.",
                confidence=0.0,
            )

        pii_types = pii_types or []

        # Step 1: Classify data category using existing PromptClassifier
        class_result = self._classifier.classify(text, pii_types)
        data_categories = [m.category for m in class_result.categories]

        # Step 2: Check for credentials/secrets (always block)
        if "credentials" in data_categories:
            return TaskAnalysis(
                task_type="credentials_detected",
                pii_action="block",
                reason="Credentials or secrets detected. Cannot forward to external AI.",
                confidence=0.95,
                data_categories=data_categories,
            )

        credential_pii = {"API_KEY", "DATABASE_CONNECTION", "PRIVATE_KEY", "GITHUB_TOKEN", "AWS_KEY"}
        if credential_pii.intersection(pii_types):
            return TaskAnalysis(
                task_type="credentials_detected",
                pii_action="block",
                reason="Credentials or secrets detected in PII. Cannot forward to external AI.",
                confidence=0.95,
                data_categories=data_categories,
            )

        # Step 3: Detect task intent from keywords and patterns
        text_lower = text.lower()
        best_match: _TaskIntent | None = None
        best_score = 0
        best_confidence = 0.0

        for intent in _TASK_INTENTS:
            if intent.name == "credentials_detected":
                continue  # Already handled above

            score = 0
            # Keyword matching
            for kw in intent.keywords:
                if kw in text_lower:
                    score += 1

            # Pattern matching
            for pat in intent.patterns:
                if pat.search(text):
                    score += 2  # Patterns are higher confidence

            if score > best_score:
                best_score = score
                best_match = intent
                # Confidence based on number of matches
                best_confidence = min(0.95, 0.5 + 0.1 * score)

        # Step 4: Determine action
        if best_match and best_score >= 1:
            return TaskAnalysis(
                task_type=best_match.name,
                pii_action=best_match.pii_action,
                reason=best_match.reason,
                confidence=best_confidence,
                data_categories=data_categories,
            )

        # Default: if PII detected but no clear task, default to mask
        if pii_types:
            return TaskAnalysis(
                task_type="general",
                pii_action="mask",
                reason="PII detected but task intent unclear. Using semantic replacement for safety.",
                confidence=0.5,
                data_categories=data_categories,
            )

        # No PII, no clear task
        return TaskAnalysis(
            task_type="general",
            pii_action="strip",
            reason="No sensitive data detected. Passing through.",
            confidence=0.5,
            data_categories=data_categories,
        )
