"""Tests for the Task-Aware PII Action Analyzer."""

from __future__ import annotations

import pytest

from src.pipeline.task_analyzer import TaskAnalyzer, TaskAnalysis


class TestTaskAnalyzer:
    """Test task intent detection and PII action decisions."""

    def setup_method(self) -> None:
        self.analyzer = TaskAnalyzer()

    # ------------------------------------------------------------------
    # Strip tasks
    # ------------------------------------------------------------------

    def test_summarize_returns_strip(self) -> None:
        text = "Summarize the patient records for Dr. Smith."
        result = self.analyzer.analyze(text, ["PERSON"])
        assert result.pii_action == "strip"
        assert result.task_type == "summarize"

    def test_translate_returns_strip(self) -> None:
        text = "Translate this to Spanish: John is 45 years old."
        result = self.analyzer.analyze(text, ["PERSON", "AGE"])
        assert result.pii_action == "strip"
        assert result.task_type == "translate"

    def test_analyze_returns_strip(self) -> None:
        text = "Analyze the sentiment of this customer feedback."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "strip"
        assert result.task_type == "analyze"

    def test_code_review_returns_strip(self) -> None:
        text = "Review this code for bugs and performance issues."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "strip"
        assert result.task_type == "code_review"

    def test_explain_returns_strip(self) -> None:
        text = "Explain what this error message means."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "strip"
        assert result.task_type == "explain"

    def test_tldr_returns_strip(self) -> None:
        text = "TL;DR of the quarterly report."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "strip"

    # ------------------------------------------------------------------
    # Mask tasks
    # ------------------------------------------------------------------

    def test_write_letter_returns_mask(self) -> None:
        text = "Write a recommendation letter for John Smith."
        result = self.analyzer.analyze(text, ["PERSON"])
        assert result.pii_action == "mask"
        assert result.task_type == "generate"

    def test_draft_email_returns_mask(self) -> None:
        text = "Draft an email to Jane Doe about the project update."
        result = self.analyzer.analyze(text, ["PERSON"])
        assert result.pii_action == "mask"
        assert result.task_type == "generate"

    def test_extract_returns_mask(self) -> None:
        text = "Extract all names and addresses from this document."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "mask"
        assert result.task_type == "extract"

    def test_rewrite_returns_mask(self) -> None:
        text = "Rewrite this paragraph to be more professional."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "mask"
        assert result.task_type == "rewrite"

    def test_fill_form_returns_mask(self) -> None:
        text = "Fill in the form with the employee data."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "mask"

    # ------------------------------------------------------------------
    # Block tasks
    # ------------------------------------------------------------------

    def test_credentials_category_blocks(self) -> None:
        text = "My api_key = sk-12345678abcdefgh and password = secret123."
        result = self.analyzer.analyze(text, ["API_KEY"])
        assert result.pii_action == "block"
        assert result.task_type == "credentials_detected"

    def test_database_connection_blocks(self) -> None:
        text = "Check this: postgres://admin:pass@db.example.com/prod"
        result = self.analyzer.analyze(text, ["DATABASE_CONNECTION"])
        assert result.pii_action == "block"

    # ------------------------------------------------------------------
    # Default behavior
    # ------------------------------------------------------------------

    def test_ambiguous_with_pii_defaults_to_mask(self) -> None:
        """When task is unclear but PII is present, default to mask."""
        text = "John Smith lives at 123 Main St."
        result = self.analyzer.analyze(text, ["PERSON", "ADDRESS"])
        assert result.pii_action == "mask"
        assert result.task_type == "general"

    def test_no_pii_no_task_returns_strip(self) -> None:
        text = "The weather is nice today."
        result = self.analyzer.analyze(text)
        assert result.pii_action == "strip"

    def test_empty_input(self) -> None:
        result = self.analyzer.analyze("")
        assert result.pii_action == "strip"
        assert result.confidence == 0.0

    # ------------------------------------------------------------------
    # Confidence scoring
    # ------------------------------------------------------------------

    def test_confidence_increases_with_matches(self) -> None:
        """More matching keywords should increase confidence."""
        weak = self.analyzer.analyze("Summarize this.")
        strong = self.analyzer.analyze(
            "Give a summary of the key points. Provide an overview and brief recap."
        )
        assert strong.confidence >= weak.confidence

    def test_credentials_high_confidence(self) -> None:
        result = self.analyzer.analyze("password = s3cret", ["API_KEY"])
        assert result.confidence >= 0.9

    # ------------------------------------------------------------------
    # Data categories included
    # ------------------------------------------------------------------

    def test_data_categories_from_classifier(self) -> None:
        text = "Patient John Smith, SSN 123-45-6789, diagnosed with diabetes."
        result = self.analyzer.analyze(text, ["PERSON", "US_SSN"])
        assert isinstance(result.data_categories, list)

    # ------------------------------------------------------------------
    # TaskAnalysis dataclass
    # ------------------------------------------------------------------

    def test_task_analysis_fields(self) -> None:
        ta = TaskAnalysis(
            task_type="summarize",
            pii_action="strip",
            reason="Test reason",
            confidence=0.85,
            data_categories=["medical_data"],
        )
        assert ta.task_type == "summarize"
        assert ta.pii_action == "strip"
        assert ta.reason == "Test reason"
        assert ta.confidence == 0.85
        assert ta.data_categories == ["medical_data"]
