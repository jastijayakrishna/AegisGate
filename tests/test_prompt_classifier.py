"""Tests for the PromptClassifier pipeline component."""

from __future__ import annotations

import pytest

from src.pipeline.prompt_classifier import PromptClassifier


@pytest.fixture
def classifier() -> PromptClassifier:
    """Return a PromptClassifier with all categories enabled."""
    return PromptClassifier()


# -----------------------------------------------------------------------
# Empty / whitespace input
# -----------------------------------------------------------------------

class TestEmptyInput:
    def test_empty_string_returns_general(self, classifier: PromptClassifier) -> None:
        result = classifier.classify("")
        assert result.primary_category == "general"
        assert result.risk_score == 0.0
        assert result.metadata.get("empty_input") is True

    def test_none_like_whitespace_returns_general(self, classifier: PromptClassifier) -> None:
        result = classifier.classify("   \t\n  ")
        assert result.primary_category == "general"
        assert result.risk_score == 0.0


# -----------------------------------------------------------------------
# Source code classification
# -----------------------------------------------------------------------

class TestSourceCodeClassification:
    def test_python_code_classified_as_source_code(self, classifier: PromptClassifier) -> None:
        code = (
            "import os\n"
            "from pathlib import Path\n\n"
            "class FileManager:\n"
            "    def __init__(self, root):\n"
            "        self.root = Path(root)\n\n"
            "    def list_files(self):\n"
            "        return list(self.root.iterdir())\n"
        )
        result = classifier.classify(code)
        categories = [c.category for c in result.categories]
        assert "source_code" in categories

    def test_source_code_has_matched_indicators(self, classifier: PromptClassifier) -> None:
        code = "def hello():\n    import sys\n    class Foo:\n        pass\n"
        result = classifier.classify(code)
        source_match = next(
            (c for c in result.categories if c.category == "source_code"), None
        )
        assert source_match is not None
        assert source_match.indicator_count >= 3


# -----------------------------------------------------------------------
# Financial data classification
# -----------------------------------------------------------------------

class TestFinancialDataClassification:
    def test_financial_text_classified(self, classifier: PromptClassifier) -> None:
        text = (
            "The company reported revenue of $1,000,000 in Q3 2024 "
            "with strong earnings growth across all divisions."
        )
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "financial_data" in categories

    def test_financial_risk_score(self, classifier: PromptClassifier) -> None:
        text = (
            "Our Q3 2024 revenue reached $1,000,000 and profit margins improved."
        )
        result = classifier.classify(text)
        assert result.risk_score > 0.0


# -----------------------------------------------------------------------
# Customer data classification
# -----------------------------------------------------------------------

class TestCustomerDataClassification:
    def test_customer_data_classified(self, classifier: PromptClassifier) -> None:
        text = (
            "We need to analyze our customer CRM data to understand churn "
            "patterns and improve retention across the subscriber base."
        )
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "customer_data" in categories


# -----------------------------------------------------------------------
# Medical data classification
# -----------------------------------------------------------------------

class TestMedicalDataClassification:
    def test_medical_data_classified(self, classifier: PromptClassifier) -> None:
        text = (
            "The patient was given a diagnosis and the treatment plan "
            "must comply with HIPAA regulations for protected health information."
        )
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "medical_data" in categories


# -----------------------------------------------------------------------
# Credentials classification
# -----------------------------------------------------------------------

class TestCredentialsClassification:
    def test_password_triggers_credentials(self, classifier: PromptClassifier) -> None:
        text = "Please reset my password for the admin portal"
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "credentials" in categories

    def test_api_key_triggers_credentials(self, classifier: PromptClassifier) -> None:
        text = "Here is my api key for the service"
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "credentials" in categories

    def test_single_indicator_sufficient(self, classifier: PromptClassifier) -> None:
        """Credentials category has min_indicators=1, so any single match triggers it."""
        text = "The user forgot their password and needs a reset link sent out immediately."
        result = classifier.classify(text)
        cred_match = next(
            (c for c in result.categories if c.category == "credentials"), None
        )
        assert cred_match is not None
        assert cred_match.indicator_count >= 1


# -----------------------------------------------------------------------
# Internal documents classification
# -----------------------------------------------------------------------

class TestInternalDocumentsClassification:
    def test_internal_docs_classified(self, classifier: PromptClassifier) -> None:
        text = (
            "This document is CONFIDENTIAL and proprietary. "
            "It contains the company roadmap and strategy document for next year."
        )
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "internal_documents" in categories


# -----------------------------------------------------------------------
# Legal data classification
# -----------------------------------------------------------------------

class TestLegalDataClassification:
    def test_legal_data_classified(self, classifier: PromptClassifier) -> None:
        text = (
            "The contract includes a liability clause and the plaintiff "
            "filed a motion. The attorney reviewed the settlement terms."
        )
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "legal_data" in categories


# -----------------------------------------------------------------------
# HR data classification
# -----------------------------------------------------------------------

class TestHRDataClassification:
    def test_hr_data_classified(self, classifier: PromptClassifier) -> None:
        text = (
            "The employee salary review is complete and the performance review "
            "results have been shared with the hiring team."
        )
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "hr_data" in categories


# -----------------------------------------------------------------------
# Multiple categories
# -----------------------------------------------------------------------

class TestMultipleCategories:
    def test_code_with_credentials(self, classifier: PromptClassifier) -> None:
        text = (
            "import os\n"
            "def connect():\n"
            "    api_key = 'sk-abc123def456ghi789jkl012mno345pqr678stu901'\n"
            "    return api_key\n"
        )
        result = classifier.classify(text)
        categories = [c.category for c in result.categories]
        assert "credentials" in categories
        # source_code requires 3 indicators; the snippet may or may not
        # reach the threshold but credentials must always appear.
        assert len(result.categories) >= 1


# -----------------------------------------------------------------------
# Short text confidence reduction
# -----------------------------------------------------------------------

class TestShortTextConfidenceReduction:
    def test_short_text_reduces_confidence(self, classifier: PromptClassifier) -> None:
        """Text with < 10 words should have 50% confidence reduction."""
        short_text = "password reset"
        result = classifier.classify(short_text)
        cred_match = next(
            (c for c in result.categories if c.category == "credentials"), None
        )
        assert cred_match is not None
        # With short text penalty, confidence should be <= 0.5 of the base
        assert cred_match.confidence <= 0.5
        assert result.metadata.get("short_text") is True


# -----------------------------------------------------------------------
# PII integration boost
# -----------------------------------------------------------------------

class TestPIIIntegrationBoost:
    def test_credit_card_boosts_financial(self, classifier: PromptClassifier) -> None:
        """CREDIT_CARD PII type should boost financial_data confidence."""
        text = (
            "The transaction for revenue processing was flagged in the quarterly report."
        )
        result_without = classifier.classify(text)
        result_with = classifier.classify(text, pii_types_found=["CREDIT_CARD"])

        fin_without = next(
            (c for c in result_without.categories if c.category == "financial_data"), None
        )
        fin_with = next(
            (c for c in result_with.categories if c.category == "financial_data"), None
        )
        # With PII boost the financial category should appear or have higher confidence
        assert fin_with is not None
        if fin_without is not None:
            assert fin_with.confidence >= fin_without.confidence


# -----------------------------------------------------------------------
# PII auto-classify
# -----------------------------------------------------------------------

class TestPIIAutoClassify:
    def test_github_token_auto_classifies_credentials(self, classifier: PromptClassifier) -> None:
        """GITHUB_TOKEN should auto-classify credentials even without keyword hits."""
        text = "Here is a random block of text with no security keywords at all."
        result = classifier.classify(text, pii_types_found=["GITHUB_TOKEN"])
        categories = [c.category for c in result.categories]
        assert "credentials" in categories
        cred_match = next(c for c in result.categories if c.category == "credentials")
        assert "pii:auto_classify" in cred_match.matched_indicators


# -----------------------------------------------------------------------
# Non-English text
# -----------------------------------------------------------------------

class TestNonEnglishText:
    def test_non_english_gets_language_uncertain(self, classifier: PromptClassifier) -> None:
        text = "这是一段中文测试文本，用于验证非英语内容的分类行为和元数据标记功能。"
        result = classifier.classify(text)
        assert result.metadata.get("language_uncertain") is True
