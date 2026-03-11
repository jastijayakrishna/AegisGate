"""Tests for the regex-based PII fallback detector."""

from __future__ import annotations

import pytest

from src.pipeline.pii_fallback import PIIFallbackDetector


class TestPIIFallbackDetector:
    """Test lightweight regex PII detection."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    # ------------------------------------------------------------------
    # SSN detection
    # ------------------------------------------------------------------

    def test_detects_ssn(self) -> None:
        text = "His SSN is 123-45-6789."
        entities = self.detector.detect(text)
        ssn = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ssn) == 1
        assert ssn[0]["redacted_text"] == "123-45-6789"

    def test_detects_multiple_ssns(self) -> None:
        text = "SSN: 123-45-6789 and 987-65-4321."
        entities = self.detector.detect(text)
        ssn = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ssn) == 2

    # ------------------------------------------------------------------
    # Canadian SIN / Context-triggered ID detection
    # ------------------------------------------------------------------

    def test_detects_canadian_sin_with_spaces(self) -> None:
        text = "My SIN is 789 456 999."
        entities = self.detector.detect(text)
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1
        values = [e["redacted_text"] for e in ids]
        assert any("789" in v for v in values)

    def test_detects_sin_number_context(self) -> None:
        """'sin number is 789456999' should detect the number via context."""
        text = "my sin number is 789456999"
        entities = self.detector.detect(text)
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1
        assert any("789456999" in e["redacted_text"] for e in ids)

    def test_detects_social_insurance_number(self) -> None:
        text = "Social insurance number: 123-456-789"
        entities = self.detector.detect(text)
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    def test_detects_account_number_context(self) -> None:
        text = "My account number is ACC-2024-8876."
        entities = self.detector.detect(text)
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1
        assert any("ACC-2024-8876" in e["redacted_text"] for e in ids)

    def test_detects_patient_id_context(self) -> None:
        text = "Patient ID: PT-20240315-001"
        entities = self.detector.detect(text)
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    def test_detects_employee_id_context(self) -> None:
        text = "Employee ID number EMP-4521."
        entities = self.detector.detect(text)
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    # ------------------------------------------------------------------
    # Email detection
    # ------------------------------------------------------------------

    def test_detects_email(self) -> None:
        text = "Contact john.smith@example.com for details."
        entities = self.detector.detect(text)
        emails = [e for e in entities if e["entity_type"] == "EMAIL_ADDRESS"]
        assert len(emails) == 1
        assert emails[0]["redacted_text"] == "john.smith@example.com"

    # ------------------------------------------------------------------
    # Phone detection
    # ------------------------------------------------------------------

    def test_detects_phone(self) -> None:
        text = "Call 555-123-4567 for info."
        entities = self.detector.detect(text)
        phones = [e for e in entities if e["entity_type"] == "PHONE_NUMBER"]
        assert len(phones) == 1

    def test_detects_phone_with_parens(self) -> None:
        text = "Call (555) 123-4567 for info."
        entities = self.detector.detect(text)
        phones = [e for e in entities if e["entity_type"] == "PHONE_NUMBER"]
        assert len(phones) == 1

    # ------------------------------------------------------------------
    # Credit card detection
    # ------------------------------------------------------------------

    def test_detects_credit_card(self) -> None:
        text = "Card: 4111-1111-1111-1111."
        entities = self.detector.detect(text)
        cards = [e for e in entities if e["entity_type"] == "CREDIT_CARD"]
        assert len(cards) == 1

    # ------------------------------------------------------------------
    # IP address detection
    # ------------------------------------------------------------------

    def test_detects_ip_address(self) -> None:
        text = "Server at 192.168.1.100 is down."
        entities = self.detector.detect(text)
        ips = [e for e in entities if e["entity_type"] == "IP_ADDRESS"]
        assert len(ips) == 1
        assert ips[0]["redacted_text"] == "192.168.1.100"

    # ------------------------------------------------------------------
    # Date detection
    # ------------------------------------------------------------------

    def test_detects_date_slash(self) -> None:
        text = "Born on 03/15/2024 in New York."
        entities = self.detector.detect(text)
        dates = [e for e in entities if e["entity_type"] == "DATE_TIME"]
        assert len(dates) == 1

    def test_detects_date_iso(self) -> None:
        text = "Date: 2024-03-15."
        entities = self.detector.detect(text)
        dates = [e for e in entities if e["entity_type"] == "DATE_TIME"]
        assert len(dates) == 1

    # ------------------------------------------------------------------
    # Name detection
    # ------------------------------------------------------------------

    def test_detects_person_name(self) -> None:
        text = "Patient John Smith was admitted."
        entities = self.detector.detect(text)
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) >= 1
        values = [p["redacted_text"] for p in persons]
        assert any("John Smith" in v for v in values)

    def test_name_after_title_prefix(self) -> None:
        text = "Dr. Sarah Johnson prescribed medication."
        entities = self.detector.detect(text)
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) >= 1
        values = [p["redacted_text"] for p in persons]
        assert any("Sarah Johnson" in v for v in values)

    def test_common_words_not_flagged_as_names(self) -> None:
        """Words like 'Senior Engineer' should not be flagged as names."""
        text = "The review process was completed today."
        entities = self.detector.detect(text)
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) == 0

    # ------------------------------------------------------------------
    # API key / credential detection
    # ------------------------------------------------------------------

    def test_detects_api_key(self) -> None:
        text = "api_key = sk-proj-abc123def456ghi789"
        entities = self.detector.detect(text)
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) >= 1

    def test_detects_password(self) -> None:
        text = "password=MyS3curePassword123"
        entities = self.detector.detect(text)
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) >= 1

    def test_detects_database_connection(self) -> None:
        text = "db = postgres://admin:pass@localhost:5432/mydb"
        entities = self.detector.detect(text)
        dbs = [e for e in entities if e["entity_type"] == "DATABASE_CONNECTION"]
        assert len(dbs) == 1

    # ------------------------------------------------------------------
    # Age detection
    # ------------------------------------------------------------------

    def test_detects_age_year_old(self) -> None:
        text = "A 45-year-old patient was admitted."
        entities = self.detector.detect(text)
        ages = [e for e in entities if e["entity_type"] == "AGE"]
        assert len(ages) == 1

    def test_detects_age_prefix(self) -> None:
        text = "The patient is age 67."
        entities = self.detector.detect(text)
        ages = [e for e in entities if e["entity_type"] == "AGE"]
        assert len(ages) == 1

    # ------------------------------------------------------------------
    # Empty / no PII
    # ------------------------------------------------------------------

    def test_empty_text(self) -> None:
        assert self.detector.detect("") == []
        assert self.detector.detect("   ") == []

    def test_no_pii(self) -> None:
        text = "The weather is nice today."
        entities = self.detector.detect(text)
        assert len(entities) == 0

    # ------------------------------------------------------------------
    # Multiple PII types combined
    # ------------------------------------------------------------------

    def test_detects_multiple_types(self) -> None:
        text = (
            "Patient John Smith, SSN 123-45-6789, "
            "email john@example.com, phone 555-123-4567."
        )
        entities = self.detector.detect(text)
        types = {e["entity_type"] for e in entities}
        assert "US_SSN" in types
        assert "EMAIL_ADDRESS" in types
        assert "PHONE_NUMBER" in types

    def test_entities_sorted_by_start(self) -> None:
        text = "Email: a@b.com, SSN: 123-45-6789."
        entities = self.detector.detect(text)
        starts = [e["start"] for e in entities]
        assert starts == sorted(starts)

    def test_no_overlapping_entities(self) -> None:
        """Entities should not overlap."""
        text = "Contact 555-123-4567 or john@example.com."
        entities = self.detector.detect(text)
        for i in range(len(entities) - 1):
            assert entities[i]["end"] <= entities[i + 1]["start"]


class TestPhoneEdgeCases:
    """Phone number edge cases found in production audit."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_phone_with_dots(self) -> None:
        entities = self.detector.detect("Phone: 555.123.4567")
        phones = [e for e in entities if e["entity_type"] == "PHONE_NUMBER"]
        assert len(phones) == 1

    def test_phone_no_separators(self) -> None:
        entities = self.detector.detect("Phone: 5551234567")
        phones = [e for e in entities if e["entity_type"] == "PHONE_NUMBER"]
        assert len(phones) == 1

    def test_phone_plus_one(self) -> None:
        entities = self.detector.detect("Call +1-555-123-4567")
        phones = [e for e in entities if e["entity_type"] == "PHONE_NUMBER"]
        assert len(phones) == 1

    def test_phone_country_code_parens(self) -> None:
        entities = self.detector.detect("+1 (555) 123-4567")
        phones = [e for e in entities if e["entity_type"] == "PHONE_NUMBER"]
        assert len(phones) == 1

    def test_seven_digits_not_phone(self) -> None:
        entities = self.detector.detect("Call 123-4567")
        phones = [e for e in entities if e["entity_type"] == "PHONE_NUMBER"]
        assert len(phones) == 0


class TestCreditCardEdgeCases:
    """Credit card detection edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_cc_no_separators(self) -> None:
        entities = self.detector.detect("Card: 4111111111111111")
        cards = [e for e in entities if e["entity_type"] == "CREDIT_CARD"]
        assert len(cards) == 1

    def test_cc_spaces(self) -> None:
        entities = self.detector.detect("Card: 4111 1111 1111 1111")
        cards = [e for e in entities if e["entity_type"] == "CREDIT_CARD"]
        assert len(cards) == 1

    def test_cc_mastercard(self) -> None:
        entities = self.detector.detect("Card: 5500-0000-0000-0004")
        cards = [e for e in entities if e["entity_type"] == "CREDIT_CARD"]
        assert len(cards) == 1

    def test_eight_digits_not_cc(self) -> None:
        entities = self.detector.detect("Number: 1234-5678")
        cards = [e for e in entities if e["entity_type"] == "CREDIT_CARD"]
        assert len(cards) == 0


class TestDateEdgeCases:
    """Date detection edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_date_month_name_full(self) -> None:
        entities = self.detector.detect("Born on March 15, 2024")
        dates = [e for e in entities if e["entity_type"] == "DATE_TIME"]
        assert len(dates) == 1

    def test_date_dd_month_yyyy(self) -> None:
        """European format: 15 March 2024."""
        entities = self.detector.detect("Born on 15 March 2024")
        dates = [e for e in entities if e["entity_type"] == "DATE_TIME"]
        assert len(dates) == 1

    def test_date_european_dots(self) -> None:
        """DD.MM.YYYY format common in Europe."""
        entities = self.detector.detect("DOB: 15.03.1990")
        dates = [e for e in entities if e["entity_type"] == "DATE_TIME"]
        assert len(dates) == 1

    def test_date_month_abbreviated(self) -> None:
        entities = self.detector.detect("Born on Mar 15, 2024")
        dates = [e for e in entities if e["entity_type"] == "DATE_TIME"]
        assert len(dates) == 1


class TestNameEdgeCases:
    """Name detection edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_all_caps_name(self) -> None:
        """ALL CAPS names should be detected."""
        entities = self.detector.detect("Contact JOHN SMITH for details.")
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) >= 1

    def test_three_word_name(self) -> None:
        entities = self.detector.detect("Meet James Earl Jones at the office.")
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) >= 1
        values = [p["redacted_text"] for p in persons]
        assert any("James Earl Jones" in v for v in values)

    def test_dear_prefix_name(self) -> None:
        entities = self.detector.detect(
            "Dear John Smith, we regret to inform you."
        )
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) >= 1
        values = [p["redacted_text"] for p in persons]
        assert any("John Smith" in v for v in values)

    def test_mrs_prefix(self) -> None:
        entities = self.detector.detect("Mrs. Jane Wilson called yesterday.")
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) >= 1
        values = [p["redacted_text"] for p in persons]
        assert any("Jane Wilson" in v for v in values)

    def test_senior_director_not_name(self) -> None:
        entities = self.detector.detect("The Senior Director approved it.")
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) == 0

    def test_chief_executive_officer_not_name(self) -> None:
        entities = self.detector.detect(
            "The Chief Executive Officer approved."
        )
        persons = [e for e in entities if e["entity_type"] == "PERSON"]
        assert len(persons) == 0


class TestAPIKeyEdgeCases:
    """API key / credential detection edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_json_api_key(self) -> None:
        """JSON format: 'api_key': 'value'."""
        text = '"api_key": "sk-1234567890abcdef"'
        entities = self.detector.detect(text)
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) >= 1

    def test_bearer_token(self) -> None:
        text = "Authorization: Bearer sk-1234567890abcdef"
        entities = self.detector.detect(text)
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) >= 1

    def test_aws_secret_key(self) -> None:
        text = "aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCY"
        entities = self.detector.detect(text)
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) >= 1

    def test_github_token(self) -> None:
        text = "token=ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef12"
        entities = self.detector.detect(text)
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) >= 1

    def test_private_key_header(self) -> None:
        text = "secret: -----BEGIN RSA PRIVATE KEY-----"
        entities = self.detector.detect(text)
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) >= 1

    def test_short_password_not_detected(self) -> None:
        """Passwords under 8 chars should not match."""
        entities = self.detector.detect("password=abc")
        keys = [e for e in entities if e["entity_type"] == "API_KEY"]
        assert len(keys) == 0


class TestDatabaseConnectionEdgeCases:
    """Database connection string edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_mysql(self) -> None:
        text = "db = mysql://root:secret@db.host.com:3306/app"
        entities = self.detector.detect(text)
        dbs = [e for e in entities if e["entity_type"] == "DATABASE_CONNECTION"]
        assert len(dbs) == 1

    def test_mongodb(self) -> None:
        text = "uri = mongodb://user:pass@cluster.mongodb.net/db"
        entities = self.detector.detect(text)
        dbs = [e for e in entities if e["entity_type"] == "DATABASE_CONNECTION"]
        assert len(dbs) == 1

    def test_redis(self) -> None:
        text = "cache = redis://default:pass@redis.host:6379"
        entities = self.detector.detect(text)
        dbs = [e for e in entities if e["entity_type"] == "DATABASE_CONNECTION"]
        assert len(dbs) == 1

    def test_postgresql_variant(self) -> None:
        text = "db = postgresql://admin:pass@localhost/mydb"
        entities = self.detector.detect(text)
        dbs = [e for e in entities if e["entity_type"] == "DATABASE_CONNECTION"]
        assert len(dbs) == 1

    def test_sqlalchemy_connection(self) -> None:
        text = "db = postgresql+psycopg2://user:pass@host/db"
        entities = self.detector.detect(text)
        dbs = [e for e in entities if e["entity_type"] == "DATABASE_CONNECTION"]
        assert len(dbs) == 1

    def test_sqlite(self) -> None:
        text = "db = sqlite:///path/to/database.db"
        entities = self.detector.detect(text)
        dbs = [e for e in entities if e["entity_type"] == "DATABASE_CONNECTION"]
        assert len(dbs) == 1


class TestAgeEdgeCases:
    """Age detection edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_years_old_plural(self) -> None:
        """'30 years old' (plural) should be detected."""
        entities = self.detector.detect("She is 30 years old.")
        ages = [e for e in entities if e["entity_type"] == "AGE"]
        assert len(ages) == 1

    def test_aged_pattern(self) -> None:
        """'aged 72' should be detected."""
        entities = self.detector.detect("The aged 72 veteran was honored.")
        ages = [e for e in entities if e["entity_type"] == "AGE"]
        assert len(ages) == 1


class TestContextTriggeredIDEdgeCases:
    """Context-triggered ID number edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_passport_number(self) -> None:
        entities = self.detector.detect("passport number: AB1234567")
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1
        assert any("AB1234567" in e["redacted_text"] for e in ids)

    def test_tax_id(self) -> None:
        entities = self.detector.detect("tax id number 12-3456789")
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    def test_member_number(self) -> None:
        entities = self.detector.detect("member number: MEM-2024-001")
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    def test_medical_record_number(self) -> None:
        entities = self.detector.detect("MRN: 12345678 admitted today")
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    def test_license_number(self) -> None:
        entities = self.detector.detect("License number: A1234567")
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    def test_short_id_not_detected(self) -> None:
        """IDs under 5 chars should not match the capture group."""
        entities = self.detector.detect("account number is A1")
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) == 0

    def test_ssn_hashtag_context(self) -> None:
        entities = self.detector.detect("SSN #123-45-6789")
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1

    def test_social_security_number_full(self) -> None:
        entities = self.detector.detect(
            "his social security number is 123456789"
        )
        ids = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ids) >= 1


class TestIBANEdgeCases:
    """IBAN detection edge cases."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_iban_germany(self) -> None:
        entities = self.detector.detect("IBAN: DE89370400440532013000")
        ibans = [e for e in entities if e["entity_type"] == "IBAN_CODE"]
        assert len(ibans) == 1

    def test_iban_uk(self) -> None:
        entities = self.detector.detect("IBAN: GB29NWBK60161331926819")
        ibans = [e for e in entities if e["entity_type"] == "IBAN_CODE"]
        assert len(ibans) == 1

    def test_iban_france(self) -> None:
        entities = self.detector.detect(
            "IBAN: FR7630006000011234567890189"
        )
        ibans = [e for e in entities if e["entity_type"] == "IBAN_CODE"]
        assert len(ibans) == 1


class TestFalsePositives:
    """Ensure common text is NOT flagged as PII."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_year_not_ssn(self) -> None:
        entities = self.detector.detect("The year 2024 was great.")
        ssns = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ssns) == 0

    def test_zip_not_ssn(self) -> None:
        entities = self.detector.detect("ZIP code 90210")
        ssns = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ssns) == 0

    def test_url_not_email(self) -> None:
        entities = self.detector.detect(
            "Visit https://example.com for info"
        )
        emails = [e for e in entities if e["entity_type"] == "EMAIL_ADDRESS"]
        assert len(emails) == 0

    def test_invalid_ip_not_detected(self) -> None:
        entities = self.detector.detect("Bad IP: 999.999.999.999")
        ips = [e for e in entities if e["entity_type"] == "IP_ADDRESS"]
        assert len(ips) == 0

    def test_version_not_ip(self) -> None:
        entities = self.detector.detect("Python 3.11.0 is installed")
        ips = [e for e in entities if e["entity_type"] == "IP_ADDRESS"]
        assert len(ips) == 0

    def test_price_not_pii(self) -> None:
        entities = self.detector.detect("The price is $1,234.56")
        ssns = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ssns) == 0


class TestMultiLineInput:
    """Multi-line input detection."""

    def setup_method(self) -> None:
        self.detector = PIIFallbackDetector()

    def test_multiline_detects_all(self) -> None:
        text = "Name: John Smith\nSSN: 123-45-6789\nEmail: john@test.com"
        entities = self.detector.detect(text)
        types = {e["entity_type"] for e in entities}
        assert "PERSON" in types
        assert "US_SSN" in types
        assert "EMAIL_ADDRESS" in types

    def test_json_with_ssn(self) -> None:
        text = '{"name": "John Smith", "ssn": "123-45-6789"}'
        entities = self.detector.detect(text)
        ssns = [e for e in entities if e["entity_type"] == "US_SSN"]
        assert len(ssns) >= 1
