"""Enhanced text preprocessing utilities for financial complaint narratives.
Author: Farhad Hassani

This module extends the base preprocessing with:
- Financial-specific term preservation
- Number and date handling
- Text length filtering
- Improved tokenization for financial domain
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from src.data.preprocess_text import TextPreprocessor, _ensure_nltk_resource

logger = logging.getLogger(__name__)

for resource in ("tokenizers/punkt", "corpora/stopwords", "corpora/wordnet", "corpora/omw-1.4"):
    _ensure_nltk_resource(resource)

FINANCIAL_TERMS_PATTERN = re.compile(
    r"\b(?:apr|apy|apr%|apy%|interest\s+rate|annual\s+percentage|fee|fees|balance|"
    r"principal|payment|due\s+date|credit\s+score|fico|loan|mortgage|refinance|"
    r"foreclosure|default|delinquent|collection|debt|credit\s+card|debit\s+card|"
    r"account\s+number|routing\s+number|ssn|social\s+security)\b",
    re.IGNORECASE
)

MONETARY_PATTERN = re.compile(r"\$?\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\d+%")
DATE_PATTERN = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b", re.IGNORECASE)


@dataclass
class EnhancedTextPreprocessor(TextPreprocessor):
    """Enhanced preprocessor with financial domain awareness."""

    preserve_numbers: bool = False
    preserve_dates: bool = False
    preserve_monetary: bool = True
    min_text_length: int = 10
    max_text_length: Optional[int] = None
    financial_stopwords: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.financial_stopwords:
            financial_stopwords = {
                "account", "accounts", "bank", "banks", "company", "companies",
                "customer", "customers", "service", "services", "call", "called",
                "calling", "said", "say", "told", "tell", "telling", "contact",
                "contacted", "contacting", "email", "emails", "phone", "number",
                "numbers", "day", "days", "time", "times", "year", "years",
                "month", "months", "week", "weeks", "today", "yesterday",
                "tomorrow", "now", "then", "when", "where", "what", "who",
            }
            self._stop_words = self._stop_words | financial_stopwords

    def normalize_text(self, text: str) -> str:
        """Enhanced normalization with financial term awareness."""
        if not isinstance(text, str):
            text = ""
        text = text.strip()

        monetary_placeholders = {}
        if self.preserve_monetary:
            for i, match in enumerate(MONETARY_PATTERN.finditer(text)):
                placeholder = f"__MONETARY_{i}__"
                monetary_placeholders[placeholder] = match.group()
                text = text[:match.start()] + placeholder + text[match.end():]

        date_placeholders = {}
        if self.preserve_dates:
            for i, match in enumerate(DATE_PATTERN.finditer(text)):
                placeholder = f"__DATE_{i}__"
                date_placeholders[placeholder] = match.group()
                text = text[:match.start()] + placeholder + text[match.end():]

        number_placeholders = {}
        if self.preserve_numbers:
            number_pattern = re.compile(r"\b\d+(?:\.\d+)?\b")
            for i, match in enumerate(number_pattern.finditer(text)):
                placeholder = f"__NUMBER_{i}__"
                number_placeholders[placeholder] = match.group()
                text = text[:match.start()] + placeholder + text[match.end():]

        if self.lowercase:
            text = text.lower()

        for placeholder, value in monetary_placeholders.items():
            text = text.replace(placeholder, value.lower() if self.lowercase else value)
        for placeholder, value in date_placeholders.items():
            text = text.replace(placeholder, value.lower() if self.lowercase else value)
        for placeholder, value in number_placeholders.items():
            text = text.replace(placeholder, value.lower() if self.lowercase else value)

        return text

    def transform_text(self, text: str) -> str:
        """Complete preprocessing pipeline with length filtering."""
        try:
            normalized = self.normalize_text(text)
            tokens = self.tokenize(normalized)
            tokens = self.remove_stop_words(tokens)
            tokens = self.lemmatize_tokens(tokens)
            result = " ".join(tokens)

            if len(result.strip()) < self.min_text_length:
                return ""
            if self.max_text_length and len(result) > self.max_text_length:
                truncated = result[:self.max_text_length]
                last_space = truncated.rfind(" ")
                if last_space > self.max_text_length * 0.8:
                    result = truncated[:last_space]
                else:
                    result = truncated

            return result if result.strip() else ""
        except Exception as e:
            logger.warning("Error preprocessing text: %s. Returning empty string.", str(e))
            return ""


def preprocess_corpus_enhanced(
    texts: Iterable[str],
    preprocessor: EnhancedTextPreprocessor | None = None,
    min_text_length: int = 10,
    preserve_monetary: bool = True,
) -> List[str]:
    """Preprocess corpus with enhanced financial-aware preprocessing.

    Args:
        texts: Iterable of text strings.
        preprocessor: Optional EnhancedTextPreprocessor instance.
        min_text_length: Minimum text length after preprocessing.
        preserve_monetary: Whether to preserve monetary amounts.

    Returns:
        List of preprocessed text strings.
    """
    if preprocessor is None:
        preprocessor = EnhancedTextPreprocessor(
            min_text_length=min_text_length,
            preserve_monetary=preserve_monetary,
        )

    return preprocessor.transform_corpus(texts)

