"""保守规则提取器：只识别显式键值行，不假装理解开放语义。"""
from __future__ import annotations

import re

from .base import AssertionExtractor
from .models import ExtractionCandidates, FactCandidate
from .units import ExtractionUnit


_KEY_VALUE = re.compile(r"(?P<subject>[^：:\r\n]{1,80})[：:](?P<object>[^\r\n]{1,1000})")


class RuleBasedAssertionExtractor(AssertionExtractor):
    extractor_id = "explicit-key-value"
    extractor_version = "rules.v1"
    implementation = "rules"

    def extract(self, unit: ExtractionUnit) -> ExtractionCandidates:
        facts: list[FactCandidate] = []
        for line in unit.body_text.splitlines():
            match = _KEY_VALUE.fullmatch(line)
            if match is None:
                continue
            subject, object_text = match.group("subject").strip(), match.group("object").strip()
            if not subject or not object_text:
                continue
            facts.append(FactCandidate(
                fact_type="attribute", subject=subject, predicate="显式键值",
                object_text=object_text, evidence_quotes=[line],
            ))
        return ExtractionCandidates(facts=facts, relations=[])
