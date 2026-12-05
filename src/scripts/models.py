"""Pydantic models"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


# Use these if we make claim extraction a separate step.
class Claim(BaseModel):
    """A factual statement that can be verified."""

    text: str = Field(min_length=1)


class ExtractedClaims(BaseModel):
    """Collection of extracted factual statements"""

    claims: list[Claim] = Field(default_factory=list)


class Evidence(BaseModel):
    """Evidence supporting a claim"""

    title: str = Field(min_length=1)
    # This checks the link's format. Read the source to see what it supports.
    url: HttpUrl
    snippet: str = Field(min_length=1)
    publisher: str | None = None
    publication_date: date | None = None


class FactCheckResult(BaseModel):
    """Result of fact-checking a claim"""

    claim: str = Field(min_length=1)
    # A false verdict needs evidence that contradicts the claim.
    verdict: Literal["true", "false", "insufficient evidence"]
    explanation: str = Field(min_length=1)
    sources: list[Evidence] = Field(default_factory=list)


class FactCheckReport(BaseModel):
    """Complete fact-checking report"""

    # An article can have several claims with different verdicts.
    results: list[FactCheckResult] = Field(default_factory=list)
    # Explain what happened even if no claims were found.
    summary: str = Field(min_length=1)