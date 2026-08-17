"""Rule engine — deterministic fraud detection rules.

One of four parallel risk signals (alongside ML, behavioral, and graph).
Evaluates configurable business rules (velocity limits, geo-mismatch,
emulator detection, etc.) and produces a rule score for fusion.

Implemented in Phase 8.
"""
