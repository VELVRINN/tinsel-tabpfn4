"""Post-Tool Numerical Faithfulness Verifier for Tinsel (Door 10 Agent).

Extracts all numeric claims from a natural-language response and verifies each against
the exact MCP tool payload (+ echoed query/input constraints and standard interval
level labels like '80%'), enforcing <= 0.5% relative or <= 0.02 absolute rounding error.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

# Match signed/unsigned integers, comma-separated numbers, decimals, and scientific numbers
NUM_RE = re.compile(r"(?<![A-Za-z_])([+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(%|[kKmMbB]\b))?")

# Structural words immediately preceding/following non-metric identifiers (e.g. 'TabPFN-4', '24th', 'Phase 1.5', 'Level-2', 'warehouse F')
ORDINAL_SUFFIX_RE = re.compile(r"\b(\d+(?:\.\d+)?)(?:st|nd|rd|th)\b", re.IGNORECASE)
TECH_VERSION_RE = re.compile(r"\b(?:TabPFN|v|Door|Phase|Level|Turn|Step|Block|Batch|Gate|Rank|Q)[-\s]?(\d+(?:\.\d+)?)\b", re.IGNORECASE)


@dataclass
class FaithfulnessReport:
    faithful: bool
    checked_numbers: list[dict[str, Any]]
    unsupported_numbers: list[dict[str, Any]]
    n_checked: int
    n_unsupported: int
    repaired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _collect_payload_numbers(obj: Any, parent_key: str = "") -> set[float]:
    """Recursively gather numeric leaf values and clean derived representations (x100 for probs/fractions)."""
    vals: set[float] = set()
    if isinstance(obj, bool):
        return vals
    if isinstance(obj, (int, float)):
        f = float(obj)
        if abs(f) < 1e15:
            vals.add(f)
            vals.add(abs(f))
            # Allow 0..1 probabilities/fractions/contributions to be written cleanly as percentages (0..100%)
            if -1.0001 <= f <= 1.0001:
                vals.add(f * 100.0)
                vals.add(abs(f) * 100.0)
        return vals
    if isinstance(obj, dict):
        for k, v in obj.items():
            # Also parse any numeric tokens inside string values when SQL returned formatted numbers
            vals |= _collect_payload_numbers(v, parent_key=str(k))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            vals |= _collect_payload_numbers(item, parent_key=parent_key)
    elif isinstance(obj, str):
        # Extract SQL/text embedded scalars only for explicit numeric strings or query_row inputs
        for m in NUM_RE.finditer(obj):
            raw_num = m.group(1).replace(",", "")
            try:
                f = float(raw_num)
                vals.add(f)
                vals.add(abs(f))
            except Exception:
                pass
    return vals


def extract_numbers_from_text(text: str) -> list[dict[str, Any]]:
    """Extract numeric claims from English prose while ignoring product/ordinal labels like TabPFN-4 or 24th."""
    # Mask version tags & ordinals ('TabPFN-4', '24th', 'v4', 'Step 1', '80% interval' nominal tag? keep 80 checked via whitelist)
    masked = TECH_VERSION_RE.sub(" __VER__ ", text)
    masked = ORDINAL_SUFFIX_RE.sub(" __ORD__ ", masked)

    claims: list[dict[str, Any]] = []
    for m in NUM_RE.finditer(masked):
        raw_s = m.group(0).strip()
        num_str = m.group(1).replace(",", "")
        unit = (m.group(2) or "").lower()
        try:
            val = float(num_str)
        except Exception:
            continue
        if unit == "k":
            scaled = val * 1_000.0
        elif unit == "m":
            scaled = val * 1_000_000.0
        elif unit == "b":
            scaled = val * 1_000_000_000.0
        else:
            scaled = val

        # Grab tiny local snippet for auditability
        lo = max(0, m.start() - 18)
        hi = min(len(masked), m.end() + 18)
        claims.append({
            "raw": raw_s,
            "value": val,
            "scaled_value": scaled,
            "unit": unit,
            "context": masked[lo:hi].strip(),
        })
    return claims


def verify_response_faithfulness(
    reply_text: str,
    tool_payload: dict[str, Any] | list[Any],
    user_query: str = "",
    extra_allowed_numbers: list[float] | None = None,
    rel_tol: float = 0.005,
    abs_tol: float = 0.02,
    repaired: bool = False,
) -> FaithfulnessReport:
    """Verify every numeric claim in reply_text matches tool_payload (or explicit user query inputs)."""
    ground_vals = _collect_payload_numbers(tool_payload)
    # Standard nominal interval labels ('80%' for Split-CQR 80%, '1' for top-1/what-if count) + user prompt inputs
    ground_vals.add(80.0)
    if user_query:
        ground_vals |= _collect_payload_numbers(user_query)
    if extra_allowed_numbers:
        for v in extra_allowed_numbers:
            ground_vals.add(float(v))
            ground_vals.add(abs(float(v)))

    claims = extract_numbers_from_text(reply_text)
    checked: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []

    for cl in claims:
        cands = {cl["value"], cl["scaled_value"], abs(cl["value"]), abs(cl["scaled_value"])}
        matched_ref: float | None = None
        best_err = float("inf")
        for x in cands:
            for g in ground_vals:
                err = abs(x - g)
                thresh = max(rel_tol * abs(g), abs_tol)
                if err <= thresh and err < best_err:
                    best_err = err
                    matched_ref = g
        ok = matched_ref is not None
        rec = {**cl, "grounded": ok, "matched_ground_truth": matched_ref}
        checked.append(rec)
        if not ok:
            unsupported.append(rec)

    return FaithfulnessReport(
        faithful=len(unsupported) == 0,
        checked_numbers=checked,
        unsupported_numbers=unsupported,
        n_checked=len(checked),
        n_unsupported=len(unsupported),
        repaired=repaired,
    )
