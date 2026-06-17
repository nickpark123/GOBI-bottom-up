"""
Splits a province time series at significant gaps and returns the best qualifying segment.
"""
import pandas as pd

GAP_THRESHOLD   = 8   # months — gaps larger than this split the series
MIN_TOTAL_CASES = 50
MIN_MONTHS      = 24


def best_segment(grp, min_months=MIN_MONTHS, min_cases=MIN_TOTAL_CASES,
                 gap_threshold=GAP_THRESHOLD):
    """
    Given a province DataFrame (must have 'year', 'month', 'total_cases' columns),
    split at gaps > gap_threshold months, then return the most recent segment that
    satisfies min_months and min_cases. Falls back to older segments if needed.
    Returns the qualifying segment DataFrame, or None if none qualify.
    """
    grp = grp.sort_values(["year", "month"]).reset_index(drop=True)
    dates = pd.to_datetime(
        {"year": grp["year"], "month": grp["month"], "day": 1}
    ).reset_index(drop=True)

    # Find indices where a significant gap occurs
    split_at = [0]
    for i in range(1, len(dates)):
        gap = (dates[i].year  - dates[i-1].year) * 12 \
            + dates[i].month - dates[i-1].month - 1
        if gap > gap_threshold:
            split_at.append(i)
    split_at.append(len(grp))

    # Build segments as slices, try most recent first
    segments = [grp.iloc[split_at[i]:split_at[i+1]].reset_index(drop=True)
                for i in range(len(split_at) - 1)]

    for seg in reversed(segments):
        if len(seg) >= min_months and seg["total_cases"].sum() >= min_cases:
            return seg

    return None


def skip_reason(grp, min_months=MIN_MONTHS, min_cases=MIN_TOTAL_CASES,
                gap_threshold=GAP_THRESHOLD):
    """Return a human-readable reason why best_segment returns None, or None if it passes."""
    grp = grp.sort_values(["year", "month"]).reset_index(drop=True)
    dates = pd.to_datetime(
        {"year": grp["year"], "month": grp["month"], "day": 1}
    ).reset_index(drop=True)

    split_at = [0]
    max_gap  = 0
    for i in range(1, len(dates)):
        gap = (dates[i].year  - dates[i-1].year) * 12 \
            + dates[i].month - dates[i-1].month - 1
        if gap > max_gap:
            max_gap = gap
        if gap > gap_threshold:
            split_at.append(i)
    split_at.append(len(grp))

    segments = [grp.iloc[split_at[i]:split_at[i+1]].reset_index(drop=True)
                for i in range(len(split_at) - 1)]

    # If it passes, return None (no reason needed)
    for seg in reversed(segments):
        if len(seg) >= min_months and seg["total_cases"].sum() >= min_cases:
            return None

    has_gap    = max_gap > gap_threshold
    best_len   = max(len(s) for s in segments)
    best_cases = max(int(s["total_cases"].sum()) for s in segments)

    parts = []
    if has_gap:
        parts.append(f"gap={max_gap}mo splits series")
    if best_len < min_months:
        parts.append(f"longest segment={best_len}mo < {min_months}")
    if best_cases < min_cases:
        parts.append(f"max cases={best_cases} < {min_cases}")
    return "; ".join(parts) if parts else "no qualifying segment"
