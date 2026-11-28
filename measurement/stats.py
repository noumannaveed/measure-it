"""Error statistics for measured against calliper sizes. Refused rows have no measurement and are counted, not scored."""
import statistics


def row_errors(row):
    """Absolute (mm) and percentage errors for width and height of one instance."""
    pairs = [(row["width_mm"], row["truth_width_mm"]), (row["height_mm"], row["truth_height_mm"])]
    absolute = [abs(measured - truth) for measured, truth in pairs]
    percent = [100 * abs(measured - truth) / truth for measured, truth in pairs]
    return absolute, percent


def summarize(rows):
    scored = [r for r in rows if r["status"] == "ok"]
    absolute, percent = [], []
    for row in scored:
        a, p = row_errors(row)
        absolute += a
        percent += p
    if not scored:
        return {"instances": len(rows), "refused_or_missing": len(rows)}
    return {
        "instances": len(rows),
        "refused_or_missing": len(rows) - len(scored),
        "mean_abs_error_mm": statistics.mean(absolute),
        "median_abs_error_mm": statistics.median(absolute),
        "worst_abs_error_mm": max(absolute),
        "mean_percent_error": statistics.mean(percent),
    }
