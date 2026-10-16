"""Calendar-aligned safety counts and comparisons for the fatalities dashboard."""

from __future__ import annotations

import pandas as pd

COUNT_COLUMNS = ("Fatal Persons", "Fatal Crash")


def monthly_counts(data: pd.DataFrame, through: pd.Period | None = None) -> pd.DataFrame:
    """Include zero-crash months; keep wholly absent years/fields unavailable.

    Within a represented year, the workbook is assumed complete through the
    user-selected reporting month. The latest crash date cannot establish that.
    """
    if data.empty:
        return pd.DataFrame(columns=COUNT_COLUMNS, index=pd.PeriodIndex([], freq="M", name="Period"))
    working = data.copy()
    working["Period"] = pd.to_datetime(working["Date"]).dt.to_period("M")
    first_year = int(working["Period"].min().year)
    end = through if through is not None else working["Period"].max()
    index = pd.period_range(f"{first_year}-01", end, freq="M")
    result = pd.DataFrame(index=index)
    represented_years = set(working["Period"].dt.year)
    for column in COUNT_COLUMNS:
        if column not in working:
            result[column] = float("nan")
            continue
        values = pd.to_numeric(working[column], errors="coerce")
        groups = values.groupby(working["Period"])
        totals = groups.sum(min_count=1)
        # A missing count in a recorded crash is unknown, not zero.
        totals.loc[groups.count() < groups.size()] = float("nan")
        result[column] = totals.reindex(index, fill_value=0.0)
        result.loc[~result.index.year.isin(represented_years), column] = float("nan")
    result.index.name = "Period"
    return result


def period_total(monthly: pd.DataFrame, column: str, start: pd.Period, end: pd.Period) -> float | None:
    if column not in monthly or end < start:
        return None
    values = monthly[column].reindex(pd.period_range(start, end, freq="M"))
    return None if values.isna().any() else float(values.sum())


def period_summary(data: pd.DataFrame, year: int, month: int) -> dict:
    """Compare equal calendar periods using full history, independent of sliders."""
    end = pd.Period(year=year, month=month, freq="M")
    start = pd.Period(year=year, month=1, freq="M")
    monthly = monthly_counts(data, through=end)

    def total(first, last, column="Fatal Persons"):
        return period_total(monthly, column, first, last)

    def ytd(selected_year):
        return total(pd.Period(year=selected_year, month=1, freq="M"),
                     pd.Period(year=selected_year, month=month, freq="M"))

    baseline_years = list(range(year - 5, year))
    baseline_totals = [ytd(selected_year) for selected_year in baseline_years]
    baseline = sum(baseline_totals) / 5 if all(value is not None for value in baseline_totals) else None
    fatalities = total(start, end)
    years = sorted(set(pd.to_datetime(data["Date"]).dt.year)) if not data.empty else []
    historical = {selected_year: ytd(selected_year) for selected_year in years if selected_year <= year}
    historical = {selected_year: value for selected_year, value in historical.items() if value is not None}
    rank = 1 + sum(value < fatalities for value in historical.values()) if fatalities is not None else None
    ties = sum(value == fatalities for value in historical.values()) if fatalities is not None else 0
    annual_window = [total(pd.Period(year=y, month=1, freq="M"), pd.Period(year=y, month=12, freq="M"))
                     for y in range(year - 4, year + 1)] if month == 12 else []
    annual_average = (sum(annual_window) / 5
                      if len(annual_window) == 5 and all(value is not None for value in annual_window) else None)
    return {
        "year": year, "month": month, "start": start, "end": end,
        "fatalities": fatalities, "prior_fatalities": total(start - 12, end - 12),
        "crashes": total(start, end, "Fatal Crash"),
        "prior_crashes": total(start - 12, end - 12, "Fatal Crash"),
        "five_year_average": baseline, "baseline_years": baseline_years,
        "missing_baseline_years": [y for y, value in zip(baseline_years, baseline_totals) if value is None],
        "baseline_gap": fatalities - baseline if fatalities is not None and baseline is not None else None,
        "latest_month": total(end, end), "prior_latest_month": total(end - 12, end - 12),
        "last_three": total(end - 2, end), "prior_last_three": total(end - 14, end - 12),
        "last_twelve": total(end - 11, end), "prior_last_twelve": total(end - 23, end - 12),
        "five_year_annual_average": annual_average,
        "rank": rank, "ties": ties, "historical_totals": historical,
    }


def monthly_comparison(data: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    """Monthly observed/previous-five-year-average index; zero baseline is N/A."""
    monthly = monthly_counts(data, through=pd.Period(year=year, month=month, freq="M"))
    rows = []
    for selected_month in range(1, month + 1):
        current = pd.Period(year=year, month=selected_month, freq="M")
        observed = period_total(monthly, "Fatal Persons", current, current)
        values = [period_total(monthly, "Fatal Persons", current - offset * 12, current - offset * 12)
                  for offset in range(1, 6)]
        expected = sum(values) / 5 if all(value is not None for value in values) else None
        ratio = observed / expected if observed is not None and expected is not None and expected > 0 else None
        rows.append({"Month": selected_month, "MonthLabel": current.strftime("%b"),
                     "Observed": observed, "Expected": expected, "IndexValue": ratio})
    return pd.DataFrame(rows)


def annual_ytd_comparison(data: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    """Match calendar months across years, with full totals only before the report year."""
    columns = ['Year', 'YTD', 'Annual', 'DisplayTotal', 'TotalLabel']
    monthly = monthly_counts(data, through=pd.Period(year=year, month=month, freq='M'))
    rows = []
    for selected_year in sorted(set(monthly.index.year)):
        start = pd.Period(year=selected_year, month=1, freq='M')
        cutoff = pd.Period(year=selected_year, month=month, freq='M')
        ytd = period_total(monthly, 'Fatal Persons', start, cutoff)
        if ytd is None:
            continue
        annual = (period_total(monthly, 'Fatal Persons', start,
                               pd.Period(year=selected_year, month=12, freq='M'))
                  if selected_year < year else None)
        total = annual if annual is not None else ytd
        label = f'{total:,.0f}'
        if selected_year < year and annual is None:
            label += ' YTD'
        rows.append({'Year': selected_year, 'YTD': ytd, 'Annual': annual,
                     'DisplayTotal': total, 'TotalLabel': label})
    return pd.DataFrame(rows, columns=columns)


def rolling_monthly_totals(data: pd.DataFrame, through: pd.Period | None = None) -> pd.DataFrame:
    monthly = monthly_counts(data, through=through)
    result = monthly.reset_index()
    result["Date"] = result["Period"].dt.to_timestamp()
    result["Year"] = result["Period"].dt.year
    result["Month"] = result["Period"].dt.month
    result["Rolling12"] = result["Fatal Persons"].rolling(12, min_periods=12).sum()
    return result.drop(columns="Period")


def change_label(current: float | None, previous: float | None, reference: str) -> str | None:
    if current is None or previous is None:
        return None
    change = current - previous
    count = f"{change:+,.0f}" if float(change).is_integer() else f"{change:+,.1f}"
    percentage = f" ({change / previous * 100:+.1f}%)" if previous > 0 else ""
    return f"{count}{percentage} vs {reference}"
