from __future__ import annotations

import json
from pathlib import Path
import textwrap

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from export_fatals import export_fatals_csv
from fatal_metrics import annual_ytd_comparison, change_label, monthly_comparison, period_summary, rolling_monthly_totals

st.set_page_config(
    page_title="Traffic Fatalities Dashboard",
    layout="wide",
    page_icon="📈",
)

DEFAULT_SHEET_NAME = "Crash Summaries"
DEFAULT_FILES = ("Fatals.xlsx", "Fatals.csv", "Fatals.xls")
MONTH_LABELS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
CHART_HEIGHT = 400  # Leave room for wrapped titles and legends on phones.
MARKER_SHAPES = [
    'circle',
    'square',
    'triangle-up',
    'triangle-down',
    'diamond',
    'cross',
    'wedge',
    'triangle-right',
    'triangle-left',
    'triangle',
    'diamond',
]
TABLEAU_COLORS = [
    '#4c78a8',
    '#f58518',
    '#e45756',
    '#72b7b2',
    '#54a24b',
    '#eeca3b',
    '#b279a2',
    '#ff9da6',
    '#9d755d',
    '#bab0ac',
]


def resolve_default_dataset() -> Path:
    """Refresh the CSV from the monthly workbook before loading the dashboard."""
    script_dir = Path(__file__).resolve().parent
    candidate_dirs = [script_dir, script_dir.parent, script_dir / "data"]

    for directory in candidate_dirs:
        for name in DEFAULT_FILES:
            candidate = directory / name
            if candidate.exists():
                if candidate.suffix.lower() == ".xlsx":
                    return export_fatals_csv(candidate)
                return candidate

    for pattern in ("**/*.xlsx", "**/*.xls", "**/*.csv"):
        matches = list(script_dir.glob(pattern))
        if matches:
            if matches[0].suffix.lower() == ".xlsx":
                return export_fatals_csv(matches[0])
            return matches[0]

    raise FileNotFoundError("No Fatals CSV or spreadsheet file was found.")


def read_csv_with_fallback(path: str) -> pd.DataFrame:
    """Read CSV content while trying multiple encodings."""
    encodings = ['utf-8', 'utf-8-sig', 'utf-16', 'latin1', 'cp1252']
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except (UnicodeDecodeError, UnicodeError, ValueError) as exc:
            last_error = exc
            continue
    if last_error:
        raise last_error
    raise ValueError("Failed to read CSV file.")


def load_dataframe() -> tuple[pd.DataFrame, str]:
    """Load crash summary data from the default file."""
    path = resolve_default_dataset()
    return load_dataframe_from_path(str(path), path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def load_dataframe_from_path(path: str, modified_ns: int) -> tuple[pd.DataFrame, str]:
    """Read the data file, invalidating the cache when the file changes."""
    _ = modified_ns
    suffix = Path(path).suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=DEFAULT_SHEET_NAME)
    elif suffix == ".csv":
        df = read_csv_with_fallback(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return df, path


@st.cache_data(show_spinner=False)
def preprocess_crash_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw crash data and add Year/Month columns."""
    working = df.copy()
    working['Date'] = pd.to_datetime(working['Date'], errors='coerce')
    mask_valid = ~working['Date'].isna()
    mask_totals = ~working['Date'].astype(str).str.contains('Total', case=False, na=False)
    clean = working.loc[mask_valid & mask_totals].copy()
    clean['Year'] = clean['Date'].dt.year
    clean['Month'] = clean['Date'].dt.month
    clean['Fatal Persons'] = pd.to_numeric(clean['Fatal Persons'], errors='coerce')
    if 'Fatal Crash' in clean:
        clean['Fatal Crash'] = pd.to_numeric(clean['Fatal Crash'], errors='coerce')
    return clean


def get_ytd_cutoff_month(data: pd.DataFrame, comparison_year: int) -> int:
    """Return the latest observed month for the comparison year."""
    today = pd.Timestamp.today()
    if int(comparison_year) == int(today.year):
        return max(1, int(today.month) - 1)

    year_months = data.loc[data['Year'] == comparison_year, 'Month'].dropna()
    if year_months.empty:
        return 12
    return int(year_months.max())


def format_latest_data_date(data: pd.DataFrame) -> str:
    """Return a display label for the newest crash date in the dataset."""
    latest_date = data['Date'].max()
    if pd.isna(latest_date):
        return "unknown"
    timestamp = pd.Timestamp(latest_date)
    return f"{timestamp:%b} {timestamp.day}, {timestamp.year}"


def format_display_date(timestamp: pd.Timestamp) -> str:
    """Return a concise date label."""
    return f"{timestamp:%b} {timestamp.day}, {timestamp.year}"


@st.cache_data(show_spinner=False)
def build_cumulative_table(
    data: pd.DataFrame,
    start_year: int,
    end_year: int,
    cutoff_month: int,
) -> pd.DataFrame:
    """Aggregate fatalities by month and compute the cumulative totals."""
    if data.empty:
        return pd.DataFrame()

    subset = data[(data['Year'] >= start_year) & (data['Year'] <= end_year)]
    if subset.empty:
        return pd.DataFrame()

    cutoff_month = max(1, min(12, int(cutoff_month)))
    all_months = pd.DataFrame(
        [(year, month) for year in range(start_year, end_year + 1) for month in range(1, cutoff_month + 1)],
        columns=['Year', 'Month'],
    )
    monthly = subset.groupby(['Year', 'Month'])['Fatal Persons'].sum().reset_index()
    merged = pd.merge(all_months, monthly, on=['Year', 'Month'], how='left')
    merged['Fatal Persons'] = merged['Fatal Persons'].fillna(0)

    if merged.empty:
        return pd.DataFrame()

    pivot = merged.pivot(index='Month', columns='Year', values='Fatal Persons').sort_index().cumsum()
    return pivot


def get_ytd_totals(pivot: pd.DataFrame) -> pd.Series:
    """Return YTD totals from the last available row in each year column."""
    if pivot.empty:
        return pd.Series(dtype=float)
    return pivot.ffill().iloc[-1].fillna(0)


def compute_monthly_average_from_pivot(pivot_complete: pd.DataFrame) -> pd.DataFrame:
    """Return average fatalities per month using the non-cumulative increments from the pivot."""
    if pivot_complete.empty:
        return pd.DataFrame()
    monthly_inc = pivot_complete.diff().fillna(pivot_complete)
    avg = monthly_inc.mean(axis=1).reset_index()
    avg.columns = ['Month', 'Average Fatalities']
    avg['MonthLabel'] = avg['Month'].apply(lambda idx: MONTH_LABELS[int(idx) - 1])
    avg['Average Fatalities'] = avg['Average Fatalities'].round(2)
    return avg


def chart_spec(chart: alt.TopLevelMixin) -> dict:
    """Fit charts to the screen and keep each layer's data in the same spec.

    Separately delivered, named datasets failed during layered chart updates in
    Streamlit 1.44 ("Unrecognized data set" in the browser). These small aggregate
    datasets can safely travel inline with the chart definition.
    """
    # Regression tests validate every chart and trend/label combination.
    spec = chart.to_dict(validate=False)
    datasets = spec.pop('datasets', {})

    def inline_data(node):
        if isinstance(node, dict):
            data = node.get('data')
            if isinstance(data, dict) and data.get('name') in datasets:
                node['data'] = {'values': datasets[data['name']]}
            for key, value in node.items():
                if key != 'data':
                    inline_data(value)
        elif isinstance(node, list):
            for item in node:
                inline_data(item)

    inline_data(spec)
    # Fit the whole canvas (including axes) to its container on resize. Keep
    # titles inside Vega so image downloads retain the reporting context.
    spec['width'] = 'container'
    spec['autosize'] = {'type': 'fit-x', 'contains': 'padding', 'resize': True}
    title = spec.get('title')
    if isinstance(title, dict) and isinstance(title.get('text'), str):
        text = title['text']
        title['text'] = {'expr': (
            f"width < 350 ? {json.dumps(textwrap.wrap(text, 26))} : "
            f"width < 600 ? {json.dumps(textwrap.wrap(text, 48))} : {json.dumps(text)}"
        )}
        title['fontSize'] = 16
        title['lineHeight'] = 20
    config = spec.setdefault('config', {})
    config.setdefault('axis', {}).update(labelFontSize=11, titleFontSize=12)
    config.setdefault('legend', {}).update(
        orient='bottom', labelFontSize=12, titleFontSize=12,
    )
    return spec


@st.cache_data(show_spinner=False, max_entries=64)
def create_average_bar_chart(avg_df: pd.DataFrame, subtitle: str) -> dict:
    """Build a bar chart showing average fatalities per month."""
    if avg_df.empty:
        return chart_spec(alt.Chart(pd.DataFrame({'MonthLabel': [], 'Average Fatalities': []})).mark_bar())
    chart = (
        alt.Chart(avg_df)
        .mark_bar(color='#d04b4b', opacity=0.85)
        .encode(
            x=alt.X(
                'MonthLabel:N',
                sort=MONTH_LABELS,
                title='Month',
                axis=alt.Axis(
                    labelColor='#000',
                    tickColor='#000',
                    titleColor='#000',
                    domainColor='#000',
                ),
            ),
            y=alt.Y(
                'Average Fatalities:Q',
                title='Average fatalities per month',
                axis=alt.Axis(labelColor='#000', tickColor='#000', domainColor='#000', titleColor='#000'),
            ),
            tooltip=[
                alt.Tooltip('MonthLabel:N', title='Month'),
                alt.Tooltip('Average Fatalities:Q', title='Average', format='.2f'),
            ],
        )
        .properties(
            height=260,
            title=alt.TitleParams(text=subtitle, color='#000', fontSize=16, anchor='start'),
        )
        .configure_axis(labelColor='#000', titleColor='#000', tickColor='#000', domainColor='#000')
        .configure_view(stroke='transparent')
        .configure(background='white')
    )
    return chart_spec(chart)


@st.cache_data(show_spinner=False, max_entries=64)
def create_ytd_comparison_chart(comparison: pd.DataFrame, title_text: str) -> dict:
    """Chronological bars: matching YTD months followed by the rest of past years."""
    base = alt.Chart(comparison).encode(
        y=alt.Y('Year:O', sort='ascending', title=None,
                axis=alt.Axis(domain=False, ticks=False, labelPadding=8, labelColor='#333')),
        tooltip=[alt.Tooltip('Year:O', title='Year'),
                 alt.Tooltip('YTD:Q', title='Through reporting month', format=',.0f'),
                 alt.Tooltip('Annual:Q', title='Full year (past years only)', format=',.0f')],
    )
    # Reserve space for end labels, including the explicit YTD label when an
    # historical annual total is unavailable. Zero totals retain a visible row.
    maximum = max(1.0, float(comparison['DisplayTotal'].max())) if not comparison.empty else 1.0
    scale = alt.Scale(domain=[0, maximum], zero=True, rangeMax={'expr': 'max(0, width - 64)'})
    remainder = base.transform_filter('isValid(datum.Annual)').mark_bar(color='#7e4ea5').encode(
        x=alt.X('YTD:Q', axis=None, scale=scale), x2='Annual:Q',
    )
    ytd = base.mark_bar(color='#d9a2f2').encode(x=alt.X('YTD:Q', axis=None, scale=scale))
    labels = base.mark_text(align='left', baseline='middle', dx=5, color='#333', fontSize=11).encode(
        x=alt.X('DisplayTotal:Q', axis=None, scale=scale), text='TotalLabel:N',
    )
    chart = (alt.layer(remainder, ytd, labels)
             .properties(height=max(48, len(comparison) * 24),
                         title=alt.TitleParams(text=title_text, anchor='start', color='#333'))
             .configure_scale(bandPaddingInner=0.18, bandPaddingOuter=0.12)
             .configure_view(stroke=None).configure(background='white'))
    return chart_spec(chart)


@st.cache_data(show_spinner=False, max_entries=64)
def create_ranking_bar_chart(year_totals: pd.Series, focus_year: int, title_text: str | None = None) -> dict:
    """Horizontal bar chart ranking years (least → most fatalities)."""
    year_totals = year_totals.dropna()
    if year_totals.empty:
        return chart_spec(alt.Chart(pd.DataFrame({'Year': [], 'Fatalities': []})).mark_bar())
    df = year_totals.sort_values().reset_index()
    df.columns = ['Year', 'Fatalities']
    df['Year'] = df['Year'].astype(int)
    df['Focus'] = df['Year'] == focus_year
    df['BarColor'] = np.where(df['Focus'], 'black', '#4c78a8')
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y('Year:N', sort=df['Year'].tolist(), title='Year'),
            x=alt.X('Fatalities:Q', title='Total fatalities'),
            color=alt.Color(
                'BarColor:N',
                scale=None,
                legend=None,
            ),
            tooltip=['Year', 'Fatalities'],
        )
        .properties(
            height=280,
            title=alt.TitleParams(text=title_text or 'Year ranking (least → most fatalities)', color='#000', fontSize=16, anchor='start'),
        )
        .configure_axis(labelColor='#000', titleColor='#000', tickColor='#000', domainColor='#000')
        .configure_view(stroke='transparent')
        .configure(background='white')
    )
    return chart_spec(chart)


@st.cache_data(show_spinner=False, max_entries=64)
def create_index_chart(index_df: pd.DataFrame, title_text: str | None = None) -> dict:
    """Bar chart showing observed vs expected index for the current year."""
    if index_df.empty:
        return chart_spec(alt.Chart(pd.DataFrame({'MonthLabel': [], 'IndexValue': []})).mark_bar())
    plot_df = index_df.dropna(subset=['IndexValue']).copy()
    plot_df['BarColor'] = np.where(plot_df['IndexValue'] >= 1, '#d04b4b', '#3c7dcf')
    bars = (
        alt.Chart(plot_df)
        .mark_bar()
        .encode(
            x=alt.X(
                'MonthLabel:N',
                sort=MONTH_LABELS,
                title='Month',
                axis=alt.Axis(labelColor='#000', tickColor='#000', domainColor='#000', titleColor='#000'),
            ),
            y=alt.Y(
                'IndexValue:Q',
                title='Index (observed / 5-year avg)',
                axis=alt.Axis(labelColor='#000', tickColor='#000', domainColor='#000', titleColor='#000'),
            ),
            color=alt.Color('BarColor:N', scale=None, legend=None),
            tooltip=[
                alt.Tooltip('MonthLabel:N', title='Month'),
                alt.Tooltip('Observed:Q', title='Observed', format=','),
                alt.Tooltip('Expected:Q', title='5-yr avg', format=',.2f'),
                alt.Tooltip('IndexValue:Q', title='Index', format='.2f'),
            ],
        )
    )
    baseline_rule = alt.Chart(pd.DataFrame({'y': [1]})).mark_rule(color='#000', strokeDash=[4, 4]).encode(y='y:Q')
    chart = alt.layer(bars, baseline_rule).properties(
        height=260,
        title=alt.TitleParams(text=title_text or 'Current month index (observed vs 5-year avg)', color='#000', fontSize=16, anchor='start'),
    ).configure_axis(labelColor='#000', titleColor='#000', tickColor='#000', domainColor='#000'
    ).configure_view(stroke='transparent'
    ).configure(background='white')
    return chart_spec(chart)


@st.cache_data(show_spinner=False, max_entries=64)
def create_rolling_chart(monthly_totals: pd.DataFrame, title_text: str | None = None) -> dict:
    """Line chart of 12-month rolling fatalities."""
    if monthly_totals.empty or 'Rolling12' not in monthly_totals:
        return chart_spec(alt.Chart(pd.DataFrame({'Date': [], 'Rolling12': []})).mark_line())
    base_line = alt.Chart(monthly_totals).mark_line(color='#333').encode(
        x=alt.X('Date:T', title='Month', axis=alt.Axis(labelColor='#000', tickColor='#000', domainColor='#000', titleColor='#000')),
        y=alt.Y('Rolling12:Q', title='12-month rolling fatalities', axis=alt.Axis(labelColor='#000', tickColor='#000', domainColor='#000', titleColor='#000')),
        tooltip=[
            alt.Tooltip('Date:T', title='Month'),
            alt.Tooltip('Rolling12:Q', title='Rolling 12-mo', format=',.0f'),
        ],
    )

    may_points = monthly_totals[pd.to_datetime(monthly_totals['Date']).dt.month == 5]
    layers = [base_line]
    if not may_points.empty:
        markers = alt.Chart(may_points).mark_point(color='black', size=50).encode(
            x='Date:T',
            y='Rolling12:Q',
            tooltip=[
                alt.Tooltip('Date:T', title='Month'),
                alt.Tooltip('Rolling12:Q', title='Rolling 12-mo', format=',.0f'),
            ],
        )
        layers.append(markers)

    chart = alt.layer(*layers).properties(
        height=260,
        title=alt.TitleParams(text=title_text or '12-month rolling fatalities', color='#000', fontSize=16, anchor='start'),
    ).configure_axis(labelColor='#000', titleColor='#000', tickColor='#000', domainColor='#000'
    ).configure_view(stroke='transparent'
    ).configure(background='white')
    return chart_spec(chart)


@st.cache_data(show_spinner=False, max_entries=64)
def create_annual_totals_chart(annual_totals: pd.Series, title_text: str | None = None) -> dict:
    """Bar and trend chart for complete annual fatality totals."""
    annual_totals = annual_totals.dropna()
    if annual_totals.empty:
        return chart_spec(alt.Chart(pd.DataFrame({'Year': [], 'Fatalities': []})).mark_bar())

    df = annual_totals.sort_index().reset_index()
    df.columns = ['Year', 'Fatalities']
    df['Year'] = df['Year'].astype(int)
    df['YearLabel'] = df['Year'].astype(str)

    bars = alt.Chart(df).mark_bar(color='#4c78a8', opacity=0.85).encode(
        x=alt.X('YearLabel:N', title='Year', axis=alt.Axis(labelAngle=-45, labelColor='#000', tickColor='#000', titleColor='#000')),
        y=alt.Y('Fatalities:Q', title='Annual fatalities', axis=alt.Axis(labelColor='#000', tickColor='#000', titleColor='#000')),
        tooltip=[
            alt.Tooltip('YearLabel:N', title='Year'),
            alt.Tooltip('Fatalities:Q', title='Fatalities', format=','),
        ],
    )

    layers = [bars]
    if len(df) >= 2:
        slope, intercept = np.polyfit(df['Year'].to_numpy(), df['Fatalities'].to_numpy(), 1)
        trend_df = pd.DataFrame({
            'Year': df['Year'],
            'Fatalities': slope * df['Year'].to_numpy() + intercept,
        })
        trend_df['YearLabel'] = trend_df['Year'].astype(str)
        trend = alt.Chart(trend_df).mark_line(color='black', strokeDash=[6, 3], size=2).encode(
            x=alt.X('YearLabel:N', sort=df['YearLabel'].tolist(), title=None),
            y='Fatalities:Q',
        )
        layers.append(trend)

    chart = alt.layer(*layers).properties(
        height=320,
        title=alt.TitleParams(text=title_text or 'Annual fatalities by complete year', color='#000', fontSize=16, anchor='start'),
    ).configure_axis(labelColor='#000', titleColor='#000', tickColor='#000', domainColor='#000'
    ).configure_view(stroke='transparent'
    ).configure(background='white')
    return chart_spec(chart)


@st.cache_data(show_spinner=False, max_entries=128)
def create_altair_chart(
    pivot_complete: pd.DataFrame,
    history_pivot: pd.DataFrame,
    focus_year: int,
    show_focus_trend: bool,
    show_history_trend: bool,
    show_focus_labels: bool,
    show_history_labels: bool,
    title_text: str,
    focus_trend_label: str = 'Current-year trend',
) -> dict:
    """Build the interactive Altair line chart and optional trend layers."""
    tidy = (
        pivot_complete.reset_index()
        .melt(id_vars='Month', var_name='Year', value_name='Fatal Persons')
        .dropna()
    )
    tidy['Year'] = tidy['Year'].astype(int)
    tidy['Month'] = tidy['Month'].astype(int)
    tidy['MonthLabel'] = tidy['Month'].apply(lambda idx: MONTH_LABELS[idx - 1])
    tidy['YearLabel'] = tidy['Year'].astype(str)
    tidy['Marker Shape'] = tidy['Year'].map(
        {year: MARKER_SHAPES[i % len(MARKER_SHAPES)] for i, year in enumerate(sorted(tidy['Year'].unique()))}
    )
    tidy['IsFocus'] = tidy['Year'] == focus_year
    tidy['LineDash'] = tidy['IsFocus'].map({True: 'solid', False: 'dashed'})
    tidy['LineSize'] = tidy['IsFocus'].map({True: 3.0, False: 1.5})
    tidy['LineOpacity'] = tidy['IsFocus'].map({True: 1.0, False: 0.5})
    tidy['PointOpacity'] = tidy['IsFocus'].map({True: 1.0, False: 0.8})
    sorted_years = sorted(tidy['Year'].unique())
    year_domain = [str(year) for year in sorted_years]
    year_range = [
        'black' if year == focus_year else TABLEAU_COLORS[i % len(TABLEAU_COLORS)]
        for i, year in enumerate(sorted_years)
    ]
    base = alt.Chart(tidy).encode(
        x=alt.X(
            'MonthLabel:N',
            title='Month',
            axis=alt.Axis(
                values=MONTH_LABELS,
                labelColor='#000',
                tickColor='#000',
                titleColor='#000',
            ),
            sort=MONTH_LABELS,
        ),
        y=alt.Y(
            'Fatal Persons:Q',
            title='Cumulative Fatalities (Persons)',
            axis=alt.Axis(
                labelColor='#000',
                tickColor='#000',
                titleColor='#000',
            ),
        ),
        tooltip=[
            alt.Tooltip('YearLabel:N', title='Year'),
            alt.Tooltip('MonthLabel:N', title='Month'),
            alt.Tooltip('Fatal Persons:Q', title='Fatalities', format=','),
        ],
    )

    line = base.mark_line().encode(
        detail=alt.Detail('YearLabel:N'),
        strokeDash=alt.StrokeDash(
            'LineDash:N',
            scale=alt.Scale(domain=['solid', 'dashed'], range=[[1, 0], [4, 4]]),
            legend=None,
        ),
        size=alt.Size('LineSize:Q', legend=None),
        opacity=alt.Opacity('LineOpacity:Q', legend=None),
        color=alt.Color(
            'YearLabel:N',
            scale=alt.Scale(domain=year_domain, range=year_range),
            legend=alt.Legend(
                title='Year',
                labelColor='#000',
                titleColor='#000',
                symbolType='stroke',
                symbolStrokeWidth=3,
                columns=alt.ExprRef(expr='width < 350 ? 3 : 6'),
            ),
        ),
    )

    points = base.mark_point(
        filled=True,
        size=80,
        stroke='white',
        strokeWidth=0.8,
    ).encode(
        detail=alt.Detail('YearLabel:N'),
        opacity=alt.Opacity('PointOpacity:Q', legend=None),
        shape=alt.Shape('Marker Shape:N', legend=None),
        color=alt.Color('YearLabel:N', scale=alt.Scale(domain=year_domain, range=year_range), legend=None),
    )

    layers = [line, points]
    trend_frames = []

    if show_focus_trend and focus_year in pivot_complete.columns:
        focus_series = pivot_complete[focus_year].dropna()
        focus_months = sorted(int(month) for month in focus_series.index)
        if len(focus_months) >= 2 and len(focus_series) >= 2:
            focus_df = pd.DataFrame()
            x_vals = np.array(focus_months)
            y_vals = focus_series.loc[x_vals].to_numpy()
            if len(np.unique(x_vals)) >= 2:
                slope, intercept = np.polyfit(x_vals, y_vals, 1)
                x_plot = list(range(min(focus_months), max(focus_months) + 1))
                trend_y = slope * np.array(x_plot) + intercept
                focus_df = pd.DataFrame({'Month': x_plot, 'Fatal Persons': trend_y})
                focus_df = focus_df[focus_df['Fatal Persons'] >= 0]
                if len(focus_df) < 2:
                    focus_df = pd.DataFrame()
            if not focus_df.empty:
                focus_df['MonthLabel'] = focus_df['Month'].round().astype(int).apply(lambda idx: MONTH_LABELS[idx - 1])
                focus_df['Trend line'] = focus_trend_label
                trend_frames.append(focus_df)

    history_columns = [col for col in history_pivot.columns if int(col) != focus_year]
    if show_history_trend and len(history_columns) >= 1:
        hist_months = []
        hist_values = []
        for year in history_columns:
            series = history_pivot[year].dropna()
            if series.empty:
                continue
            for month, value in series.items():
                hist_months.append(month)
                hist_values.append(value)

        if len(hist_months) >= 2 and len(np.unique(hist_months)) >= 2:
            hist_x = np.array(hist_months)
            hist_y = np.array(hist_values)
            slope, intercept = np.polyfit(hist_x, hist_y, 1)
            max_month = int(hist_x.max())
            x_line = np.arange(1, max_month + 1)
            y_line = slope * x_line + intercept
            hist_df = pd.DataFrame({'Month': x_line, 'Fatal Persons': y_line})
            hist_df = hist_df[hist_df['Fatal Persons'] >= 0]
            if len(hist_df) >= 2:
                hist_df['MonthLabel'] = hist_df['Month'].astype(int).apply(lambda idx: MONTH_LABELS[idx - 1])
                hist_df['Trend line'] = 'Historical trend'
                trend_frames.append(hist_df)

    if trend_frames:
        trend_df = pd.concat(trend_frames, ignore_index=True)
        trend_domain = [label for label in ['Current-year trend', 'Report-year trend', 'Focus-year trend', 'Historical trend'] if label in trend_df['Trend line'].unique()]
        trend_color_map = {
            'Current-year trend': 'black',
            'Report-year trend': 'black',
            'Focus-year trend': 'black',
            'Historical trend': '#555555',
        }
        trend_layer = alt.Chart(trend_df).mark_line(
            opacity=0.95,
            size=2,
        ).encode(
            detail=alt.Detail('Trend line:N'),
            x=alt.X('MonthLabel:N', title=None, sort=MONTH_LABELS),
            y='Fatal Persons:Q',
            color=alt.Color(
                'Trend line:N',
                scale=alt.Scale(domain=trend_domain, range=[trend_color_map[label] for label in trend_domain]),
                legend=alt.Legend(
                    title='Trend line',
                    orient='top',
                    labelColor='#000',
                    titleColor='#000',
                    symbolType='stroke',
                    symbolStrokeWidth=3,
                    columns=alt.ExprRef(expr='width < 350 ? 1 : 2'),
                ),
            ),
        )
        layers.append(trend_layer)

    if show_focus_labels:
        focus_label_data = tidy[tidy['Year'] == focus_year].copy()
        if not focus_label_data.empty:
            focus_labels = alt.Chart(focus_label_data).mark_text(
                dy=-12,
                fontWeight='bold',
                fontSize=11,
                color='black',
            ).encode(
                detail=alt.Detail('YearLabel:N'),
                x=alt.X('MonthLabel:N', sort=MONTH_LABELS),
                y='Fatal Persons:Q',
                text=alt.Text('Fatal Persons:Q', format=','),
            )
            layers.append(focus_labels)

    if show_history_labels:
        history_label_data = tidy[tidy['Year'] != focus_year].copy()
        if not history_label_data.empty:
            history_labels = alt.Chart(history_label_data).mark_text(
                dy=-10,
                fontSize=10,
                color='#444',
            ).encode(
                detail=alt.Detail('YearLabel:N'),
                x=alt.X('MonthLabel:N', sort=MONTH_LABELS),
                y='Fatal Persons:Q',
                text=alt.Text('Fatal Persons:Q', format=','),
            )
            layers.append(history_labels)

    chart = alt.layer(*layers).resolve_scale(color='independent').properties(
        height=CHART_HEIGHT,
        title=alt.TitleParams(
            text=title_text,
            color='#000',
            fontSize=20,
            anchor='start',
        ),
    ).configure_view(
        stroke='transparent',
    ).configure_axis(
        gridColor='#d0d0d0',
        gridDash=[3, 3],
        labelColor='#000',
        titleColor='#000',
        tickColor='#000',
        domainColor='#000',
    ).configure_legend(
        titleColor='#000',
        labelColor='#000',
    ).configure(background='white')
    return chart_spec(chart)

@st.cache_data(show_spinner=False)
def compute_annual_totals(data: pd.DataFrame) -> pd.Series:
    """Return annual fatality totals."""
    groups = data.groupby('Year')['Fatal Persons']
    totals = groups.sum(min_count=1)
    totals.loc[groups.count() < groups.size()] = float('nan')
    return totals.sort_index()


@st.cache_data(show_spinner=False)
def compute_monthly_totals_with_rolling(data: pd.DataFrame, through_year: int | None = None) -> pd.DataFrame:
    """Use calendar months, including months with no recorded crashes."""
    through = pd.Period(year=through_year, month=12, freq="M") if through_year else None
    return rolling_monthly_totals(data, through=through)


@st.cache_data(show_spinner=False, max_entries=64)
def compute_period_summary(data: pd.DataFrame, year: int, month: int) -> dict:
    return period_summary(data, year, month)


@st.cache_data(show_spinner=False, max_entries=32)
def compute_monthly_comparison(data: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    return monthly_comparison(data, year, month)


def count_metric(container, label, value, previous=None, reference=None, *, help_text=None):
    delta = change_label(value, previous, reference) if reference else None
    unchanged = value is not None and value == previous and reference is not None
    container.metric(
        label, f"{value:,.0f}" if value is not None else "N/A", None if unchanged else delta,
        delta_color="inverse" if delta and value != previous else "off", help=help_text,
    )
    if unchanged:
        container.caption(f"No change vs {reference}")


def baseline_metric(container, summary):
    baseline = summary['five_year_average']
    gap = summary['baseline_gap']
    percentage = f"{gap / baseline * 100:+.1f}%" if gap is not None and baseline and baseline > 0 else None
    years = summary['baseline_years']
    container.metric(
        "vs prior 5-year average", f"{gap:+,.1f}" if gap is not None else "N/A", percentage,
        delta_color="inverse" if gap else "off",
        help=f"Difference in fatalities from the same months of {years[0]}–{years[-1]}. "
             "The comparison year is excluded. All five years must be available.",
    )
    if baseline is not None:
        container.caption(f"Baseline: {baseline:,.1f} fatalities ({years[0]}–{years[-1]})")
    else:
        missing = ', '.join(str(year) for year in summary['missing_baseline_years'])
        container.caption(f"Missing comparison data: {missing}")


def render_ytd_metrics(summary):
    year, end = summary['year'], summary['end']
    st.subheader(f"YTD scorecard · Jan–{(end).strftime('%b')} {year}")
    fatalities, crashes, baseline = st.columns(3)
    count_metric(fatalities, "YTD fatalities", summary['fatalities'], summary['prior_fatalities'],
                 str(year - 1), help_text="People killed, compared with the same months last year.")
    count_metric(crashes, "YTD fatal crashes", summary['crashes'], summary['prior_crashes'],
                 str(year - 1), help_text="Sum of Fatal Crash in the worksheet, not the number of rows or people.")
    baseline_metric(baseline, summary)
    latest, recent, rolling = st.columns(3)
    count_metric(latest, f"Fatalities in {(end).strftime('%b')}", summary['latest_month'], summary['prior_latest_month'],
                 f"{(end - 12).strftime('%b %Y')}")
    count_metric(recent, "Last 3 months", summary['last_three'], summary['prior_last_three'],
                 "same months last year")
    recent.caption(f"{(end - 2).strftime('%b %Y')}–{(end).strftime('%b %Y')}")
    count_metric(rolling, "Last 12 months", summary['last_twelve'], summary['prior_last_twelve'],
                 "preceding 12 months", help_text="Twelve consecutive calendar months, including zero-crash months.")
    rolling.caption(f"{(end - 11).strftime('%b %Y')}–{(end).strftime('%b %Y')}")
    if summary['rank'] is not None:
        history = summary['historical_totals']
        tie = " (tied)" if summary['ties'] > 1 else ""
        st.caption(f"YTD historical position: {summary['rank']} of {len(history)}{tie}. "
                   "Lowest recorded total ranks 1; every year uses the same months. "
                   "The chart's year slider does not change these comparisons.")


def render_metric_notes(data):
    with st.expander("How these metrics are calculated"):
        st.markdown(
            "Comparisons use the same calendar months in each year. The five-year baseline uses "
            "the five immediately preceding years; the annual five-year rolling average includes "
            "the focus year and four preceding years. Missing whole years or count fields show **N/A**, "
            "not zero. A percentage change from a zero baseline is undefined, so only the count change is shown.\n\n"
            "Within a represented year, a month without a crash record counts as zero. Choose the report month "
            "to match the period covered by your workbook; the latest crash date does not confirm completeness. "
            "All values reflect the supplied worksheet and may change with revisions.\n\n"
            "These are counts for this dataset's roads. A fatality rate per 100 million vehicle-miles "
            "would also require matching traffic-exposure data. "
            "[FHWA measure definitions](https://highways.dot.gov/safety/hsip/spm/safety-performance-measures-fact-sheet)."
        )
        if 'Fatal Crash' in data:
            issues = data.loc[data['Fatal Crash'] > data['Fatal Persons'],
                              ['Date', 'Fatal Crash', 'Fatal Persons']]
            if not issues.empty:
                st.caption(f"Source check: {len(issues)} records have more fatal crashes than fatal persons. "
                           "Review these worksheet entries; the dashboard uses the recorded counts.")
                st.dataframe(issues.reset_index(drop=True), hide_index=True, use_container_width=True)


@st.fragment
def render_year_over_year(processed: pd.DataFrame, data_source: str, output) -> None:
    """Render complete-year comparisons, excluding the partial current year."""
    current_year = pd.Timestamp.today().year
    complete_data = processed[processed['Year'] < current_year].copy()
    if complete_data.empty:
        st.warning(f"No complete years are available before {current_year}.")
        return

    complete_years = sorted(int(year) for year in complete_data['Year'].unique())
    min_year, max_year = complete_years[0], complete_years[-1]
    default_start = 2015 if min_year <= 2015 <= max_year else min_year
    st.caption(f"Source: `{Path(data_source).name}`")
    st.header("Complete Years")
    if min_year == max_year:
        start_year = end_year = min_year
        st.caption(f"Available year: {min_year}")
    else:
        start_year, end_year = st.slider(
            "Year range", min_year, max_year, (default_start, max_year), key="yoy_year_range",
        )
    year_options = [year for year in complete_years if start_year <= year <= end_year]
    if not year_options:
        with output.container():
            st.info("No source records are available in that year range.")
        return
    focus_year = st.selectbox(
        "Focus year (highlighted)",
        list(reversed(year_options)),
        index=0,
        key="yoy_focus_year",
    )
    show_history_trend = st.checkbox(
        "Show historical trend line for selected years",
        value=True,
        key="yoy_history_trend",
    )
    show_focus_trend = st.checkbox(
        "Show focus-year trend line",
        value=True,
        key="yoy_focus_trend",
    )
    st.header("Labels")
    label_mode = st.selectbox(
        "Value label mode",
        ["None", "Focus year", "Historical years", "All"],
        index=0,
        key="yoy_label_mode",
    )
    show_focus_labels = label_mode in {"Focus year", "All"}
    show_history_labels = label_mode in {"Historical years", "All"}

    with output.container():
        complete_data = complete_data[(complete_data['Year'] >= start_year) & (complete_data['Year'] <= end_year)].copy()
        complete_years = sorted(int(year) for year in complete_data['Year'].unique())
        st.markdown(
            f"Showing complete years **{start_year}–{end_year}**. "
            f"The partial current year ({current_year}) is excluded from this view. "
            f"Focus year: **{focus_year}**."
        )

        annual_totals = compute_annual_totals(complete_data)
        summary = compute_period_summary(processed, focus_year, 12)
        fatalities, crashes, baseline, rolling_average = st.columns(4)
        count_metric(fatalities, f"Fatalities ({focus_year})", summary['fatalities'],
                     summary['prior_fatalities'], str(focus_year - 1))
        count_metric(crashes, "Fatal crashes", summary['crashes'], summary['prior_crashes'], str(focus_year - 1))
        baseline_metric(baseline, summary)
        average = summary['five_year_annual_average']
        previous_average = summary['five_year_average']
        delta = change_label(average, previous_average, "previous window")
        if delta:
            delta = delta.split(' vs ')[0]
        rolling_average.metric(
            "5-year rolling average", f"{average:,.1f}" if average is not None else "N/A", delta,
            delta_color="inverse" if delta and average != previous_average else "off",
            help="Average annual fatalities over five consecutive years, including the focus year. "
                 "All five years must be available.",
        )
        rolling_average.caption(f"{focus_year - 4}–{focus_year}; compared with {focus_year - 5}–{focus_year - 1}")
        rank = annual_totals.rank(method='min').get(focus_year)
        if pd.notna(rank):
            st.caption(f"Selected-range position: {int(rank)} of {annual_totals.count()} (lowest total ranks 1). "
                       "Prior-year and five-year comparisons use all source years, even outside the chart range.")

        complete_pivot = build_cumulative_table(complete_data, start_year, end_year, cutoff_month=12)
        if not complete_pivot.empty:
            line_years = [year for year in complete_years
                          if year in complete_pivot.columns and pd.notna(annual_totals.get(year))]
            pivot_complete = complete_pivot.loc[:, line_years]
            line_chart = create_altair_chart(
                pivot_complete,
                pivot_complete,
                focus_year,
                show_focus_trend,
                show_history_trend,
                show_focus_labels,
                show_history_labels,
                title_text=f"Year-over-year cumulative fatalities ({start_year}–{end_year}) — Focus {focus_year}",
                focus_trend_label='Focus-year trend',
            )
            st.vega_lite_chart(
                line_chart,
                use_container_width=True,
                key=(
                    f"yoy_line_{start_year}_{end_year}_{focus_year}_"
                    f"{int(show_focus_trend)}_{int(show_history_trend)}_"
                    f"{int(show_focus_labels)}_{int(show_history_labels)}"
                ),
            )

        st.vega_lite_chart(
            create_annual_totals_chart(annual_totals, f"Annual fatalities by complete year ({start_year}–{end_year})"),
            use_container_width=True,
        )
        st.vega_lite_chart(
            create_ranking_bar_chart(annual_totals, focus_year, f"Complete-year ranking ({start_year}–{end_year})"),
            use_container_width=True,
        )

        avg_df = compute_monthly_average_from_pivot(complete_pivot)
        if not avg_df.empty:
            st.vega_lite_chart(
                create_average_bar_chart(avg_df, f"Average monthly fatalities across complete years ({start_year}–{end_year})"),
                use_container_width=True,
            )

        monthly_totals = compute_monthly_totals_with_rolling(processed, through_year=end_year)
        monthly_totals = monthly_totals[monthly_totals['Year'].between(start_year, end_year)]
        st.vega_lite_chart(
            create_rolling_chart(monthly_totals[['Date', 'Rolling12']].dropna(), f"12-month rolling fatalities through {end_year}"),
            use_container_width=True,
        )

        with st.expander("Show complete-year totals"):
            st.dataframe(
                annual_totals.rename("Fatalities").astype(int).reset_index(),
                use_container_width=True,
            )
        render_metric_notes(processed)


@st.fragment
def render_ytd_chart(processed: pd.DataFrame, data_source: str, chart_output, table_output,
                     report_year: int, report_cutoff_month: int) -> None:
    """Rerun only the selected-year chart, controls, and table."""
    years = sorted(int(year) for year in processed['Year'].unique() if year <= report_year)
    min_year, max_year = years[0], years[-1]
    default_start = 2015 if min_year <= 2015 <= max_year else min_year
    focus_year = report_year
    report_cutoff_label = MONTH_LABELS[report_cutoff_month - 1]
    latest_data_label = format_latest_data_date(processed)
    slider_max_year = max(max_year, report_year)
    default_end = min(slider_max_year, report_year)

    st.caption(f"Source: `{Path(data_source).name}`")
    st.header("Years")
    if min_year == slider_max_year:
        start_year = end_year = min_year
        st.caption(f"Available year: {min_year}")
    else:
        start_year, end_year = st.slider(
            "Year range", min_year, slider_max_year, (default_start, default_end),
        )
    show_history_trend = st.checkbox(
        "Show historical trend line for selected years",
        value=True,
        key="history_trend",
    )

    st.header("Report Year")
    st.caption(f"Highlighted year: **{focus_year}**")
    show_focus_trend = st.checkbox("Show report-year trend line", value=True, key="focus_trend")

    st.header("Labels")
    label_mode = st.selectbox(
        "Value label mode",
        ["None", "Report year", "Historical years", "All"],
        index=0,
    )
    show_focus_labels = label_mode in {"Report year", "All"}
    show_history_labels = label_mode in {"Historical years", "All"}

    with chart_output.container():
        slider_years = [year for year in years if start_year <= year <= end_year]
        display_years = sorted(set(slider_years + [focus_year]))
        pivot_span_start, pivot_span_end = display_years[0], display_years[-1]
        chart_cutoff_month = report_cutoff_month
        chart_cutoff_label = report_cutoff_label

        pivot_full = build_cumulative_table(processed, pivot_span_start, pivot_span_end, cutoff_month=chart_cutoff_month)
        if pivot_full.empty:
            st.warning("Not enough data to build the visualization. Try adjusting the selected years.")
            st.stop()
        pivot_complete = pivot_full.loc[:, [col for col in display_years if col in pivot_full.columns]]
        valid_years = compute_period_summary(processed, report_year, report_cutoff_month)['historical_totals']
        pivot_complete = pivot_complete.loc[:, [year for year in pivot_complete if year in valid_years]]
        ytd_history_pivot = build_cumulative_table(processed, years[0], report_year, cutoff_month=report_cutoff_month)
        ytd_history_pivot = ytd_history_pivot.loc[:, [year for year in ytd_history_pivot if year in valid_years]]
        if ytd_history_pivot.empty:
            ytd_history_pivot = pivot_complete.copy()

        displayed_text = ", ".join(str(year) for year in pivot_complete.columns)
        st.markdown(
            f"Showing {len(pivot_complete.columns)} year(s): **{displayed_text}** through **{chart_cutoff_label}** "
            f"(report year {focus_year}, slider {start_year}–{end_year})."
        )

        st.caption(f"Latest record in source data: **{latest_data_label}**.")

        comparison = annual_ytd_comparison(processed, report_year, report_cutoff_month)
        comparison = comparison[comparison['Year'].isin(display_years)]
        report_total = valid_years.get(report_year)
        st.subheader('How fatalities through the reporting month compare with past years')
        st.markdown(
            f"Through **{pd.Period(year=report_year, month=report_cutoff_month, freq='M').strftime('%B %Y')}**, "
            f"there were **{report_total:,.0f} fatalities**. "
            '<span style="background-color:#d9a2f2;color:#222;padding:0 3px">Light purple</span> '
            f'shows January through {pd.Timestamp(2000, report_cutoff_month, 1):%B} in each year. '
            '<span style="background-color:#7e4ea5;color:white;padding:0 3px">Dark purple</span> '
            'shows the rest of each past year. End labels show annual totals; '
            'the report year shows only its year-to-date total.',
            unsafe_allow_html=True,
        )
        st.vega_lite_chart(
            create_ytd_comparison_chart(
                comparison, f'Annual fatalities — YTD through {report_cutoff_label} {report_year}',
            ), use_container_width=True, key=f'ytd_comparison_{start_year}_{end_year}_{report_year}_{report_cutoff_month}',
        )
        if comparison.loc[comparison['Year'] < report_year, 'Annual'].isna().any():
            st.caption('Past years with missing annual counts show only their known YTD total, labeled YTD.')

        history_pivot = pivot_complete if len(pivot_complete.columns) > 1 else ytd_history_pivot

        chart = create_altair_chart(
            pivot_complete,
            history_pivot,
            focus_year,
            show_focus_trend,
            show_history_trend,
            show_focus_labels,
            show_history_labels,
            focus_trend_label="Report-year trend",
            title_text=f"Year-to-Date Fatalities ({start_year}–{end_year}) — Report Year {focus_year}",
        )
        chart_key = (
            f"ytd_chart_{start_year}_{end_year}_{focus_year}_{chart_cutoff_month}_"
            f"{int(show_focus_trend)}_{int(show_history_trend)}_"
            f"{int(show_focus_labels)}_{int(show_history_labels)}"
        )
        st.vega_lite_chart(chart, use_container_width=True, key=chart_key)

    with table_output.container():
        with st.expander("Show cumulative table"):
            formatted = pivot_complete.round(0).fillna(0).astype(int)
            st.dataframe(formatted, use_container_width=True)


def main():
    st.html("""
        <style>
        /* Metric deltas otherwise truncate in tablet columns. */
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricDelta"] > div {
            white-space: normal;
            overflow-wrap: anywhere;
            overflow: visible;
            text-overflow: clip;
        }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
            [data-testid="stMain"] h1 { font-size: 2rem; }
        }
        @media (pointer: coarse) {
            [data-testid="stSidebarCollapsedControl"] button,
            [data-testid="stSidebarCollapseButton"] button {
                min-width: 44px;
                min-height: 44px;
            }
            [data-testid="stCheckbox"] label,
            [data-testid="stRadio"] label { min-height: 44px; }
        }
        </style>
    """)
    st.title("Traffic Fatalities Dashboard")
    st.caption("Review current year-to-date fatality trends and complete year-over-year comparisons.")

    try:
        df_raw, data_source = load_dataframe()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    processed = preprocess_crash_data(df_raw)
    processed = processed[processed['Year'] > 2008].copy()
    if processed.empty:
        st.error("No valid crash summaries after 2008 were detected in the provided file.")
        st.stop()

    with st.sidebar:
        st.header("View")
        view = st.radio(
            "Dashboard view",
            ["YTD Dashboard", "Year Over Year"],
            index=0,
            key="dashboard_view",
        )
    if view == "Year Over Year":
        output = st.empty()
        with st.sidebar:
            render_year_over_year(processed, data_source, output)
        return

    with st.sidebar:
        last_complete_month = pd.Timestamp.today().to_period('M') - 1
        report_period = st.selectbox(
            "Report through", [last_complete_month - offset for offset in range(24)],
            format_func=lambda period: period.strftime('%b %Y'), key="report_period",
            help="Choose the latest completed month covered by the workbook. "
                 "Changing this reporting period refreshes the scorecard and charts.",
        )
    report_year, report_cutoff_month = report_period.year, report_period.month
    report_cutoff_label = MONTH_LABELS[report_cutoff_month - 1]
    summary = compute_period_summary(processed, report_year, report_cutoff_month)
    render_ytd_metrics(summary)
    if summary['fatalities'] is None:
        st.info("This reporting period has missing fatality counts or no represented source year. "
                "Choose a period covered by your workbook.")
        render_metric_notes(processed)
        return
    chart_output = st.empty()

    index_df = compute_monthly_comparison(processed, report_year, report_cutoff_month)
    if index_df['IndexValue'].notna().any():
        index_chart = create_index_chart(
            index_df, title_text=f"Monthly fatalities / prior 5-year average ({report_year}, Jan–{report_cutoff_label})",
        )
        st.vega_lite_chart(index_chart, use_container_width=True)
        if index_df['IndexValue'].isna().any():
            st.caption("Months with a zero or unavailable five-year baseline have no defined index.")
    else:
        st.info("The monthly index needs five preceding years and a nonzero baseline.")

    year_totals_ytd = pd.Series(summary['historical_totals'], name='Fatal Persons').rename_axis('Year')
    ranking_chart = create_ranking_bar_chart(
        year_totals_ytd, report_year,
        title_text=f"Recorded fatalities through {report_cutoff_label} (report year {report_year})",
    )
    st.vega_lite_chart(ranking_chart, use_container_width=True)
    table_output = st.empty()
    render_metric_notes(processed)
    with st.sidebar:
        render_ytd_chart(processed, data_source, chart_output, table_output,
                         report_year, report_cutoff_month)


if __name__ == "__main__":
    main()
