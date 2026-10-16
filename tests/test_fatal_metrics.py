from __future__ import annotations

import unittest

import pandas as pd

from fatal_metrics import annual_ytd_comparison, change_label, monthly_comparison, monthly_counts, period_summary, rolling_monthly_totals


def records(rows):
    frame = pd.DataFrame(rows, columns=['Date', 'Fatal Persons', 'Fatal Crash'])
    frame['Date'] = pd.to_datetime(frame['Date'])
    return frame


class MetricTests(unittest.TestCase):
    def test_annual_comparison_matches_months_and_excludes_report_year_future_records(self):
        data = records([('2024-02-29', 2, 1), ('2024-03-01', 3, 1),
                        ('2025-02-28', 4, 1), ('2025-03-01', 20, 1), ('2026-01-01', 99, 1)])
        comparison = annual_ytd_comparison(data, 2025, 2).set_index('Year')
        self.assertEqual(comparison.index.tolist(), [2024, 2025])
        self.assertEqual(comparison['YTD'].tolist(), [2, 4])
        self.assertEqual(comparison['DisplayTotal'].tolist(), [5, 4])
        self.assertTrue(pd.isna(comparison.loc[2025, 'Annual']))
        december = annual_ytd_comparison(data, 2025, 12).set_index('Year')
        self.assertEqual(december.loc[2024, 'YTD'], december.loc[2024, 'Annual'])
        self.assertEqual(december.loc[2025, 'DisplayTotal'], 24)

    def test_annual_comparison_keeps_unknown_counts_distinct_from_zero(self):
        data = records([('2021-01-01', None, 1), ('2023-01-01', 2, 1),
                        ('2023-12-01', None, 1), ('2024-12-01', 3, 1), ('2025-01-01', 0, 0)])
        comparison = annual_ytd_comparison(data, 2025, 2).set_index('Year')
        self.assertEqual(comparison.index.tolist(), [2023, 2024, 2025])
        self.assertTrue(pd.isna(comparison.loc[2023, 'Annual']))
        self.assertEqual(comparison.loc[2023, 'TotalLabel'], '2 YTD')
        self.assertEqual(comparison.loc[2024, 'YTD'], 0)
        self.assertEqual(comparison.loc[2024, 'Annual'], 3)
        self.assertEqual(comparison.loc[2025, 'TotalLabel'], '0')
        self.assertTrue(annual_ytd_comparison(data.iloc[:0], 2025, 2).empty)

    def test_rolling_year_includes_zero_months_and_excludes_thirteenth_month(self):
        data = records([('2024-01-01', 7, 1), ('2025-01-01', 2, 1), ('2025-12-01', 3, 1)])
        monthly = rolling_monthly_totals(data)
        self.assertEqual(len(monthly), 24)
        self.assertTrue(monthly['Rolling12'].iloc[:11].isna().all())
        self.assertEqual(monthly.loc[monthly.Date == '2025-01-01', 'Rolling12'].iloc[0], 2)
        self.assertEqual(monthly['Rolling12'].iloc[-1], 5)
        summary = period_summary(data, 2025, 12)
        self.assertEqual(summary['last_twelve'], 5)
        self.assertEqual(summary['prior_last_twelve'], 7)

    def test_baseline_uses_exact_prior_five_years_and_matching_months(self):
        data = records([(f'{year}-01-01', value, 1) for year, value in
                        [(2019, 999), (2020, 2), (2021, 4), (2022, 6), (2023, 8), (2024, 10), (2025, 100), (2026, 999)]]
                       + [('2024-12-01', 99, 1)])
        summary = period_summary(data, 2025, 8)
        self.assertEqual(summary['five_year_average'], 6)
        self.assertEqual(summary['fatalities'], 100)
        self.assertEqual(summary['prior_fatalities'], 10)
        self.assertEqual(summary['baseline_gap'], 94)
        self.assertEqual(summary['crashes'], 1)
        self.assertNotIn(2026, summary['historical_totals'])

    def test_missing_baseline_year_is_unknown_not_zero_or_an_older_year(self):
        data = records([(f'{year}-01-01', 1, 1) for year in [2019, 2020, 2021, 2023, 2024, 2025]])
        summary = period_summary(data, 2025, 8)
        self.assertIsNone(summary['five_year_average'])
        self.assertEqual(summary['missing_baseline_years'], [2022])
        self.assertNotIn(2022, summary['historical_totals'])
        self.assertTrue(monthly_counts(data).loc['2022-01':'2022-12', 'Fatal Persons'].isna().all())

    def test_zero_baseline_has_no_index_and_no_infinite_percentage(self):
        data = records([(f'{year}-01-01', 1, 1) for year in range(2020, 2026)] + [('2025-02-01', 2, 1)])
        comparison = monthly_comparison(data, 2025, 3)
        self.assertEqual(comparison.iloc[0]['IndexValue'], 1)
        self.assertEqual(comparison.iloc[1]['Observed'], 2)
        self.assertEqual(comparison.iloc[1]['Expected'], 0)
        self.assertTrue(pd.isna(comparison.iloc[1]['IndexValue']))
        self.assertTrue(pd.isna(comparison.iloc[2]['IndexValue']))
        self.assertEqual(change_label(2, 0, '2024'), '+2 vs 2024')
        self.assertIsNone(change_label(2, None, '2024'))

    def test_recent_windows_cross_year_boundaries(self):
        data = records([('2023-11-01', 1, 1), ('2023-12-01', 2, 1), ('2024-01-01', 3, 1),
                        ('2024-11-01', 4, 1), ('2024-12-01', 5, 1), ('2025-01-01', 6, 1),
                        ('2025-02-01', 100, 1)])
        summary = period_summary(data, 2025, 1)
        self.assertEqual(summary['last_three'], 15)
        self.assertEqual(summary['prior_last_three'], 6)
        self.assertEqual(summary['fatalities'], 6)
        self.assertEqual(summary['latest_month'], 6)

    def test_missing_counts_are_unavailable_even_when_other_rows_are_known(self):
        data = records([('2024-01-01', 1, 1), ('2025-01-01', 2, 1), ('2025-01-02', None, None)])
        summary = period_summary(data, 2025, 2)
        self.assertIsNone(summary['fatalities'])
        self.assertIsNone(summary['crashes'])
        self.assertIsNone(summary['rank'])
        summary = period_summary(data.drop(columns='Fatal Crash'), 2024, 2)
        self.assertIsNone(summary['crashes'])

    def test_annual_rolling_average_includes_focus_year(self):
        data = records([(f'{year}-01-01', year - 2019, 1) for year in range(2020, 2026)])
        summary = period_summary(data, 2025, 12)
        self.assertEqual(summary['five_year_average'], 3)
        self.assertEqual(summary['five_year_annual_average'], 4)

    def test_tied_ranks_use_lowest_count_first(self):
        data = records([('2023-01-01', 4, 1), ('2024-01-01', 2, 1), ('2025-01-01', 2, 1)])
        summary = period_summary(data, 2025, 8)
        self.assertEqual(summary['rank'], 1)
        self.assertEqual(summary['ties'], 2)
        self.assertEqual(change_label(10, 14, '2025'), '-4 (-28.6%) vs 2025')


if __name__ == '__main__':
    unittest.main()
