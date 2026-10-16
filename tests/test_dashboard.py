from __future__ import annotations

import importlib.util
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import altair as alt
import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "Year-to-DateFatals.py"
module_spec = importlib.util.spec_from_file_location("fatal_dashboard", APP_PATH)
dashboard = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(dashboard)


def inline_rows(spec):
    """Find the data used by all layers, including optional labels and trends."""
    rows = []
    if isinstance(spec, dict):
        if "data" in spec:
            assert "name" not in spec["data"], "Chart still depends on an external dataset"
            rows.extend(spec["data"].get("values", []))
        assert "datasets" not in spec, "Chart still sends separate named datasets"
        for key, value in spec.items():
            if key != "data":
                rows.extend(inline_rows(value))
    elif isinstance(spec, list):
        for value in spec:
            rows.extend(inline_rows(value))
    return rows


class ChartTests(unittest.TestCase):
    def setUp(self):
        self.pivot = pd.DataFrame(
            {2024: [1.0, 3.0, 4.0], 2025: [2.0, 2.0, 5.0], 2026: [1.0, 1.0, 3.0]},
            index=pd.Index([1, 2, 3], name="Month"),
        )
        dashboard.create_altair_chart.clear()

    def test_every_trend_and_label_combination_is_valid_with_correct_values(self):
        for options in itertools.product([False, True], repeat=4):
            with self.subTest(options=options):
                spec = dashboard.create_altair_chart(
                    self.pivot, self.pivot, 2026, *options, "Test chart",
                )
                # Validate in tests instead of doing expensive schema checks on
                # every slider interaction in production.
                alt.LayerChart.from_dict(spec, validate=True)
                rows = inline_rows(spec)
                actual = {(row["Year"], row["Month"]): row["Fatal Persons"]
                          for row in rows if "Year" in row}
                expected = {(year, month): self.pivot.loc[month, year]
                            for year in self.pivot for month in self.pivot.index}
                self.assertEqual(actual, expected)
                self.assertEqual(len(spec["layer"]), 2 + int(any(options[:2])) + sum(options[2:]))

    def test_chart_cache_reuses_specs_but_refreshes_changed_data(self):
        args = (self.pivot, self.pivot, 2026, True, True, False, False, "Cache test")
        original = dashboard.create_altair_chart(*args)
        with patch.object(dashboard, "chart_spec", side_effect=AssertionError("Unnecessary chart rebuild")):
            cached = dashboard.create_altair_chart(*args)
        self.assertEqual(original, cached)
        # A caller mutating a returned spec must not damage the cached result.
        cached.clear()
        self.assertEqual(dashboard.create_altair_chart(*args), original)
        changed = self.pivot.copy()
        changed.loc[3, 2026] = 8
        updated = dashboard.create_altair_chart(changed, changed, *args[2:])
        self.assertNotEqual(updated, original)
        self.assertIn(8, [row["Fatal Persons"] for row in inline_rows(updated)
                          if row.get("Year") == 2026 and row.get("Month") == 3])

    def test_supporting_charts_and_empty_states_have_valid_specs(self):
        totals = pd.Series({2024: 4.0, 2025: 5.0}, name="Fatal Persons").rename_axis("Year")
        average = dashboard.compute_monthly_average_from_pivot(self.pivot)
        index = pd.DataFrame({"MonthLabel": ["Jan", "Feb"], "Observed": [1, 2],
                              "Expected": [2, 2], "IndexValue": [0.5, 1.0]})
        rolling = pd.DataFrame({"Date": pd.to_datetime(["2025-04-01", "2025-05-01"]),
                                "Rolling12": [30.0, 31.0]})
        comparison = pd.DataFrame({'Year': [2024, 2025], 'YTD': [3, 4], 'Annual': [5, None],
                                   'DisplayTotal': [5, 4], 'TotalLabel': ['5', '4']})
        for function, data in [
            (dashboard.create_ytd_comparison_chart, comparison),
            (dashboard.create_average_bar_chart, average),
            (dashboard.create_index_chart, index),
            (dashboard.create_rolling_chart, rolling),
            (dashboard.create_annual_totals_chart, totals),
        ]:
            for selected in [data, data.iloc[:0]]:
                with self.subTest(chart=function.__name__, empty=selected.empty):
                    spec = function(selected, "Test chart")
                    (alt.LayerChart if "layer" in spec else alt.Chart).from_dict(spec, validate=True)
                    inline_rows(spec)
        for selected in [totals, totals.iloc[:0]]:
            spec = dashboard.create_ranking_bar_chart(selected, 2025, "Rank")
            alt.Chart.from_dict(spec, validate=True)
            inline_rows(spec)


class DashboardTests(unittest.TestCase):
    def test_range_updates_keep_totals_and_table_consistent(self):
        current_year = (pd.Timestamp.today().to_period('M') - 1).year
        # Keep this regression independent of the user's monthly workbook.
        data = pd.DataFrame({
            "Date": [f"1/1/{current_year - 2}", f"2/1/{current_year - 2}",
                     f"1/1/{current_year - 1}", f"2/1/{current_year - 1}",
                     f"1/1/{current_year}", f"2/1/{current_year}"],
            "Fatal Persons": [1, 2, 3, 4, 2, 1],
        })
        # AppTest executes the production entry point with only its input reader
        # replaced, exercising sidebar controls, charts, and the displayed table.
        source = APP_PATH.read_text(encoding="utf-8")
        source = source.replace('if __name__ == "__main__":',
                                'def load_dataframe():\n    return pd.DataFrame(' + repr(data.to_dict("list")) + '), "fixture.csv"\n\nif __name__ == "__main__":')
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        fixture_app = Path(directory.name) / "dashboard.py"
        fixture_app.write_text(source, encoding="utf-8")
        app = AppTest.from_file(fixture_app).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        original_metrics = [(metric.label, metric.value) for metric in app.metric]
        app.slider[0].set_value((current_year - 1, current_year)).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([(metric.label, metric.value) for metric in app.metric], original_metrics)
        self.assertEqual(list(app.dataframe[0].value.columns), [current_year - 1, current_year])
        report_control = next(control for control in app.selectbox if control.key == 'report_period')
        report_control.set_value(pd.Period(year=current_year - 1, month=12, freq='M')).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "7")
        app.sidebar.radio[0].set_value("Year Over Year").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        app.slider[0].set_value((current_year - 1, current_year - 1)).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertIn('+4 (+133.3%)', app.metric[0].delta)
        app.slider[0].set_value((current_year - 2, current_year - 2)).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "3")
        self.assertEqual(app.dataframe[0].value["Year"].tolist(), [current_year - 2])


if __name__ == "__main__":
    unittest.main()
