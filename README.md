# Traffic Fatalities Dashboard

## Monthly update

1. Replace `Fatals.xlsx` in this folder with the new monthly workbook, keeping that filename.
2. Finish saving or copying the workbook, then open or refresh the dashboard.

The dashboard automatically exports the **Crash Summaries** table to `Fatals.csv`
before loading it. All rows are included, even if Excel filters or hides them.
The column order, blank rows, and month/day/year dates are preserved. The table's
sum/count totals are recalculated using every data row, so saved filters cannot
leave incorrect totals in the CSV. The workbook itself is only read.

Exports use UTF-8 with a BOM so Excel can display punctuation correctly.
An unchanged workbook does not rewrite the CSV. A small ignored
`.Fatals.csv.export.json` file tracks file contents, so replacing the workbook
also works when the copied file has an older timestamp. Deleting that tracking
file simply causes another export.

Year range, trend, and label controls update only their dashboard section.
Changing these controls does not reread the monthly workbook. A browser refresh
still checks for a replacement workbook and updates the CSV as described above.
Chart definitions are cached by their data and options, and each chart layer
includes its own data to avoid blank charts during updates.

## Phones and tablets

Both views resize charts when the screen width or orientation changes. Chart
titles wrap, year legends sit below the plots, and trend legends sit above them.
KPI cards stack on phones; longer comparisons wrap within tablet columns.
On small screens, tap the arrow at the top left to open the view, reporting
month, year range, and label controls. Wide data tables scroll within the table.

## Scorecards

The YTD view shows fatalities, fatal crashes, the difference from the prior
five-year average, the latest month's fatalities, the last three months, and
the last twelve months. Comparisons use matching periods; decreases are green
and increases are red. Historical position uses the same YTD months in every
represented year.

Choose **Report through** to match the latest completed month in your workbook.
It defaults to the last completed calendar month and allows the past 24 months.
The latest crash date alone cannot establish data completeness. Changing the
report month updates the scorecard and charts; changing the chart's year range
keeps the YTD scorecard fixed.

The YTD view also compares annual fatalities using horizontal purple bars.
Light purple shows fatalities through the selected reporting month in every
year; dark purple shows the remainder of each past year. End labels show past
annual totals and the report year's YTD total. The chart follows the year range
and always includes the report year. Missing annual counts leave only the known
YTD portion, explicitly labeled YTD; years with unknown YTD counts are omitted.

The complete-year view includes fatalities, fatal crashes, a comparison with
the prior five years, and a five-year average including the focus year. Its
comparison periods use all available source history even outside the selected
chart range. Rolling totals include zero-crash calendar months, and the chart
uses preceding-year data to calculate the first visible rolling window.

Five-year comparisons require all five immediately preceding years. Missing
count fields or whole source years produce **N/A**; percentages and monthly
indices with a zero denominator are left undefined. Within a represented year,
months with no records count as zero. The **How these metrics are calculated**
expander explains the definitions and flags records with more fatal crashes
than fatal persons for review. Counts always reflect the worksheet values.

No traffic-exposure rate or target has been assumed. Rates would require VMT
covering the same roads and period; an adopted target can be added when supplied.

The export runs when the dashboard opens or reruns; no background service is
required. Refresh an already open browser tab after replacing the workbook.
If only `Fatals.csv` is present, the dashboard can still use it directly.

If an export fails, the dashboard displays the error and the previous CSV is
preserved. Finish saving/copying the workbook, close the CSV if Excel has it
locked, and refresh again. Data formulas must have saved results from Excel;
the exporter recalculates only the table's sum/count totals.

## Run locally

Use a Python environment with the packages in `requirements.txt` installed:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m streamlit run Year-to-DateFatals.py
```

To export without opening the dashboard:

```powershell
py -3.13 export_fatals.py
```

Use your Python version in place of `-3.13` if necessary. The exporter defaults
to this script's folder, regardless of the terminal's current directory.

Run the export regression checks with:

```powershell
py -3.13 -m unittest discover -s tests -v
```

An optional real-browser check exercises both year sliders, checks JavaScript
errors, and prints update timings. It needs Playwright and its Chromium browser:

```powershell
py -3.13 scripts/benchmark_dashboard.py
```

The mobile check exercises both views in Chromium and WebKit at 320, 375, 390,
and 768 pixels wide, including touch controls and rotation to landscape. It
checks chart rendering, page overflow, KPI truncation, tables, and browser errors.
These are browser emulations, not physical iPhone or Android device tests.

```powershell
py -3.13 -m playwright install chromium webkit
py -3.13 scripts/check_mobile.py
# Optional screenshots of scorecards and complete chart canvases:
py -3.13 scripts/check_mobile.py --screenshots "$env:TEMP/fatal-mobile-check"
```
