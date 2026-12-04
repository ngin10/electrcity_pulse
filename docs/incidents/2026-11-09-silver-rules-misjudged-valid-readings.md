# Incident: three silver rules misjudged valid readings

| | |
|---|---|
| **Date** | 9 November 2026, the first full run of the lakehouse (a three-year backfill) |
| **Severity** | Data quality: valid rows quarantined, plus a warning so noisy it hid real problems. No data lost |
| **Sources** | Elexon FUELHH, Elexon AGWS and DGWS (wind and solar), Carbon Intensity API |
| **Fix** | Commit [`e788cf4`](https://github.com/ngin10/electrcity_pulse/commit/e788cf4), the same day |
| **Status** | Resolved, each case covered by a regression test |

## Summary

The silver rules were written from a few days of sample responses. The first run over three years of real data
showed that three of them didn't match what the sources legitimately send:

| Source | Rule (before) | What it did to valid data | Why the data was valid |
|---|---|---|---|
| FUELHH | Warn `negative_generation` for any negative value except interconnectors | Raised a warning on 30,113 periods, so the warning was almost pure noise | Pumped storage (PS) is negative while pumping water uphill. That is normal operation |
| AGWS / DGWS | Reject `quantity_implausible` outside 0 to 50,000 MW | Quarantined small negative offshore wind readings (e.g. -38.5 MW on 10 May 2024) | Idle wind farms draw a little power for their own equipment |
| Carbon Intensity | `forecast_gco2_kwh` required | Quarantined half-hours that had an actual value but no forecast (seen in January 2025) | Either value is usable; only a row with neither is useless |

## Detect

Nothing was silently dropped, because of how silver is built:

- Every row that fails a hard rule goes to `silver.rejected` with all its reasons and the record as received.
- `silver.rejected_summary` counts rejections per source, landing day and reason.
- The daily job's health task fails on new rejections.

> **TO FILL IN before sharing:** how you noticed. For example: the health task failed; you were reading
> `rejected_summary`; or the warning counts looked too high. Add the rejected row counts for AGWS and Carbon
> Intensity if you still have them. Delete this note.

A pattern to look for: when many rows fail on just a few reasons, the rule is usually wrong, not the data.
Real data errors are spread across many reasons.

## Diagnose

For each reason, I looked at the quarantined records themselves (kept as received), and checked them against
how the grid works:

1. **`negative_generation`**: every flagged FUELHH row was fuel type PS. Pumped storage reports negative MW
   while it pumps, which it does most nights.
2. **`quantity_implausible`**: the rejected AGWS values were small negatives on offshore wind, a few tens of MW.
   That is idle turbines' own consumption, not a meter fault. A genuine error would be far outside any
   physical range.
3. **Carbon Intensity**: the rejected half-hours had `actual` but no `forecast`. The rule treated a missing
   forecast as a broken record, but the actual value is the more useful of the two.

## Fix

Commit `e788cf4`, in `databricks/src/pulse/sources.py`:

- PS is exempt from `negative_generation`, like interconnectors. The warning now fires only for fuels that
  should never be negative.
- AGWS and DGWS accept values down to -500 MW. Negatives are kept with a `negative_quantity` warning. Only values
  outside -500 to 50,000 MW are rejected.
- Carbon Intensity needs a forecast **or** an actual. A new hard rule, `no_intensity_value`, rejects only rows
  with neither, and a missing forecast is a `forecast_missing` warning.

Recovery: silver is rebuilt from bronze, which is raw and append-only, so a full refresh of the silver pipeline
brings the quarantined rows back. Nothing had to be fetched again.

## Prevent

- **A regression test per case** (`databricks/tests/test_silver_sources.py`): pumped storage pumping is not
  flagged; -38.5 MW offshore wind is kept but -5,000 MW is rejected; actual-only carbon intensity is kept.
  CI runs them on every pull request, so the old rules can't come back unnoticed.
- **Hard versus soft rules**: unusual but physically possible values are now warnings that keep the row. Only
  values that can't be real readings are rejected.
- **Rules come from the domain, then the data**: new sources get their rules checked against the full history
  before they are trusted, not just against a sample.
- **Monitoring the result, not only the rules**: per-source freshness SLAs and completeness checks in the daily
  health task (`databricks/src/pulse/data_freshness.py`), so a rule that empties a table is caught as stale data,
  even if no single rejection looks alarming.

## What I learned

A data-quality rule is a claim about the world, and it needs the same evidence as any other claim. The
quarantine table turned what could have been silent data loss into a one-day fix: keep the rejected record
and every reason, and a wrong rule is easy to find.
