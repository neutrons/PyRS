# Deferred defects

Defects in the PyRS codebase that were found and reproduced, but deliberately not fixed in the change
that found them. Each PR's commit message lists the ones it found, under "Defects recorded, not fixed".

One line per defect: its number, the date it was found, and enough of a description to identify it.
Numbers are never reused. When a defect is fixed, mark its line fixed rather than deleting it.

The numbers are shared with the `next` branch, whose file holds the other entries, so this list has gaps.

- **DD-40**, 2026-12-22: a converted project file stored a text log that starts with a digit as that number:
  `start_time` and `end_time` as the year (`b'2021.0'`), `run_title` "3x3x3 ..." as `b'3.0'`. `__split_property`
  (`pyrs/core/nexus_conversion.py`) asked Mantid for the text as a single number. Files converted before the fix keep
  the wrong values until converted again. Found in #1148. **Fixed 2026-12-23** (#1215 on `main`).
- **DD-42**, 2026-12-23: NXstress export writes `start_time` and `end_time` late by the local UTC offset. Mantid's log
  is UTC without a zone, and `datetime.fromisoformat(...).astimezone()` (`pyrs/utilities/NXstress/NXstress.py`) reads it
  as local time: run 2246 started 12:13:56-04:00, the log holds 16:13:56, and it would be written 16:13:56-04:00.
  Reachable since DD-40 was fixed. Found in #1148.
