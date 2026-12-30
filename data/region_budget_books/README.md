# Region budget books

Final (or latest available) Amherst-Pelham Regional budget books, FY19–FY27, downloaded from the district's public
Drive folder (https://drive.google.com/drive/folders/1BYrNm-Gcbz_vB0RpSPXBYv5F3DIPpckw; the FY27 final book is in
folder 1gSSdothAkZx0KixPGOWYcLvQGtt6GWaM). Drive file ids are in `../../budget_lines.py` (DOCS).

The FY23 file is the February 2022 proposal document, but its line-item pages carry a Final Budget column.
FY19 and FY20 books have no final column; their PROPOSED column is the adopted figure.

## budget_lines.sqlite

Built by `uv run budget_lines.py build` from `~/projects/schools`. It holds every account line in the nine books plus
the March 10, 2026 hearing presentation (BoardDocs DSCVYU831263), with each amount tied to its PDF page.

- `line_items`: one row per printed account line (doc, page, section heading, fund, school, payroll/expense,
  org, object, title). `header_page` is the page whose column header was used; grant and revolving-fund pages
  continue a header printed on an earlier page.
- `amounts`: one row per figure, with the column's fiscal year and kind (actual, budget, proposed, adds_cuts,
  final, change, projection). A dash is stored as 0; an empty cell is absent.
- `totals`, `total_amounts`: the books' own "Total" rows, kept for checking.
- `v_adopted`: each account's budget from its own year's book (final where printed, else proposed).
- `v_actual`: each account's actual from the latest book that reports that year.

`fund` is "general" for five-digit org codes and "other" for the four-digit 2xxx codes (grants and revolving
funds). Section headings are as printed and vary between books (one reads "Genral Fund Spending"); FY25 page 30
has no heading. Account codes are the stable key across years.

## Checks (2026-12-20)

- 99.9% or better of the books' own subtotal cells equal the sum of the extracted lines above them, in every
  book. `uv run budget_lines.py check` lists the seven exceptions. FY27 page 76 is the book's own arithmetic:
  its FY24 food services expense subtotal ($263,017) leaves out a printed $11,478 operating expense line.
- Contracted services 32000D4.531200: all nine adopted budgets (FY19–FY27) and the seven actuals FY19–FY25
  match the figures read by hand from the books earlier.
- General fund adopted totals: FY26 $37,077,172 (the FY26 budget column, within $1 of rounding);
  FY27 $38,825,229, which matches the final book's page 3 total. The consolidated spending plan (page 14) and
  the vote give $38,845,229, $20,000 more.
- The FY21 and FY22 additions/reductions lists (page 48) are a different table and are not extracted.
