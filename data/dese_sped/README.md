# State special education data (Massachusetts DESE, Education-to-Career Research and Data Hub)

Fetched 2026-12-20 through the public Socrata API at educationtocareer.data.mass.gov. Rows kept: Amherst-Pelham (06050000),
the State (00000000), and 14 comparison districts.

- `n62c-bx65_program_characteristics.json` — Special Education Program Characteristics and Student Demographics
  (disability type, placement, in/out of district, enrollment, FTE per 100 SWDs), school years 2019-20 to 2025-26.
- `yamx-769q_indicators_staff_chronic.json` — Special Education Indicators, staff and chronic-absence rows.
- `yamx-769q_indicators_region_all.json`, `..._state_all.json` — every indicator row for the Region and the State.

`sy` is the spring year: sy 2026 = school year 2025-26 = FY26.

Comparison districts: the academic regional districts whose students with disabilities are all in grades 6 and up
(state Grade Span rows, sy 2026), leaving out charter, vocational and agricultural districts: Concord-Carlisle,
Dover-Sherborn, Frontier, Hampshire, King Philip, Lincoln-Sudbury, Martha's Vineyard, Masconomet, Nauset,
Northboro-Southboro, Old Rochester, Ralph C Mahar, Somerset Berkley, Tantasqua.

Caution: in yamx-769q the `ind_pct` values for special education teachers, service and support staff do not match
`tot_cnt / ind_cnt`; compute staff per 100 students from the counts (`tot_cnt` FTE, `ind_cnt` students).

Caution on peer staffing (2026-12-20): several peers' staff rows are missing or implausibly small (2025-26: Frontier
6.7 FTE for 112 students and no teachers row, down from 29.1 in 2019-20; Hampshire 2.0 paraprofessionals; Lincoln-
Sudbury 1.0 teacher in 2019-20). The pooled peer figure (16.3 in 2025-26; not used in any brief) counts missing rows as zero. The
Region ranks 3rd of 15 in 2025-26 (Dover-Sherborn 27.6, Concord-Carlisle 26.2); the peer median is 15.6; among the 9
peers that report teachers and paraprofessionals with a ratio of 10 or more, the median is 18.7.
