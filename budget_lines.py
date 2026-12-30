# /// script
# requires-python = ">=3.10"
# dependencies = ["pymupdf"]
# ///
"""Line items from the Amherst-Pelham Region budget books, as a SQLite table.

    uv run budget_lines.py build              # extract every document into the database
    uv run budget_lines.py check              # how well the extraction agrees with the books' own totals
    uv run budget_lines.py account 32000D4.531200   # one account across every book (TSV)
    uv run budget_lines.py find "contracted"  # accounts whose title matches (TSV)
    uv run budget_lines.py sql "select ..."   # any query (TSV)

Each amount keeps its document, PDF page, account (org.object), fiscal year and column kind, so a
figure can be cited back to the page it came from. fund is "general" for five-digit org codes and
"other" for the four-digit 2xxx codes the books use for grants and revolving funds. Column kinds: actual, budget (the current-year
budget column, called CURRENT in some books), proposed, adds_cuts, final, change, projection.

Views:
    v_amounts   every amount with its document and line
    v_adopted   each account's budget for a year, from that year's own book: the final column where the
                page has one, else proposed (FY19 and FY20 books, and pages printed before final votes)
    v_actual    each account's actual for a year, from the latest book that reports it
"""
import hashlib
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BOOKS = os.path.join(HERE, "data", "region_budget_books")
DB = os.path.join(BOOKS, "budget_lines.sqlite")
DRIVE = "https://drive.google.com/file/d/%s/view"
HEARING = os.path.expanduser("~/projects/seahag/local/boarddocs/arps/files/DSCVYU831263/"
                             "Regional FY 2027 Budget Hearing Presentation with pdf corrected formatting.pdf")

# doc_id, budget year, kind, title, file, url
DOCS = [
    ("FY19", 2019, "budget book", "FY19 Region Budget", "FY19 Region Budget.pdf", DRIVE % "1jMCO8Kd3nQHLnz_V0ctcub1rvn6lADIY"),
    ("FY20", 2020, "budget book", "FY20 Region Budget, approved March 12, 2019", "FY20 Region Budget approved 3.12.19.pdf",
     DRIVE % "1Bh75NP_aCvPc0oX1jSVjcU664_PW_9Rr"),
    ("FY21", 2021, "budget book", "FY21 Region Final Budget", "FY21-Region-Final Budget 07102020.pdf", DRIVE % "1bUEmWX10R_wkyQ-dXsiNMlA1XEDbtmpS"),
    ("FY22", 2022, "budget book", "FY22 Region Final Budget", "FY22 Region-FinalBudget_07012021.pdf", DRIVE % "11dL20oPZVZE1wNVY1w5PM0gkUboTkfeh"),
    ("FY23", 2023, "budget book", "FY23 Region Budget Document Proposal", "FY23RegionBudgetDocumentProposal02.01.2022.pdf",
     DRIVE % "1egEqnhe6g9gFU1PsHINDfa7s9AoHryi4"),
    ("FY24", 2024, "budget book", "FY24 Region Final Appropriated Budget", "FY24_Region_FinalAppropBudget.pdf", DRIVE % "1v2Tk_k1hrAbbE6lw5FLkv4XZjD_JNVrg"),
    ("FY25", 2025, "budget book", "FY25 Region Budget Book", "FY25 Region Budget Book.pdf", DRIVE % "1YaRqXk8UxK_wmOnt5QNRVPMdZ8wLek_r"),
    ("FY26", 2026, "budget book", "FY26 Region Budget Book, final", "FY26 Region Budget Book_Final.pdf", DRIVE % "1YbonfRlw9NcdWa2gDGpLSQumEXZQw8AQ"),
    ("FY27", 2027, "budget book", "FY27 Region Budget Book, final", "FY27 Region Budget Book_Final_.pdf", DRIVE % "1dN3C8W_GEyjZ3aGqYvqLojZ4KWv0si9T"),
    ("FY27-hearing", 2027, "hearing presentation", "Regional FY 2027 Budget Hearing Presentation, March 10, 2026", HEARING,
     "https://go.boarddocs.com/ma/arps/Board.nsf/goto?open&id=DR628E00EB20"),
]

KIND = {"ACTUAL": "actual", "Actual": "actual", "BUDGET": "budget", "Budget": "budget", "CURRENT": "budget",
        "PROPOSED": "proposed", "Proposed": "proposed", "Adds/(Cuts)": "adds_cuts", "Final Budget": "final",
        "FINAL": "final", "CHANGE": "change", "PROJECTION": "projection", "PROJECTED": "projection"}
ORG = re.compile(r"^\d{4,5}[A-Z]\d{1,3}$")
OBJ = re.compile(r"^\d{6}$")
NUM = re.compile(r"^\(?-?\$?[\d,]+(\.\d+)?\)?$|^[-–]$")
FYTOK = re.compile(r"^FY(\d{2})$")

SCHEMA = """
create table documents (doc_id text primary key, budget_fy int, kind text, title text, path text, url text,
                        pages int, sha256 text);
create table line_items (id integer primary key, doc_id text, pdf_page int, header_page int, section text,
                         fund text, school text, type text, org text, object text, account text, title text,
                         unplaced int);
create table amounts (line_id int, col_fy int, col_kind text, col_label text, amount real);
create table totals (id integer primary key, doc_id text, pdf_page int, label text, section text,
                     first_line int, last_line int);
create table total_amounts (total_id int, col_fy int, col_kind text, amount real);
create index ix_line_account on line_items(account);
create index ix_amount_line on amounts(line_id);
create view v_amounts as
  select d.doc_id, d.budget_fy as book_fy, d.kind as doc_kind, l.pdf_page, l.section, l.fund, l.school, l.type, l.account,
         l.title, a.col_fy, a.col_kind, a.amount, d.url
  from amounts a join line_items l on l.id = a.line_id join documents d on d.doc_id = l.doc_id;
create view v_adopted as
  select l.account, d.budget_fy as fy, l.fund, max(l.title) as title,
         case when sum(a.col_kind = 'final') > 0 then sum(case when a.col_kind = 'final' then a.amount end)
              else sum(case when a.col_kind = 'proposed' then a.amount end) end as amount,
         case when sum(a.col_kind = 'final') > 0 then 'final' else 'proposed' end as basis,
         d.doc_id, min(l.pdf_page) as pdf_page
  from amounts a join line_items l on l.id = a.line_id join documents d on d.doc_id = l.doc_id
  where d.kind = 'budget book' and a.col_fy = d.budget_fy and a.col_kind in ('final', 'proposed')
  group by l.account, d.doc_id;
create view v_actual as
  select v.account, v.col_fy as fy, v.fund, max(v.title) as title, sum(v.amount) as amount, v.doc_id, min(v.pdf_page) as pdf_page
  from v_amounts v
  where v.col_kind = 'actual' and v.doc_kind = 'budget book'
    and v.book_fy = (select max(w.book_fy) from v_amounts w where w.account = v.account and w.col_fy = v.col_fy
                     and w.col_kind = 'actual' and w.doc_kind = 'budget book')
  group by v.account, v.col_fy, v.doc_id;
"""


def rows_of(page):
    """Words grouped into visual rows, each sorted left to right: [(y, [(x0, x1, word), ...]), ...]."""
    words = sorted(page.get_text("words"), key=lambda w: (w[1], w[0]))
    rows = []
    for x0, y0, x1, y1, w, *_ in words:
        if rows and abs(y0 - rows[-1][0]) < 2.5:
            rows[-1][1].append((x0, x1, w))
        else:
            rows.append([y0, [(x0, x1, w)]])
    return [(y, sorted(ws)) for y, ws in rows]


def merge(tokens, gap=5):
    """Join neighbouring words into labels ("Final" + "Budget", "FY24" + "-" + "23")."""
    out = []
    for x0, x1, w in tokens:
        if out and x0 - out[-1][1] < gap:
            out[-1] = (out[-1][0], x1, out[-1][2] + " " + w)
        else:
            out.append((x0, x1, w))
    return out


def header(rows, i):
    """Columns from a header row: [(right_edge, kind, label, fy)], or None."""
    ws = rows[i][1]
    if sum(w in KIND or w in ("Final", "Budget") for _, _, w in ws) < 3:
        return None
    if not any(w in ("OBJECT", "TITLE") for _, _, w in ws):   # chart axis labels repeat ACTUAL/BUDGET too
        return None
    labels = [t for t in merge([t for t in ws if t[2] in KIND or t[2] in ("Final", "Budget")]) if t[2] in KIND]
    if len(labels) < 3:
        return None
    fys = []
    for j in range(i - 1, max(-1, i - 4), -1):
        cand = [t for t in merge(rows[j][1]) if FYTOK.match(t[2].split()[0])]
        if len(cand) >= 2:
            fys = cand
            break
    cols = []
    for x0, x1, lab in labels:
        fy = None
        if fys:
            near = min(fys, key=lambda t: abs((t[0] + t[1]) / 2 - (x0 + x1) / 2))
            fy = 2000 + int(FYTOK.match(near[2].split()[0]).group(1))
        cols.append((x1, KIND[lab], lab, fy))
    return cols


def amount(tok):
    if tok in ("-", "–"):
        return 0.0
    neg = tok.startswith("(") or tok.startswith("-")
    v = float(re.sub(r"[^\d.]", "", tok) or 0)
    return -v if neg else v


def values(ws, cols, start):
    """Numeric tokens placed in columns by right edge.
    Returns ({col_index: amount}, index of first value word, count of numeric tokens no column claimed)."""
    out, first, unplaced = {}, None, 0
    lo = min(c[0] for c in cols) - 60
    for k, (x0, x1, w) in enumerate(ws):
        if k < start or not NUM.match(w) or x0 < lo:
            continue
        ci = min(range(len(cols)), key=lambda c: abs(cols[c][0] - x1))
        if abs(cols[ci][0] - x1) <= 12:
            out[ci] = amount(w)
            first = k if first is None else first
        else:
            unplaced += 1
    return out, first, unplaced


def is_section(ws):
    """A heading such as "Psychological Services" (some books print a dash after it). Year rows, chart axis
    labels, page footers and narrative lines are not headings."""
    words = [w for _, _, w in ws if w not in ("-", "–")]
    return (0 < len(words) <= 8 and ws[0][0] < 200
            and not any(NUM.match(w) or FYTOK.match(w) or w in ("Page", "ACCOUNT", "SCHOOL") for w in words)
            and not all(w in KIND for w in words)
            and not any(c in " ".join(words) for c in ":.$%"))


def extract(con, doc_id, path):
    import pymupdf
    d = pymupdf.open(path)
    cur = con.cursor()
    # A page without its own header continues the last one (grant and revolving-fund pages do this);
    # header_page records where each line's columns came from.
    cols, hpage, section, block = None, None, None, []
    for pno, page in enumerate(d, 1):
        rows = rows_of(page)
        page_cols = cols
        for i, (y, ws) in enumerate(rows):
            h = header(rows, i)
            if h:
                page_cols = cols = h
                hpage = pno
                continue
            if {"Org", "Object", "FTE"} <= {w for _, _, w in ws}:   # additions/reductions list: another table
                page_cols = cols = None
                continue
            words = [w for _, _, w in ws]
            oi = next((k for k, w in enumerate(words[:5]) if ORG.match(w)), None)
            if page_cols and oi is not None and oi + 1 < len(words) and OBJ.match(words[oi + 1]):
                vals, first, unplaced = values(ws, cols, oi + 2)
                title = " ".join(words[oi + 2:first if first is not None else len(words)])
                pre = words[:oi]
                typ = pre[-1] if pre and pre[-1] in ("Payroll", "Expense") else None
                school = " ".join(pre[:-1] if typ else pre)
                org, obj = words[oi], words[oi + 1]
                fund = "general" if re.match(r"^\d{5}", org) else "other"   # grants and revolving funds use 2xxx
                cur.execute("insert into line_items (doc_id, pdf_page, header_page, section, fund, school, type, org,"
                            " object, account, title, unplaced) values (?,?,?,?,?,?,?,?,?,?,?,?)",
                            (doc_id, pno, hpage, section, fund, school, typ, org, obj, f"{org}.{obj}", title, unplaced))
                lid = cur.lastrowid
                block.append(lid)
                for ci, v in vals.items():
                    c = cols[ci]
                    cur.execute("insert into amounts values (?,?,?,?,?)", (lid, c[3], c[1], c[2], v))
            elif page_cols and words and words[0] == "Total":
                vals, first, _ = values(ws, cols, 1)
                if not vals:
                    continue
                label = " ".join(words[:first])
                cur.execute("insert into totals (doc_id, pdf_page, label, section, first_line, last_line) values (?,?,?,?,?,?)",
                            (doc_id, pno, label, section, block[0] if block else None, block[-1] if block else None))
                tid = cur.lastrowid
                for ci, v in vals.items():
                    cur.execute("insert into total_amounts values (?,?,?,?)", (tid, cols[ci][3], cols[ci][1], v))
                block = []
            elif page_cols and is_section(ws):
                section = " ".join(w for _, _, w in ws if w not in ("-", "–"))
    return len(d)


def build():
    if os.path.exists(DB):
        os.remove(DB)
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    for doc_id, fy, kind, title, fname, url in DOCS:
        path = fname if os.path.isabs(fname) else os.path.join(BOOKS, fname)
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
        pages = extract(con, doc_id, path)
        con.execute("insert into documents values (?,?,?,?,?,?,?,?)", (doc_id, fy, kind, title, path, url, pages, sha))
        n = con.execute("select count(*) from line_items where doc_id = ?", (doc_id,)).fetchone()[0]
        print(f"{doc_id}\t{n} line items", file=sys.stderr)
    con.commit()


def check():
    """Compare each block subtotal ("Total" rows) with the sum of the line items above it."""
    con = sqlite3.connect(DB)
    q = """
    select t.doc_id, count(*) as cells,
           sum(abs(ta.amount - coalesce((select sum(a.amount) from amounts a join line_items l on l.id = a.line_id
                                         where l.id between t.first_line and t.last_line
                                           and a.col_fy is ta.col_fy and a.col_kind = ta.col_kind), 0)) <= 2) as agree
    from totals t join total_amounts ta on ta.total_id = t.id
    where t.label = 'Total' and t.first_line is not null
    group by t.doc_id order by t.doc_id"""
    print("doc_id\tsubtotal_cells\tagree\tshare")
    for doc, cells, agree in con.execute(q):
        print(f"{doc}\t{cells}\t{agree}\t{agree / cells:.1%}")
    print("\nDisagreements (book subtotal vs sum of the lines above it):")
    tsv(con.execute("""
    select t.doc_id, t.pdf_page, ta.col_fy, ta.col_kind, ta.amount as book_total, s.summed
    from totals t join total_amounts ta on ta.total_id = t.id,
         (select t2.id as tid, ta2.col_fy as fy, ta2.col_kind as kind,
                 (select sum(a.amount) from amounts a join line_items l on l.id = a.line_id
                  where l.id between t2.first_line and t2.last_line
                    and a.col_fy is ta2.col_fy and a.col_kind = ta2.col_kind) as summed
          from totals t2 join total_amounts ta2 on ta2.total_id = t2.id) s
    where s.tid = t.id and s.fy is ta.col_fy and s.kind = ta.col_kind and t.label = 'Total'
      and t.first_line is not null and abs(ta.amount - coalesce(s.summed, 0)) > 2
    order by t.doc_id, t.pdf_page"""))
    print("\nRows with a figure outside every column:")
    tsv(con.execute("select doc_id, pdf_page, account, title, unplaced from line_items where unplaced > 0"))


def tsv(cur):
    print("\t".join(c[0] for c in cur.description))
    for r in cur:
        print("\t".join("" if v is None else (f"{v:.0f}" if isinstance(v, float) else str(v)) for v in r))


def main():
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else "help"), sys.argv[2:]
    if cmd == "build":
        build()
    elif cmd == "check":
        check()
    elif cmd == "account":
        con = sqlite3.connect(DB)
        tsv(con.execute("select doc_id, pdf_page, col_fy, col_kind, amount, title from v_amounts where account = ? "
                        "order by col_fy, col_kind, book_fy", (args[0],)))
    elif cmd == "find":
        con = sqlite3.connect(DB)
        tsv(con.execute("select account, title, school, type, count(distinct doc_id) as books from line_items "
                        "where title like ? group by account, title order by account", (f"%{args[0]}%",)))
    elif cmd == "sql":
        tsv(sqlite3.connect(DB).execute(args[0]))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
