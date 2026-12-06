"""
ForenSynth - drawing the report model (report_builder.py) as HTML and as PDF.

HTML: one self-contained file, no internet. Citations are links to their
observation; the reasoning trail folds, and every LLM call is in it; a search
box filters the trail. PDF: the same sections on fixed pages, with the trail's
layer 2 only (the calls are in the HTML and reasoning_log.jsonl).
Neither adds anything to the model: they only draw it.
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

TONES = {"warn": "#9b2c2c", "claim": "#7a5c00", "decision": "#1f4e79", "info": "#44546a", "": "#2b2b2b"}


# =============================================================================
# HTML
# =============================================================================

def settings_line(st: dict) -> str:
    """The run's settings in words: the profile, batch sizes and whether the Critique reran only what changed."""
    batches = {k.replace("FORENSYNTH_", "").replace("_BATCH", "").lower(): v for k, v in st.items() if k.endswith("_BATCH")}
    off = all(str(v) == "1" for v in batches.values())
    return (f"profile {st.get('profile') or '-'}; batching " + ("off" if off else ", ".join(f"{k} {v}" for k, v in batches.items()))
            + f"; targeted Critique reruns {'on' if str(st.get('FORENSYNTH_CRITIQUE_TARGETED')) == '1' else 'off'}")


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def _cites(cites, model) -> str:
    out = []
    for c in cites or []:
        if c in model["observations"]:
            o = model["observations"][c]
            out.append(f'<a class="cite" href="#o-{_e(c)}" title="{_e(o["source"])}: {_e(o["words"][:160])}">{_e(c)}</a>')
        else:
            out.append(f'<a class="cite" href="#e-{_e(c)}">{_e(c)}</a>')
    return f' <span class="cites">[{", ".join(out)}]</span>' if out else ""


def _chart(events) -> str:
    """The timeline as a picture: each event at its time; a window as a bar."""
    pts = []
    for e in events:
        try:
            t0 = datetime.fromisoformat(str(e["when"])).timestamp() if e.get("when") else None
            t1 = datetime.fromisoformat(str(e["end"])).timestamp() if e.get("end") else t0
        except ValueError:
            t0 = t1 = None
        if t0 is not None:
            pts.append((t0, t1 or t0, e))
    if not pts:
        return '<p class="muted">No event has a known time: no chart.</p>'
    lo, hi = min(p[0] for p in pts), max(p[1] for p in pts)
    span = (hi - lo) or 1
    w, row = 900, 22
    colour = {"observed": "#2f6f4e", "reported": "#b07d12", "claim": "#9b2c2c"}
    parts = []
    for n, (a, b, e) in enumerate(pts):
        x0 = 150 + (a - lo) / span * (w - 170)
        x1 = max(x0 + 4, 150 + (b - lo) / span * (w - 170))
        y = 10 + n * row
        parts.append(f'<a href="#e-{_e(e["id"])}"><text x="4" y="{y + 12}" class="lbl">{_e(e["label"][:22])}</text>'
                     f'<rect x="{x0:.1f}" y="{y + 3}" width="{x1 - x0:.1f}" height="12" rx="3" fill="{colour.get(e["basis"], "#555")}">'
                     f'<title>{_e(e["label"])} - {_e(e["when"])} - confidence {_e(e["confidence"])}</title></rect></a>')
    t = lambda s: datetime.fromtimestamp(s).strftime("%d %b %H:%M")   # noqa: E731
    parts.append(f'<text x="150" y="{14 + len(pts) * row}" class="lbl">{t(lo)}</text>'
                 f'<text x="{w - 80}" y="{14 + len(pts) * row}" class="lbl">{t(hi)}</text>')
    return (f'<svg viewBox="0 0 {w} {24 + len(pts) * row}" class="chart" role="img" aria-label="Timeline of events">'
            + "".join(parts) + '</svg><p class="legend"><span style="color:#2f6f4e">&#9632;</span> seen or recorded '
            '<span style="color:#b07d12">&#9632;</span> reported <span style="color:#9b2c2c">&#9632;</span> alleged (FIR only)</p>')


def _block(b, model) -> str:
    t = b["type"]
    if t == "p":
        return f"<p>{_e(b['text'])}{_cites(b.get('cites'), model)}</p>"
    if t == "h":
        return f"<h3>{_e(b['text'])}</h3>"
    if t == "box":
        return f'<div class="box" style="border-color:{TONES.get(b["tone"], "#44546a")}">{_e(b["text"])}</div>'
    if t == "table":
        head = "".join(f"<th>{_e(c)}</th>" for c in b["columns"]) if any(b["columns"]) else ""
        thead = f"<thead><tr>{head}</tr></thead>" if head else ""
        body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in b["rows"])
        return (f"<h4>{_e(b['title'])}</h4>" if b.get("title") else "") + \
            (f'<div class="tw"><table>{thead}<tbody>{body}</tbody></table></div>' if b["rows"] else
             '<p class="muted">None.</p>')
    if t == "timeline_chart":
        return _chart(b["events"])
    if t == "item":
        fields = "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in b["fields"])
        lines = "".join(f"<li>{_e(x)}</li>" for x in b["lines"])
        return (f'<div class="item" id="{_e(b["anchor"])}" style="border-left-color:{TONES.get(b["tone"], "#2b2b2b")}">'
                f'<h4>{_e(b["title"])}</h4><table class="kv">{fields}</table>'
                + (f'<details open><summary>Why</summary><ul>{lines}</ul></details>' if lines else "")
                + f'{_cites(b.get("cites"), model)}</div>')
    if t == "trail":
        rows = "".join("<tr class='step'>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in b["steps"])
        calls = "".join(f'<details class="call"><summary>call {c["n"]} - {_e(c["model"])}{" (cache)" if c["cached"] else ""}'
                        f'{"" if c["ok"] else " - no usable answer"}</summary><h5>Asked</h5><pre>{_e(c["asked"])}</pre>'
                        f'<h5>Instructions</h5><pre>{_e(c["system"])}</pre><h5>Answer</h5><pre>{_e(c["answer"])}</pre></details>'
                        for c in b["calls"])
        return (f'<details class="trail" data-agent="{_e(b["agent"])}"><summary><b>{_e(b["title"])}</b> - {_e(b["summary"])}</summary>'
                + (f'<div class="tw"><table class="steps"><thead><tr><th>#</th><th>Step</th><th>About</th><th>Outcome</th>'
                   f'<th>Answer</th><th>Why</th><th>Call</th></tr></thead><tbody>{rows}</tbody></table></div>' if rows else "")
                + (f'<p class="muted">{b["hidden"]} routine step(s) not listed (counted above).</p>' if b["hidden"] else "")
                + (f'<details><summary>Every LLM call ({len(b["calls"])})</summary>{calls}</details>' if calls else "")
                + "</details>")
    return ""


CSS = """
body{font-family:Segoe UI,Arial,sans-serif;color:#222;max-width:1100px;margin:0 auto;padding:24px;line-height:1.45}
h1{margin-bottom:4px}h2{border-bottom:2px solid #1f4e79;padding-bottom:4px;margin-top:40px;color:#1f4e79}
h3{margin-top:26px}h4{margin:6px 0}.muted{color:#777}.cites{color:#555;font-size:.85em}
a.cite{color:#1f4e79;text-decoration:none;border-bottom:1px dotted}
table{border-collapse:collapse;width:100%;font-size:.9em;margin:8px 0}th,td{border:1px solid #ddd;padding:4px 6px;
vertical-align:top;text-align:left}th{background:#f3f5f8}.tw{overflow-x:auto}table.kv th{width:200px}
.item{border-left:5px solid #2b2b2b;padding:6px 12px;margin:12px 0;background:#fafafa}
.box{border:2px solid;padding:10px 14px;margin:10px 0;border-radius:6px;background:#fcfcfc}
.glance{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}.glance div{background:#f3f5f8;padding:8px 12px;border-radius:6px}
.toc a{display:block;color:#1f4e79}pre{white-space:pre-wrap;background:#f6f6f6;padding:8px;font-size:.82em;max-height:420px;overflow:auto}
details.trail{border:1px solid #ddd;padding:6px 10px;margin:8px 0;border-radius:6px}summary{cursor:pointer}
.chart{width:100%;background:#fbfbfb;border:1px solid #eee}.lbl{font-size:11px;fill:#333}.legend{font-size:.85em}
#q{width:100%;padding:6px;margin:8px 0}
@media print{details{display:block}details>summary{display:none}details:not([open])>*{display:block}#q{display:none}}
"""

JS = """
document.getElementById('q').addEventListener('input',function(){var q=this.value.toLowerCase();
document.querySelectorAll('tr.step').forEach(function(r){r.style.display=r.textContent.toLowerCase().indexOf(q)>=0?'':'none'});
if(q){document.querySelectorAll('details.trail').forEach(function(d){d.open=true})}});
"""


def to_html(model: dict) -> str:
    g = model["at_a_glance"]
    glance = "".join(f"<div><b>{_e(v)}</b> {_e(k)}</div>" for k, v in g["counts"].items())
    toc = "".join(f'<a href="#s-{_e(s["id"])}">{n}. {_e(s["title"])}</a>' for n, s in enumerate(model["sections"], 1))
    body = []
    for s in model["sections"]:
        extra = '<input id="q" placeholder="Search the reasoning (an id, a name, a word)...">' if s["id"] == "trail" else ""
        if s["id"] == "observations":
            rows = "".join(f'<tr id="o-{_e(r[0])}">' + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>"
                           for r in s["blocks"][0]["rows"])
            head = "".join(f"<th>{_e(c)}</th>" for c in s["blocks"][0]["columns"])
            body.append(f'<h2 id="s-{s["id"]}">{_e(s["title"])}</h2><div class="tw"><table><thead><tr>{head}</tr></thead>'
                        f'<tbody>{rows}</tbody></table></div>')
            continue
        body.append(f'<h2 id="s-{s["id"]}">{_e(s["title"])}</h2>{extra}' + "".join(_block(b, model) for b in s["blocks"]))
    settings = f'<p class="muted">Settings: {_e(settings_line(g["settings"]))}</p>' if g.get("settings") else ""
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>ForenSynth report - {_e(model["case_id"])}</title><style>{CSS}</style></head><body>'
            f'<h1>ForenSynth report - {_e(model["case_id"])}</h1><p class="muted">Generated {_e(model["generated_at"])}. '
            f'{_e(model["disclaimer"])}</p>'
            f'<div class="box" style="border-color:{TONES["warn" if g["status"] == "AMBIGUOUS" else "decision"]}"><b>{_e(g["status"])}</b>'
            f' - {_e(g["why"])}</div><div class="glance">{glance}</div>'
            f'<p class="muted">Models: {_e(", ".join(g["models"]) or "none")}</p>{settings}'
            f'<nav class="toc"><h2>Contents</h2>{toc}</nav>{"".join(body)}<script>{JS}</script></body></html>')


# =============================================================================
# PDF
# =============================================================================

def _font_files():
    for d in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts"),
              Path("/System/Library/Fonts/Supplemental")):
        for reg, bold in (("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"), ("arial.ttf", "arialbd.ttf"), ("Arial.ttf", "Arial Bold.ttf")):
            if (d / reg).exists():
                return str(d / reg), str(d / bold) if (d / bold).exists() else str(d / reg)
    return None, None


def to_pdf(model: dict, path: Path) -> Path:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    reg, bold = _font_files()

    class PDF(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font(font, "", 7)
            self.cell(0, 6, f"ForenSynth report - {model['case_id']} - page {self.page_no()}", align="C")

    pdf = PDF(format="A4")
    if reg:
        pdf.add_font("body", "", reg)
        pdf.add_font("body", "B", bold)
        font = "body"
    else:
        font = "helvetica"
    clean = (lambda s: str(s)) if reg else (lambda s: str(s).encode("latin-1", "replace").decode("latin-1"))
    pdf.set_auto_page_break(True, 15)
    pdf.set_margins(14, 14, 14)
    W = pdf.w - 28

    def text(s, size=9, style="", colour=(34, 34, 34), h=4.6):
        pdf.set_font(font, style, size)
        pdf.set_text_color(*colour)
        pdf.multi_cell(W, h, clean(s), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def heading(s, size=14):
        pdf.ln(2)
        text(s, size, "B", (31, 78, 121), 7)
        pdf.set_draw_color(31, 78, 121)
        pdf.line(14, pdf.get_y(), 14 + W, pdf.get_y())
        pdf.ln(2)

    def grid(columns, rows, title="", shares=None):
        if title:
            text(title, 9, "B")
        if not rows:
            text("None.", 8)
            return
        pdf.set_font(font, "", 7)
        shares = shares or [1] * len(columns)
        widths = [W * s / sum(shares) for s in shares]
        header = any(columns)
        with pdf.table(col_widths=widths, text_align="LEFT", line_height=3.6, first_row_as_headings=header) as t:
            if header:
                r = t.row()
                for c in columns:
                    r.cell(clean(c))
            for row in rows:
                r = t.row()
                for c in row:
                    r.cell(clean(str(c))[:600])
        pdf.ln(2)

    pdf.add_page()
    g = model["at_a_glance"]
    text(f"ForenSynth report - {model['case_id']}", 20, "B", (31, 78, 121), 10)
    text(f"Generated {model['generated_at']}. {model['disclaimer']}", 8, "", (110, 110, 110))
    pdf.ln(3)
    text(f"{g['status']}: {g['why']}", 11, "B", (155, 44, 44) if g["status"] == "AMBIGUOUS" else (31, 78, 121), 6)
    grid(["", ""], [[k, v] for k, v in g["counts"].items()])
    text("Contents", 12, "B")
    for n, s in enumerate(model["sections"], 1):
        text(f"{n}. {s['title']}", 9)
    for n, s in enumerate(model["sections"], 1):
        pdf.add_page()
        heading(f"{n}. {s['title']}")
        for b in s["blocks"]:
            t = b["type"]
            cites = f" [{', '.join(b['cites'])}]" if b.get("cites") else ""
            if t == "p":
                text(b["text"] + cites)
                pdf.ln(1)
            elif t == "h":
                text(b["text"], 11, "B", h=6)
            elif t == "box":
                text(b["text"], 9, "B", (155, 44, 44) if b["tone"] == "warn" else (31, 78, 121))
                pdf.ln(1)
            elif t == "table":
                grid(b["columns"], b["rows"], b.get("title", ""))
            elif t == "timeline_chart":
                continue                        # the table of events below carries the same; the chart is in the HTML
            elif t == "item":
                text(b["title"], 10, "B", (155, 44, 44) if b["tone"] == "warn" else (34, 34, 34), 5.5)
                for k, v in b["fields"]:
                    text(f"{k}: {v}", 8)
                for x in b["lines"]:
                    text(f"- {x}", 8, colour=(70, 70, 70))
                if cites:
                    text(f"Evidence:{cites}", 7, colour=(110, 110, 110))
                pdf.ln(2)
            elif t == "trail":
                text(b["title"], 10, "B", h=5.5)
                text(b["summary"], 8)
                grid(["#", "Step", "About", "Outcome", "Answer", "Why"], [r[:6] for r in b["steps"]], shares=[4, 10, 20, 10, 16, 40])
                if b["hidden"]:
                    text(f"{b['hidden']} routine step(s) not listed (counted above).", 7, colour=(110, 110, 110))
                if b["calls"]:
                    text(f"The {len(b['calls'])} LLM call(s) in full: the HTML report and reasoning_log.jsonl.", 7,
                         colour=(110, 110, 110))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path


def write_all(model: dict, out_dir: Path, case_id: str, trails: list[dict]) -> dict:
    """HTML, PDF, the model and the full reasoning log. A PDF that cannot be
    made (no fpdf2) does not stop the others."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"html": out_dir / f"{case_id}_report.html", "model": out_dir / f"{case_id}_report.json",
             "log": out_dir / f"{case_id}_reasoning_log.jsonl"}
    paths["html"].write_text(to_html(model), encoding="utf-8")
    paths["model"].write_text(json.dumps(model, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    with open(paths["log"], "w", encoding="utf-8") as f:
        for t in trails:
            for c in t.get("calls") or []:
                f.write(json.dumps({"agent": t["agent"], "run": t.get("run_label"), **c}, ensure_ascii=False, default=str) + "\n")
            for s in t.get("steps") or []:
                f.write(json.dumps({"agent": t["agent"], "run": t.get("run_label"), "kind": "step", **s},
                                   ensure_ascii=False, default=str) + "\n")
    try:
        paths["pdf"] = to_pdf(model, out_dir / f"{case_id}_report.pdf")
    except ImportError as exc:
        paths["pdf"] = None
        paths["pdf_error"] = f"no PDF: {exc} (pip install fpdf2)"
    return paths
