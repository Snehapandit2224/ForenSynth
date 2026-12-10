"""
ForenSynth - the interactive reconstruction page (story view).

One self-contained HTML file (no internet, no framework) drawing the data of
reconstruction_builder.py. Same inputs and the same write() as before; only the
way the page groups and draws the observations changes. It never reorders,
re-times or changes an observation:

  scenes      the final timeline's order, cut where more than SCENE_GAP_MIN
              passes between observations or the day changes; observations
              with no time stay where the timeline put them, and those at the
              end form an "Accounts without a time" scene
  steps       what the viewer clicks through. Consecutive rows of one log
              become one step (a table); consecutive lines of one recording
              become one step (a transcript, at most TRANSCRIPT_LINES lines);
              every other observation is its own step
  card        the evidence itself (video, audio, document, log rows), one
              plain sentence of what it records, caveat chips (alleged,
              second-hand, time window, time not known, reviewed), a short
              narration, and the full provenance folded away under Details
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

SCENE_GAP_MIN = 20          # minutes between observations that start a new scene
TRANSCRIPT_LINES = 6        # lines of one recording shown in one step
LOG_ROWS = 14               # rows of one log shown in one step

_JARGON = (re.compile(r"^It is (the only account|account \d+ of \d+) of .*$"),
           re.compile(r"^The timeline links this event to .*$"))


# =============================================================================
# Plain words for what the builder gives
# =============================================================================

def _when(it: dict) -> str | None:
    t = it["time"]
    return t.get("t") or t.get("from") or t.get("to")


def _dt(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s)[:19])
    except ValueError:
        return None


def speaker_name(s: str | None) -> str:
    """POLICE_REC_X_SPEAKER_01 -> Speaker 2; other labels keep their words."""
    s = str(s or "")
    m = re.search(r"SPEAKER_(\d+)$", s)
    if m:
        return f"Speaker {int(m.group(1)) + 1}"
    return s.replace("_", " ").strip() or "unknown speaker"


def file_label(path: str | None) -> str:
    name = Path(str(path or "")).name
    return name or "document"


def what_it_records(it: dict) -> str:
    """The title without its source prefix: what the observation says happened."""
    title = it.get("title") or ""
    head, sep, rest = title.partition(": ")
    return (rest if sep else title).strip()


def pretty_code(s: str) -> str:
    """CARD_INSERTED -> Card inserted (log words read as words)."""
    return re.sub(r"\b([A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+)\b", lambda m: m.group(1).replace("_", " ").capitalize(), s)


def log_row(it: dict) -> dict:
    """A log observation as table cells, from its own line in the log."""
    raw = (it["evidence"].get("excerpt") or "").strip()
    cells = [c.strip() for c in raw.split(",")]
    d = _dt(_when(it))
    if len(cells) >= 3 and _dt(cells[0].replace(" ", "T")):
        what = pretty_code(cells[2])
        detail = ", ".join(cells[3:])
    else:
        what, detail = pretty_code(what_it_records(it)), ""
    return {"id": it["id"], "time": d.strftime("%H:%M:%S") if d else "—", "what": what, "detail": detail}


def caveats(it: dict, event: dict) -> list[list[str]]:
    """[label, tone] chips; tone: alert / warn / info."""
    out = []
    if it.get("fir"):
        out.append(["Allegation in the FIR", "alert"])
    if "second-hand" in (it.get("narration") or "").lower():
        out.append(["Second-hand", "warn"])
    k = it["time"]["kind"]
    if k == "window":
        out.append(["Time is a window", "warn"])
    elif k == "none":
        out.append(["Time not known", "warn"])
    elif it["time"].get("approximate"):
        out.append(["Approximate time", "warn"])
    if event.get("conflict"):
        out.append(["Uncertain", "warn"])
    if any(p.get("doubt") for p in event.get("people") or []):
        out.append(["Identity in doubt", "warn"])
    if event.get("badges"):
        open_ = [b for b in event["badges"] if b.get("status") != "resolved"]
        out.append(["Questioned in review" if open_ else "Reviewed, resolved", "info"])
    if event.get("independent_sources", 0) >= 2:
        out.append([f"{event['independent_sources']} independent sources", "good"])
    return out


def short_narration(it: dict, event: dict) -> str:
    """The builder's narration without the internal labels, ending on how well
    the event is supported."""
    text = it.get("narration") or ""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    keep = [s for s in sents if not any(p.match(s) for p in _JARGON)]
    keep = [re.sub(r"\s*\(?\b(?:during |of )?(?:event )?E\d+\)?", "", s) for s in keep]
    keep = [pretty_code(s) for s in keep if s]
    n = event.get("independent_sources", 0)
    support = (f"{n} independent sources describe this event." if n >= 2 else
               "No other source describes this event." if len(event.get("obs") or []) <= 1 else
               "Other accounts of this event come from the same source.")
    return " ".join(keep + [support]).strip()


# =============================================================================
# Scenes and steps
# =============================================================================

def _kind(it: dict) -> str:
    ev = it["evidence"]
    if it.get("modality") == "video":
        return "video"
    if it.get("modality") == "audio":
        return "audio"
    return "log" if (ev.get("doc_type") == "log" and not it.get("fir")) else "text"


def build_story(model: dict) -> dict:
    seq = model.get("sequence") or []
    events = {e["id"]: e for e in model.get("events") or []}

    # scenes: cut on a long gap or a new day; trailing untimed observations form their own scene
    last_timed = max((i for i, it in enumerate(seq) if _dt(_when(it))), default=-1)
    scenes, cur, prev = [], None, None
    for i, it in enumerate(seq):
        d = _dt(_when(it))
        trailing = i > last_timed
        new = cur is None
        if trailing and (cur is None or not cur.get("untimed")):
            new = True
        elif d and prev and not trailing and ((d - prev).total_seconds() > SCENE_GAP_MIN * 60 or d.date() != prev.date()):
            new = True
        if new:
            cur = {"items": [], "untimed": trailing}
            scenes.append(cur)
        cur["items"].append(it)
        if d:
            prev = d

    out_scenes = []
    for sn, sc in enumerate(scenes, 1):
        steps, buf = [], []

        def flush():
            if not buf:
                return
            k = _kind(buf[0])
            limit = LOG_ROWS if k == "log" else TRANSCRIPT_LINES if k == "audio" else 1
            for a in range(0, len(buf), limit):
                part = buf[a:a + limit]
                steps.append(make_step(k if len(part) > 1 else ("single-" + k), part, events))
            buf.clear()

        for it in sc["items"]:
            k = _kind(it)
            groupable = k in ("log", "audio")
            same = buf and _kind(buf[0]) == k and buf[0]["evidence"].get("evidence_id") == it["evidence"].get("evidence_id")
            if not (groupable and same):
                flush()
            buf.append(it)
            if not groupable:
                flush()
        flush()

        times = [d for d in (_dt(_when(x)) for x in sc["items"]) if d]
        sources = []
        for x in sc["items"]:
            f = file_label(x["evidence"].get("file"))
            if f not in sources:
                sources.append(f)
        if sc["untimed"]:
            title = "Accounts without a time"
        elif times:
            a, b = min(times), max(times)
            title = a.strftime("%a %d %b, %H:%M") + ("" if (b - a).total_seconds() < 60 else "–" + b.strftime("%H:%M"))
        else:
            title = f"Scene {sn}"
        out_scenes.append({"n": sn, "title": title, "start": min(times).strftime("%H:%M:%S") if times else "",
                           "end": max(times).strftime("%H:%M:%S") if times else "",
                           "day": min(times).strftime("%a %d %b") if times else "", "sources": sources[:4],
                           "count": len(sc["items"]), "untimed": sc["untimed"], "steps": steps})
    return {"scenes": out_scenes, "total_steps": sum(len(s["steps"]) for s in out_scenes)}


def _time_label(it: dict) -> str:
    t = it["time"]
    fmt = lambda s: (_dt(s).strftime("%d %b %H:%M:%S") if _dt(s) else "?")   # noqa: E731
    if t["kind"] == "point":
        return fmt(t["t"]) + (" (approx.)" if t.get("approximate") else "")
    if t["kind"] == "window":
        return f"between {fmt(t.get('from'))} and {fmt(t.get('to'))}"
    return "time not known"


def make_step(kind: str, items: list[dict], events: dict) -> dict:
    first = items[0]
    ev = first["evidence"]
    event = events.get(first["event"], {})
    step = {"kind": kind, "ids": [x["id"] for x in items], "time": _time_label(first),
            "file": file_label(ev.get("file")), "evidence": ev}
    if kind == "log":
        rows = [log_row(x) for x in items]
        step.update(heading=f"{len(rows)} entries in {step['file']}", rows=rows,
                    summary=f"The log records {len(rows)} entries from {rows[0]['time']} to {rows[-1]['time']}: "
                            + "; ".join(dict.fromkeys(r["what"] for r in rows)) + ".",
                    chips=[["Recorded by the device", "good"]], time=f"{_time_label(first)} – {_time_label(items[-1])[-8:]}")
    elif kind == "audio":
        lines = [{"id": x["id"], "speaker": speaker_name(x["evidence"].get("speaker")), "text": what_it_records(x),
                  "start": x["evidence"].get("start"), "end": x["evidence"].get("end")} for x in items]
        speakers = list(dict.fromkeys(l["speaker"] for l in lines))
        step.update(heading=f"{(ev.get('recording_type') or 'Recording').capitalize()} · {step['file']}", lines=lines,
                    summary=f"{len(lines)} lines of the recording, spoken by {', '.join(speakers)}.",
                    chips=[["Times are when the words were said", "info"]])
    else:
        step.update(heading=what_it_records(first), summary="", lines=None,
                    source=("Interview line · " + speaker_name(ev.get("speaker"))) if first.get("modality") == "audio"
                    else f"{(ev.get('doc_type') or first.get('modality') or 'document').capitalize()} · {step['file']}",
                    chips=caveats(first, event), narration=short_narration(first, event),
                    narration_by=first.get("narration_by"))
        if kind == "single-log":
            step["rows"] = [log_row(first)]
    step["details"] = first.get("details") or []
    step["event"] = {"id": event.get("id"), "type": event.get("event_type"), "basis": event.get("basis_words"),
                     "people": [f"{p['name']} ({p['role']})" + (" – identity in doubt" if p.get("doubt") else "")
                                for p in event.get("people") or []],
                     "led_to": event.get("led_to") or [], "badges": event.get("badges") or [],
                     "conflict": event.get("conflict") or ""}
    return step


# =============================================================================
# The page
# =============================================================================

CSS = r"""
:root{--bg:#0f1012;--card:#18191c;--panel:#26272b;--line:#34353a;--ink:#f2f2f3;--muted:#a3a5ab;--blue:#4a8fd9;
--orange:#e08a1e;--red:#e05252;--amber:#d9a441;--green:#4fb07a;--grey:#3a3b40}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",system-ui,Arial,sans-serif}
.wrap{max-width:900px;margin:24px auto;padding:0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px}
h1{font-size:20px;margin:0 0 6px;font-weight:650}.muted{color:var(--muted)}.small{font-size:12.5px}
.top{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
.status{font-size:11.5px;font-weight:700;padding:3px 10px;border-radius:20px;background:#2b3a4f;color:#9cc3f0;white-space:nowrap}
.status.AMBIGUOUS{background:#4a2a2a;color:#f0a3a3}.status.CLEAR{background:#23402f;color:#9fe0b8}
.scene-row{display:flex;justify-content:space-between;align-items:center;margin:16px 0 8px}
.eyebrow{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.ghost{background:transparent;color:var(--ink);border:1px solid var(--line);border-radius:20px;padding:6px 14px;font:inherit;font-size:13px;cursor:pointer}
.ghost:hover{border-color:var(--muted)}
#segs{display:flex;gap:4px}
#segs .seg{flex:1;height:6px;border-radius:3px;background:var(--grey);cursor:pointer;transition:background .2s}
#segs .seg.done{background:var(--blue)}#segs .seg.on{background:var(--orange)}
.ticks{display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:12.5px;color:var(--muted)}
#now{background:#3b2414;color:#ff9a4d;font-weight:700;padding:2px 10px;border-radius:12px}
.stephead{display:flex;justify-content:space-between;align-items:center;margin:22px 0 10px}
.stephead b{font-size:16px}
.tag{font-size:12px;font-weight:600;background:var(--panel);border:1px solid var(--line);padding:3px 10px;border-radius:12px}
.dots{display:flex;gap:5px;margin:-4px 0 12px}.dots i{width:7px;height:7px;border-radius:50%;background:var(--grey)}.dots i.on{background:var(--orange)}
.media{background:var(--panel);border-radius:10px;padding:22px;text-align:center;min-height:170px;display:flex;flex-direction:column;justify-content:center;align-items:center}
.media video{width:100%;max-height:380px;border-radius:8px;background:#000}
.media .ttl{font-weight:650;font-size:16px;margin:10px 0 4px}
.media.left{text-align:left;align-items:stretch;justify-content:flex-start}
.quote{border-left:3px solid var(--blue);padding:6px 12px;margin:10px 0 0;white-space:pre-wrap;font-size:14.5px;line-height:1.45;text-align:left}
.play{background:var(--ink);color:#111;border:none;border-radius:20px;padding:7px 16px;font:inherit;font-size:13px;font-weight:650;cursor:pointer;margin-top:12px}
table.log{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px}
table.log td{padding:6px 8px;border-top:1px solid var(--line);vertical-align:top}
table.log td:first-child{font-family:Consolas,monospace;color:var(--muted);white-space:nowrap;width:86px}
table.log td:last-child{color:var(--muted)}
.line{display:flex;gap:10px;padding:8px 6px;border-top:1px solid var(--line);align-items:flex-start;text-align:left;border-radius:6px}
.line.playing{background:#2f3a48}
.line .who{font-size:12px;font-weight:700;min-width:78px;padding-top:2px}
.line .txt{flex:1;font-size:14px;line-height:1.4}
.line button{background:none;border:1px solid var(--line);color:var(--ink);border-radius:50%;width:26px;height:26px;cursor:pointer;flex:none}
.obs-title{font-weight:650;font-size:15px;margin:14px 0 4px}.obs-src{font-size:12.5px;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 2px}
.chip{font-size:12px;padding:3px 10px;border-radius:12px;border:1px solid var(--line)}
.chip.alert{background:#3d1f1f;border-color:#6b2c2c;color:#f3a6a6}.chip.warn{background:#3a2f17;border-color:#5f4b1d;color:#f0cf86}
.chip.info{background:#1e2c3d;border-color:#2f4664;color:#a9c8ee}.chip.good{background:#1d3427;border-color:#2c5a3e;color:#a7e0bf}
hr{border:none;border-top:1px solid var(--line);margin:18px 0}
.nav{display:flex;justify-content:space-between;align-items:center}
.nav button{font:inherit;font-size:14px;border-radius:22px;padding:8px 18px;cursor:pointer}
#prev{background:transparent;color:var(--ink);border:1px solid var(--line)}
#next{background:var(--ink);color:#111;border:none;font-weight:650}
.nav button:disabled{opacity:.3;cursor:default}
#counter{font-size:12.5px;color:var(--muted)}
.narr h3{font-size:15px;margin:18px 0 6px;display:flex;align-items:center;gap:8px}
.narr p{font-size:15px;line-height:1.55;margin:0}
details{margin-top:16px;font-size:13px}summary{cursor:pointer;color:var(--muted)}
table.kv{width:100%;border-collapse:collapse;margin-top:8px}table.kv td{padding:4px 6px;border-top:1px solid var(--line);vertical-align:top}
table.kv td:first-child{color:var(--muted);width:40%}
.badge{font-size:12.5px;margin:6px 0;padding:6px 10px;border-radius:6px;background:#2d2717}
.foot{font-size:12px;color:var(--muted);margin-top:16px}
#scenes{display:none;margin-top:10px;background:var(--panel);border-radius:10px;padding:6px;max-height:320px;overflow:auto}
#scenes.open{display:block}
#scenes div{padding:8px 10px;border-radius:6px;cursor:pointer;display:flex;justify-content:space-between;gap:10px;font-size:13.5px}
#scenes div:hover,#scenes div.on{background:#34353a}
#scenes span{color:var(--muted);font-size:12px;text-align:right}
.missing{color:var(--muted);font-size:13px}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const SC = D.story.scenes; const $ = id => document.getElementById(id);
const flat = []; SC.forEach((s, i) => s.steps.forEach((st, j) => flat.push([i, j])));
let k = 0;
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const WAVE = '<svg width="34" height="28" viewBox="0 0 34 28" fill="#f2f2f3"><rect x="1" y="11" width="3" height="6" rx="1.5"/><rect x="7" y="7" width="3" height="14" rx="1.5"/><rect x="13" y="2" width="3" height="24" rx="1.5"/><rect x="19" y="6" width="3" height="16" rx="1.5"/><rect x="25" y="9" width="3" height="10" rx="1.5"/><rect x="31" y="12" width="2" height="4" rx="1"/></svg>';
const DOC = '<svg width="28" height="32" viewBox="0 0 28 32" fill="none" stroke="#f2f2f3" stroke-width="2"><path d="M4 2h13l7 7v21H4z"/><path d="M17 2v7h7M8 16h12M8 21h12M8 26h8"/></svg>';
const LOG = '<svg width="30" height="28" viewBox="0 0 30 28" fill="none" stroke="#f2f2f3" stroke-width="2"><rect x="2" y="2" width="26" height="24" rx="3"/><path d="M2 9h26M10 9v17"/></svg>';

function stop() { document.querySelectorAll('video,audio').forEach(m => { m.pause(); m.ontimeupdate = null; });
  document.querySelectorAll('.line.playing').forEach(l => l.classList.remove('playing')); }
function stretch(m, a, b, line) { stop(); m.currentTime = a || 0; m.play(); if (line) line.classList.add('playing');
  m.ontimeupdate = () => { if (b != null && m.currentTime >= b) { m.pause(); m.ontimeupdate = null; if (line) line.classList.remove('playing'); } }; }

function media(st) {
  const ev = st.evidence;
  if (st.kind === 'log' || st.kind === 'single-log') {
    return `<div class="media left"><div style="display:flex;gap:10px;align-items:center">${LOG}<div><div class="ttl" style="margin:0">${esc(st.file)}</div>
      <div class="small muted">Log rows, read by code one row at a time</div></div></div>
      <table class="log">${st.rows.map(r => `<tr><td>${esc(r.time)}</td><td>${esc(r.what)}</td><td>${esc(r.detail)}</td></tr>`).join('')}</table></div>`;
  }
  if (st.kind === 'audio' || st.kind === 'single-audio') {
    const src = ev.src && !ev.missing ? `<audio id="aud" preload="metadata" src="${esc(ev.src)}"></audio>` : '';
    if (st.kind === 'audio') {
      return `<div class="media left">${src}<div style="display:flex;gap:12px;align-items:center">${WAVE}<div><div class="ttl" style="margin:0">${esc(st.heading)}</div>
        <div class="small muted">${esc(st.summary)}</div></div></div>
        <div style="margin-top:10px">${st.lines.map((l, i) => `<div class="line" data-i="${i}"><button title="Play this line">&#9654;</button>
        <div class="who">${esc(l.speaker)}</div><div class="txt">${esc(l.text)}</div></div>`).join('')}</div>
        ${src ? '' : `<div class="missing">${esc(ev.missing || 'The recording is not available to this page.')}</div>`}</div>`;
    }
    return `<div class="media">${src}${WAVE}<div class="ttl">Audio recording</div><div class="small muted">${esc(st.file)} · ${esc(st.source)}</div>
      ${src ? '<button class="play" id="pm">&#9654; Play what was said</button>' : `<div class="missing">${esc(ev.missing || '')}</div>`}</div>`;
  }
  if (st.kind === 'single-video' || st.kind === 'video') {
    if (!ev.src || ev.missing) return `<div class="media"><div class="ttl">Video clip</div><div class="missing">${esc(ev.missing || 'not available')}</div></div>`;
    return `<div class="media"><video id="vid" preload="metadata" ${ev.poster ? `poster="${esc(ev.poster)}"` : ''} controls>
      <source src="${esc(ev.src)}${ev.start != null ? '#t=' + ev.start : ''}" type="video/mp4"></video>
      <button class="play" id="pm">&#9654; Play this moment</button>
      <div class="small muted" style="margin-top:8px">${esc(st.file)} · camera ${esc(ev.camera || '?')}${ev.start != null ? ` · ${ev.start}–${ev.end ?? '?'} s into the clip` : ''}</div></div>`;
  }
  const full = ev.full_text ? `<details style="text-align:left"><summary>Show the whole document</summary><pre style="white-space:pre-wrap;font-size:12.5px;max-height:300px;overflow:auto">${esc(ev.full_text)}</pre></details>` : '';
  return `<div class="media left"><div style="display:flex;gap:12px;align-items:center">${DOC}<div><div class="ttl" style="margin:0">${esc(st.file)}</div>
    <div class="small muted">${esc(ev.doc_type || 'document')}</div></div></div><div class="quote">${esc(ev.excerpt || '')}</div>${full}</div>`;
}

function render() {
  stop();
  const [si, sj] = flat[k], sc = SC[si], st = sc.steps[sj];
  $('segs').innerHTML = SC.map((s, i) => `<div class="seg ${i < si ? 'done' : i === si ? 'on' : ''}" data-s="${i}" title="${esc(s.title)}"></div>`).join('');
  $('segs').querySelectorAll('.seg').forEach(el => el.onclick = () => jumpScene(+el.dataset.s));
  $('sceneTitle').textContent = `Scene ${si + 1} of ${SC.length} · ${sc.title}`;
  $('t0').textContent = sc.start || (sc.untimed ? 'no time' : ''); $('t1').textContent = sc.end || '';
  $('now').textContent = st.time;
  $('stepTitle').textContent = sc.steps.length > 1 ? `Evidence ${sj + 1} of ${sc.steps.length} in this scene` : 'Evidence in this scene';
  $('tag').textContent = {log: 'Log', 'single-log': 'Log', audio: 'Audio', 'single-audio': 'Audio', 'single-video': 'Video', video: 'Video'}[st.kind] || 'Document';
  $('dots').innerHTML = sc.steps.length > 1 && sc.steps.length <= 40 ? sc.steps.map((_, j) => `<i class="${j === sj ? 'on' : ''}"></i>`).join('') : '';
  let h = media(st);
  if (st.kind === 'single-audio' || st.kind === 'single-video') {
    h += `<div class="obs-title">${esc(st.heading)}</div><div class="obs-src">${esc(st.source)} · ${esc(st.time)}</div>`;
  } else if (st.kind === 'single-text') {
    h += `<div class="obs-src" style="margin-top:12px">${esc(st.source)} · ${esc(st.time)}</div>`;
  }
  h += `<div class="chips">${(st.chips || []).map(([t, c]) => `<span class="chip ${c}">${esc(t)}</span>`).join('')}</div>`;
  $('body').innerHTML = h;
  const narr = st.narration || st.summary || '';
  $('narr').textContent = narr;
  $('narrby').textContent = st.narration_by === 'llm' ? 'Worded by the AI from the code’s narration and checked against it.' : 'Written by code from the evidence.';
  const e = st.event || {};
  let d = '';
  if (e.id) d += `<div class="small" style="margin:8px 0">Timeline event <b>${esc(e.id)}</b> · ${esc(e.type)} · ${esc(e.basis)}</div>`;
  if (e.people && e.people.length) d += `<div class="small muted">People: ${esc(e.people.join(', '))}</div>`;
  (e.led_to || []).forEach(c => d += `<div class="small muted">Led to ${esc(c.target)} (${esc(c.kind)}${c.possible ? ', possible' : ''})</div>`);
  if (e.conflict) d += `<div class="badge">Uncertain: ${esc(e.conflict)}</div>`;
  (e.badges || []).forEach(b => d += `<div class="badge">Review ${esc(b.round)} (${esc(b.about)}, ${esc(b.severity)}): ${esc(b.objection)} — <b>${esc(String(b.status).replace('_', ' '))}</b></div>`);
  d += `<table class="kv">${(st.details || []).map(([a, b]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join('')}</table>`;
  d += `<div class="small muted" style="margin-top:6px">Observations: ${esc(st.ids.join(', '))}</div>`;
  $('det').innerHTML = d;
  $('prev').disabled = k === 0; $('next').disabled = k === flat.length - 1;
  $('next').innerHTML = k === flat.length - 1 ? 'End' : (sj === sc.steps.length - 1 ? 'Next scene &#8250;' : 'Next evidence &#8250;');
  $('counter').textContent = `${k + 1} / ${flat.length}`;
  $('scenes').querySelectorAll('div').forEach((el, i) => el.classList.toggle('on', i === si));
  const m = $('vid') || $('aud');
  if (m && $('pm')) $('pm').onclick = () => stretch(m, st.evidence.start, st.evidence.end);
  if (m) document.querySelectorAll('.line').forEach(el => el.querySelector('button').onclick = () => {
    const l = st.lines[+el.dataset.i]; stretch(m, l.start, l.end, el); });
  history.replaceState(null, '', '#' + st.ids[0]);
}
function go(n) { k = Math.max(0, Math.min(flat.length - 1, n)); render(); }
function jumpScene(i) { go(flat.findIndex(([a]) => a === i)); }
$('scenes').innerHTML = SC.map((s, i) => `<div data-s="${i}"><b>${i + 1}. ${esc(s.title)}</b><span>${s.count} observation(s)<br>${esc(s.sources.join(', '))}</span></div>`).join('');
$('scenes').querySelectorAll('div').forEach(el => el.onclick = () => { jumpScene(+el.dataset.s); $('scenes').classList.remove('open'); });
$('allScenes').onclick = () => $('scenes').classList.toggle('open');
$('prev').onclick = () => go(k - 1); $('next').onclick = () => go(k + 1);
document.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') go(k - 1); if (e.key === 'ArrowRight') go(k + 1); });
if (flat.length) { const h = location.hash.slice(1); const at = flat.findIndex(([a, b]) => SC[a].steps[b].ids.includes(h)); go(at >= 0 ? at : 0); }
else $('main').innerHTML = '<p>This timeline has no observations to show.</p>';
"""


def to_html(model: dict) -> str:
    story = build_story(model)
    data = json.dumps({"story": story}, ensure_ascii=False).replace("</", "<\\/")
    esc = lambda s: str(s or "").replace("&", "&amp;").replace("<", "&lt;")      # noqa: E731
    notes = "".join(f'<div class="foot">{esc(n)}</div>' for n in model.get("media_notes") or [])
    n_obs = len(model.get("sequence") or [])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reconstruction - {esc(model['case_id'])}</title><style>{CSS}</style></head><body><div class="wrap"><div class="card" id="main">
<div class="top"><div><h1>ForenSynth — Narrative Reconstruction</h1>
<div class="small muted">{esc(model['case_id'])} · {n_obs} observations in {len(story['scenes'])} scenes · timeline {esc(model.get('timeline_version'))}</div></div>
<span class="status {esc(model.get('status'))}" title="{esc(model.get('why'))}">{esc(model.get('status'))}</span></div>
<div class="scene-row"><span class="eyebrow" id="sceneTitle"></span><button class="ghost" id="allScenes">All scenes &#9662;</button></div>
<div id="scenes"></div>
<div id="segs"></div>
<div class="ticks"><span id="t0"></span><span id="now"></span><span id="t1"></span></div>
<div class="stephead"><b id="stepTitle"></b><span class="tag" id="tag"></span></div>
<div class="dots" id="dots"></div>
<div id="body"></div>
<hr><div class="nav"><button id="prev">&#8249; Previous</button><span id="counter"></span><button id="next">Next &#8250;</button></div>
<div class="narr"><h3>&#128264; Narration</h3><p id="narr"></p><div class="small muted" id="narrby" style="margin-top:6px"></div></div>
<details><summary>Details and provenance</summary><div id="det"></div></details>
<div class="foot">{esc(model['disclaimer'])} Use the arrow keys to move through the evidence.</div>{notes}
</div></div><script type="application/json" id="data">{data}</script><script>{JS}</script></body></html>"""


def write(model: dict, out_dir: Path, case_id: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{case_id}_reconstruction.html"
    path.write_text(to_html(model), encoding="utf-8")
    (out_dir / f"{case_id}_reconstruction.json").write_text(json.dumps(model, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
