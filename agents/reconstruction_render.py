"""
ForenSynth - the interactive reconstruction page.

One self-contained HTML file (no internet, no framework) drawing the data of
reconstruction_builder.py. The page only draws and navigates: it never
reorders, re-times or changes an observation.

  timeline     every observation at its corrected time (a window as a bar),
               a pin at the selected one, a sliding window over long or dense
               incidents, an overview strip of the whole, and a track for
               observations whose time is not known
  evidence     the real video clip (paused on the moment; plays only when
               asked), the real audio (the observation's own stretch), or the
               document's words
  narration    what the observation records, how it is known, what it adds
  details      provenance, only what is known
  navigation   Previous / Next and the arrow keys, one observation at a time;
               observations with the same time keep the pin where it is
"""
from __future__ import annotations

import json
from pathlib import Path

CSS = r"""
:root{--ink:#1f2933;--muted:#6b7480;--line:#d9dee5;--accent:#1f4e79;--video:#2f6f4e;--audio:#8a5a00;--text:#44546a;
--fir:#9b2c2c;--bg:#f7f8fa}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Arial,sans-serif;color:var(--ink);background:var(--bg)}
header{padding:14px 22px;background:#fff;border-bottom:1px solid var(--line)}
h1{font-size:19px;margin:0 0 2px}.muted{color:var(--muted)}.small{font-size:12px}
.status{display:inline-block;padding:2px 8px;border-radius:10px;font-weight:600;font-size:12px;background:#e8eef6;color:var(--accent)}
.status.AMBIGUOUS{background:#fbebeb;color:var(--fir)}
main{max-width:1280px;margin:0 auto;padding:14px 22px}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:14px}
#overview{position:relative;height:18px;background:#eef1f5;border-radius:4px;cursor:pointer;margin-bottom:8px}
#overview .tick{position:absolute;top:4px;width:2px;height:10px;opacity:.55}
#overview .win{position:absolute;top:0;height:18px;border:2px solid var(--accent);border-radius:4px;background:rgba(31,78,121,.07)}
#overview .opin{position:absolute;top:-3px;width:3px;height:24px;background:var(--fir)}
#tl{position:relative;height:170px;border-top:1px solid var(--line);margin-top:22px;overflow:hidden}
#tl .axis{position:absolute;top:0;font-size:11px;color:var(--muted);transform:translateX(-50%);white-space:nowrap}
#tl .axisline{position:absolute;top:0;width:1px;height:6px;background:#aab3be}
.mk{position:absolute;width:14px;height:14px;border-radius:50%;border:2px solid #fff;cursor:pointer;transform:translate(-50%,0);
box-shadow:0 0 0 1px rgba(0,0,0,.25)}.mk.sel{box-shadow:0 0 0 3px var(--fir);z-index:3}
.bar{position:absolute;height:10px;border-radius:5px;opacity:.55;cursor:pointer}.bar.sel{opacity:.95;outline:2px solid var(--fir)}
.video{background:var(--video)}.audio{background:var(--audio)}.text{background:var(--text)}.fir{background:var(--fir)}
#pin{position:absolute;top:18px;bottom:0;width:3px;background:var(--fir);transform:translateX(-1px);z-index:2;transition:left .25s}
#pinlabel{position:absolute;top:-20px;transform:translateX(-50%);background:var(--fir);color:#fff;font-size:12px;
padding:1px 7px;border-radius:9px;white-space:nowrap;font-weight:600}
#bracket{position:absolute;top:18px;height:8px;border:2px solid var(--fir);border-top:none;z-index:2}
#untimed{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;align-items:center}
.chip{font-size:12px;padding:2px 8px;border-radius:10px;border:1px solid var(--line);background:#fff;cursor:pointer}
.chip.sel{border-color:var(--fir);box-shadow:0 0 0 2px rgba(155,44,44,.25)}
#nav{display:flex;align-items:center;gap:10px;margin:10px 0}
button{font:inherit;padding:6px 14px;border-radius:6px;border:1px solid var(--accent);background:var(--accent);color:#fff;cursor:pointer}
button:disabled{opacity:.35;cursor:default}button.ghost{background:#fff;color:var(--accent)}
#pos{font-weight:600}#when{color:var(--fir);font-weight:600}
.grid{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:14px}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
#evidence video{width:100%;max-height:420px;background:#000;border-radius:6px}
.ph{height:230px;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#eef1f5;border-radius:6px;
color:var(--muted);text-align:center;padding:12px}.ph .icon{font-size:54px;line-height:1}
.excerpt{background:#f4f6f9;border-left:4px solid var(--text);padding:10px 12px;margin:8px 0;white-space:pre-wrap}
.alleged{display:inline-block;background:#fbebeb;color:var(--fir);font-weight:700;font-size:11px;padding:2px 7px;border-radius:4px}
pre.full{white-space:pre-wrap;max-height:360px;overflow:auto;background:#f6f6f6;padding:10px;font-size:12px}
.people span{display:inline-block;margin:2px 6px 2px 0;padding:2px 8px;border-radius:10px;background:#eef1f5;font-size:12px}
.badge{font-size:12px;margin:4px 0;padding:4px 8px;border-radius:5px;background:#fff7e6;border-left:3px solid #b07d12}
.badge.resolved{background:#eef7ee;border-left-color:var(--video)}
table.kv{border-collapse:collapse;width:100%;font-size:12px}table.kv td{border-top:1px solid var(--line);padding:3px 6px;vertical-align:top}
table.kv td:first-child{color:var(--muted);width:42%}
.legend span{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px;vertical-align:middle}
a.jump{color:var(--accent);cursor:pointer;text-decoration:underline}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const S = D.sequence; let cur = 0;
const $ = id => document.getElementById(id);
const ms = t => t ? Date.parse(t.length > 19 ? t : t + (t.length === 10 ? 'T00:00:00' : '')) : NaN;
const span = it => {                       // [start, end] in ms, or null for no time
  const t = it.time;
  if (t.kind === 'point') return [ms(t.t), t.end ? ms(t.end) : ms(t.t)];
  if (t.kind === 'window') {
    const a = ms(t.from), b = ms(t.to);
    if (isNaN(a) && isNaN(b)) return null;
    return [isNaN(a) ? R0 : a, isNaN(b) ? R1 : b];
  }
  return null;
};
const R0 = D.range ? ms(D.range.from) : 0, R1 = D.range ? Math.max(ms(D.range.to), ms(D.range.from) + 60000) : 1;
const cls = it => it.fir ? 'fir' : (it.modality || 'text');
const fmt = x => new Date(x).toLocaleString('en-GB', {day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit'});
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));

function visibleWindow() {                 // the whole incident, or a window that slides with the selection
  const times = [...new Set(S.map(span).filter(Boolean).map(s => s[0]))].sort((a, b) => a - b);
  if (!times.length) return [R0, R1];
  const sp = span(S[cur]);
  if (R1 - R0 <= 2 * 3600e3 || times.length <= 12 || !sp) return [R0 - (R1 - R0) * .03, R1 + (R1 - R0) * .03];
  let i = times.findIndex(t => t >= sp[0]); if (i < 0) i = times.length - 1;
  let lo = times[Math.max(0, i - 6)], hi = times[Math.min(times.length - 1, i + 6)];
  lo = Math.min(lo, sp[0]); hi = Math.max(hi, sp[1]);
  const w = Math.max(hi - lo, 10 * 60e3), pad = w * .08;
  return [Math.max(R0 - pad, lo - pad), Math.min(R1 + pad, lo + w + pad)];
}

function drawTimeline() {
  const tl = $('tl'), W = tl.clientWidth, [v0, v1] = visibleWindow(), x = t => (t - v0) / (v1 - v0) * W;
  let h = '';
  for (let k = 0; k <= 6; k++) {
    const t = v0 + (v1 - v0) * k / 6;
    h += `<div class="axisline" style="left:${x(t)}px"></div><div class="axis" style="left:${x(t)}px;top:${tl.clientHeight - 16}px">${fmt(t)}</div>`;
  }
  const lanes = [];                        // same or close times stack, never shifted in time
  S.forEach((it, n) => {
    const s = span(it); if (!s || s[1] < v0 || s[0] > v1) return;
    const a = x(s[0]), b = x(s[1]), bar = it.time.kind === 'window' || b - a > 4;
    let lane = 0; while (lanes[lane] !== undefined && lanes[lane] > a - 16) lane++;
    lanes[lane] = Math.max(b, a + 16);
    const top = 34 + lane * 18;
    h += bar ? `<div class="bar ${cls(it)}${n === cur ? ' sel' : ''}" data-n="${n}" title="${esc(it.id)} ${esc(it.title)}"
                 style="left:${Math.max(a, -4)}px;width:${Math.max(b - a, 6)}px;top:${top + 2}px"></div>`
             : `<div class="mk ${cls(it)}${n === cur ? ' sel' : ''}" data-n="${n}" title="${esc(it.id)} ${esc(it.title)}"
                 style="left:${a}px;top:${top}px"></div>`;
  });
  const s = span(S[cur]);
  if (s) {
    const a = x(s[0]), b = x(s[1]), mid = S[cur].time.kind === 'window' ? (a + b) / 2 : a;
    h += `<div id="pin" style="left:${mid}px"><div id="pinlabel">${S[cur].time.kind === 'window' ? 'window' : fmt(s[0])}</div></div>`;
    if (S[cur].time.kind === 'window') h += `<div id="bracket" style="left:${a}px;width:${Math.max(b - a, 4)}px"></div>`;
  }
  tl.innerHTML = h;
  tl.querySelectorAll('[data-n]').forEach(el => el.onclick = () => go(+el.dataset.n));
  // the whole incident, and where the visible window and the selection sit in it
  const ov = $('overview'), OW = ov.clientWidth, ox = t => (t - R0) / ((R1 - R0) || 1) * OW;
  let o = '';
  S.forEach((it, n) => { const q = span(it); if (q) o += `<div class="tick ${cls(it)}" style="left:${ox(q[0])}px"></div>`; });
  o += `<div class="win" style="left:${Math.max(0, ox(v0))}px;width:${Math.min(OW, ox(v1)) - Math.max(0, ox(v0))}px"></div>`;
  if (s) o += `<div class="opin" style="left:${ox(s[0])}px"></div>`;
  ov.innerHTML = o;
  ov.onclick = e => {                     // jump to the observation nearest the clicked time
    const t = R0 + e.offsetX / OW * (R1 - R0);
    let best = -1, d = Infinity;
    S.forEach((it, n) => { const q = span(it); if (q && Math.abs(q[0] - t) < d) { d = Math.abs(q[0] - t); best = n; } });
    if (best >= 0) go(best);
  };
  const un = S.map((it, n) => [it, n]).filter(([it]) => !span(it));
  $('untimed').innerHTML = un.length ? '<span class="small muted">Time not known (in the timeline\'s order):</span>' +
    un.map(([it, n]) => `<span class="chip${n === cur ? ' sel' : ''}" data-n="${n}">${esc(it.id)}</span>`).join('') : '';
  $('untimed').querySelectorAll('[data-n]').forEach(el => el.onclick = () => go(+el.dataset.n));
}

function stopMedia() { document.querySelectorAll('video,audio').forEach(m => m.pause()); }

function playStretch(el, a, b) {          // only the observation's own stretch, then stop
  stopMedia(); el.currentTime = a || 0; el.play();
  el.ontimeupdate = () => { if (b != null && el.currentTime >= b) { el.pause(); el.ontimeupdate = null; } };
}

function drawEvidence(it) {
  const ev = it.evidence, box = $('evidence');
  const missing = m => `<div class="ph"><div class="icon">${m}</div><div>${esc(ev.missing)}</div><div class="small">${esc(ev.file || '')}</div></div>`;
  let h = '';
  if (it.fir) h += '<span class="alleged">ALLEGED - FROM THE COMPLAINT</span> ';
  if (it.modality === 'video') {
    if (ev.missing || !ev.src) h += missing('&#127909;');
    else {
      h += `<video id="vid" preload="metadata" ${ev.poster ? `poster="${esc(ev.poster)}"` : ''} controls>
              <source src="${esc(ev.src)}${ev.start != null ? '#t=' + ev.start : ''}" type="video/mp4"></video>
            <div style="margin-top:6px"><button id="playMoment">&#9654; Play this moment</button>
            <button class="ghost" id="playAll">Play whole clip</button></div>
            <div class="small muted">Evidence ${esc(ev.evidence_id)} - camera ${esc(ev.camera || '?')} - viewing copy (${esc(ev.how)})
            ${ev.start != null ? '- this moment: ' + ev.start + ' s to ' + (ev.end != null ? ev.end : '?') + ' s into the clip' : ''}</div>`;
    }
  } else if (it.modality === 'audio') {
    h += `<div class="ph" style="height:150px"><div class="icon">&#127908;</div><div>${esc(ev.recording_type || 'recording')} - ${esc(ev.speaker || '')}</div></div>`;
    if (ev.missing || !ev.src) h += `<div class="small muted">${esc(ev.missing || 'the recording is not available')}</div>`;
    else h += `<audio id="aud" preload="metadata" controls src="${esc(ev.src)}" style="width:100%;margin-top:8px"></audio>
               <div><button id="playMoment">&#9654; Play what was said</button> <button class="ghost" id="playAll">Play whole recording</button></div>
               <div class="small muted">Evidence ${esc(ev.evidence_id)} ${ev.start != null ? '- ' + ev.start + ' s to ' + ev.end + ' s' : ''}</div>`;
  } else {
    h += `<div class="ph" style="height:110px"><div class="icon">&#128196;</div><div>${esc(ev.doc_type || 'document')} - ${esc(ev.file)}</div></div>
          <div class="excerpt">${esc(ev.excerpt)}</div>`;
    if (ev.full_text) h += `<details><summary>View the complete text</summary><pre class="full">${esc(ev.full_text)}</pre></details>`;
    else if (ev.missing) h += `<div class="small muted">${esc(ev.missing)}</div>`;
  }
  box.innerHTML = h;
  const m = $('vid') || $('aud');
  if (m && $('playMoment')) {
    $('playMoment').onclick = () => playStretch(m, ev.start, ev.end);
    $('playAll').onclick = () => { stopMedia(); m.ontimeupdate = null; m.currentTime = 0; m.play(); };
  }
}

function drawStory(it) {
  const e = D.events.find(x => x.id === it.event);
  $('narration').textContent = it.narration;
  $('narrby').textContent = it.narration_by === 'llm' ? 'Worded by the AI from the code\'s narration, checked against it.' : 'Written from the observation and its event.';
  let h = `<div><b>${esc(e.id)}</b> - ${esc(e.event_type)} <span class="muted">${esc(e.definition)}</span></div>
           <div class="small">${esc(e.basis_words)} - ${e.independent_sources} independent source(s) - confidence ${esc(e.confidence)} (computed from the evidence)</div>`;
  if (e.location) h += `<div class="small">Where: ${esc(e.location)}</div>`;
  if (e.people.length) h += '<div class="people">' + e.people.map(p => `<span>${esc(p.name)} - ${esc(p.role)}${p.doubt ? ' - identity in doubt' : ''}</span>`).join('') + '</div>';
  e.led_to.forEach(c => { h += `<div class="small">Led to <a class="jump" data-ev="${esc(c.target)}">${esc(c.target)}</a> (${esc(c.kind)}${c.possible ? ', possible' : ''})</div>`; });
  if (e.conflict) h += `<div class="badge">Uncertain: ${esc(e.conflict)}</div>`;
  e.badges.forEach(b => { h += `<div class="badge ${b.status === 'resolved' ? 'resolved' : ''}">Review ${esc(b.round)} (${esc(b.about)}, ${esc(b.severity)}): ${esc(b.objection)} - <b>${esc(b.status.replace('_', ' '))}</b></div>`; });
  $('event').innerHTML = h;
  $('event').querySelectorAll('[data-ev]').forEach(a => a.onclick = () => { const n = S.findIndex(x => x.event === a.dataset.ev); if (n >= 0) go(n); });
  $('details').innerHTML = it.details.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join('');
}

function go(n) {
  if (!S.length) return;
  cur = Math.max(0, Math.min(S.length - 1, n));
  stopMedia();
  const it = S[cur], s = span(it);
  $('pos').textContent = `Observation ${cur + 1} of ${S.length}`;
  $('posev').textContent = `${it.id} - ${it.event}, account ${it.pos} of ${it.of}`;
  $('when').textContent = it.time.kind === 'point' ? fmt(s[0]) + (it.time.approximate ? ' (approximate)' : '')
    : it.time.kind === 'window' ? 'between ' + (it.time.from ? fmt(ms(it.time.from)) : '?') + ' and ' + (it.time.to ? fmt(ms(it.time.to)) : '?')
    : 'time not known';
  $('prev').disabled = cur === 0; $('next').disabled = cur === S.length - 1;
  drawTimeline(); drawEvidence(it); drawStory(it);
  history.replaceState(null, '', '#' + it.id);      // a link to this observation; no reload
}

$('prev').onclick = () => go(cur - 1); $('next').onclick = () => go(cur + 1);
document.addEventListener('keydown', e => {
  if (e.target.closest('input,textarea')) return;
  if (e.key === 'ArrowLeft') go(cur - 1); if (e.key === 'ArrowRight') go(cur + 1);
});
window.addEventListener('resize', () => S.length && drawTimeline());
const start = S.findIndex(x => '#' + x.id === location.hash);
if (S.length) go(start >= 0 ? start : 0);
else { $('main').innerHTML = '<div class="card">This timeline has no observations to show.</div>'; }
"""


def to_html(model: dict) -> str:
    data = json.dumps(model, ensure_ascii=False).replace("</", "<\\/")
    esc = lambda s: str(s or "").replace("&", "&amp;").replace("<", "&lt;")      # noqa: E731
    notes = "".join(f'<div class="small muted">{esc(n)}</div>' for n in model.get("media_notes") or [])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reconstruction - {esc(model['case_id'])}</title><style>{CSS}</style></head><body>
<header><h1>Interactive reconstruction - {esc(model['case_id'])} <span class="status {esc(model.get('status'))}">{esc(model.get('status'))}</span></h1>
<div class="small muted">Timeline {esc(model.get('timeline_version'))}. {esc(model.get('why'))}</div>
<div class="small muted">{esc(model['disclaimer'])}</div>
<div class="small legend">Evidence: <span class="video"></span>video <span class="audio"></span>audio <span class="text"></span>text
<span class="fir"></span>alleged (the complaint)</div>{notes}</header>
<main id="main">
<div class="card"><div id="overview" title="The whole incident: click to jump"></div><div id="tl"></div><div id="untimed"></div>
<div id="nav"><button id="prev">&#9664; Previous</button><button id="next">Next &#9654;</button>
<span id="pos"></span><span class="muted" id="posev"></span><span id="when"></span></div></div>
<div class="grid"><div class="card" id="evidence"></div>
<div><div class="card"><div id="narration"></div><div class="small muted" id="narrby" style="margin-top:6px"></div></div>
<div class="card" id="event"></div>
<div class="card"><details><summary>Details and provenance</summary><table class="kv" id="details"></table></details></div></div></div>
</main><script type="application/json" id="data">{data}</script><script>{JS}</script></body></html>"""


def write(model: dict, out_dir: Path, case_id: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{case_id}_reconstruction.html"
    path.write_text(to_html(model), encoding="utf-8")
    (out_dir / f"{case_id}_reconstruction.json").write_text(json.dumps(model, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
