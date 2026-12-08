// _card: shared helpers for montaji's info cards (price-tag, versus, checklist, ...). Time comes from seek(t).
const M = window.MONTAJI, V = M.vars || {};
const cl = x => Math.max(0, Math.min(1, x)), out = p => 1 - Math.pow(1 - p, 3), inq = p => p * p * p;
const back = (p, s = 1.7) => { p -= 1; return p * p * ((s + 1) * p + s) + 1; };
const $ = s => document.querySelector(s);
const el = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
const num = (v, d = 0) => Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
// the card's whole-life envelope: fades/scales in over `a` s, out over the last `b` s
function life(t, a = 0.35, b = 0.3) { const D = M.dur; return { i: cl(t / a), o: cl((t - (D - b)) / b) }; }
function place(node, ydef) { node.style.top = ((V.y ?? ydef) * 100) + '%'; }
function list(v, sep = '|') { if (Array.isArray(v)) return v; return String(v || '').split(sep).map(s => s.trim()).filter(Boolean); }
