// _moves: montaji's move names and timing (engine/moves.py), shared by the engine's own pages (_text, _shape)
const clamp = p => p < 0 ? 0 : p > 1 ? 1 : p;
const outCubic = p => 1 - Math.pow(1 - p, 3), inCubic = p => p * p * p;
const outBack = (p, s = 1.7) => { p -= 1; return p * p * ((s + 1) * p + s) + 1; };
const outElastic = p => (p === 0 || p === 1) ? p : Math.pow(2, -10 * p) * Math.sin((p * 10 - 0.75) * (2 * Math.PI) / 3) + 1;
const ENTER = {
  none(s, p) {},
  fade(s, p) { s.alpha *= outCubic(p); },
  rise(s, p) { const e = outCubic(p); s.alpha *= e; s.dy += (1 - e) * 70; s.blur += (1 - e) * 6; },
  drop(s, p) { const e = outCubic(p); s.alpha *= e; s.dy -= (1 - e) * 70; s.blur += (1 - e) * 6; },
  pop(s, p) { s.scale *= 0.55 + 0.45 * outBack(p, 2.2); s.alpha *= clamp(p * 3); },
  slam(s, p) { const e = outCubic(p); s.scale *= 1 + 1.4 * (1 - e); s.alpha *= clamp(p * 2.5); s.blur += (1 - p) * 9; s.bright = 1 + 0.6 * (1 - e); },
  slide(s, p) { const e = outCubic(p); s.alpha *= clamp(p * 2); s.dx += (1 - e) * 220; s.blurx = (1 - e) * 14; },
  'slide-l'(s, p) { const e = outCubic(p); s.alpha *= clamp(p * 2); s.dx -= (1 - e) * 220; s.blurx = (1 - e) * 14; },
  focus(s, p) { s.blur += (1 - outCubic(p)) * 22; s.alpha *= clamp(p * 1.6); s.scale *= 1.06 - 0.06 * outCubic(p); },
  wipe(s, p) { s.reveal = outCubic(p); },
  words(s, p) { s.words = p; },
  draw(s, p) { s.draw = outCubic(p); },
  cap(s, p) { s.scale *= 0.9 + 0.1 * outBack(p, 2.0); s.alpha *= clamp(p * 2.5); },  // the caption's own quick pop
  type(s, p) {},
  decrypt(s, p) {},
  spring(s, p) { s.scale *= p > 0 ? outElastic(p) : 0.01; s.alpha *= clamp(p * 4); },
};
const FX = {
  pulse(s, t) { s.scale *= 1 + 0.025 * Math.sin(t * 2 * Math.PI / 1.2); },
  float(s, t) { s.dy += 7 * Math.sin(t * 2 * Math.PI / 2.4); },
  beat(s, t) { if (t < 0.35) s.scale *= 1 + 0.12 * Math.sin(Math.PI * t / 0.35); },
  shake(s, t) { if (t < 0.45) { const k = 1 - t / 0.45; s.dx += 9 * k * Math.sin(t * 90); s.rot += 2 * k * Math.sin(t * 70); } },
  shine(s, t) { if (t < 0.9) s.shine = t / 0.9; },
  tilt(s, t) { s.rot += -4; },
  drift(s, t, d) { s.scale *= 1 + 0.06 * clamp(t / Math.max(d, 0.1)); },
};
const EXIT = {
  none(s, p) { if (p >= 1) s.alpha = 0; },
  fade(s, p) { s.alpha *= 1 - p; },
  sink(s, p) { s.alpha *= 1 - p; s.dy += inCubic(p) * 60; s.blur += p * 5; },
  lift(s, p) { s.alpha *= 1 - p; s.dy -= inCubic(p) * 60; s.blur += p * 5; },
  shrink(s, p) { s.scale *= 1 - 0.6 * inCubic(p); s.alpha *= 1 - p; },
  blur(s, p) { s.blur += p * 22; s.alpha *= 1 - p; },
  wipe(s, p) { s.reveal = 1 - outCubic(p); },
};
const dur = M.dur, tin = Math.min(V.tin ?? 0.4, dur * 0.5), tout = Math.min(V.tout ?? 0.3, dur * 0.4);
function state(t) {
  const s = { alpha: 1, dx: 0, dy: 0, scale: 1, blur: 0, blurx: 0, reveal: 1, words: 1, shine: -1, rot: 0, bright: 1, draw: 1 };
  if (t < tin && tin > 0) (ENTER[V.enter] || ENTER.fade)(s, t / tin);
  else for (const n of (V.fx || [])) if (FX[n]) FX[n](s, t - tin, dur - tin - tout);
  if (t > dur - tout && tout > 0) (EXIT[V.exit] || EXIT.fade)(s, (t - (dur - tout)) / tout);
  return s;
}

