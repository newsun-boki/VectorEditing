function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const f = n => Number(n).toFixed(2);
  const top = mix(96, 214, u);
  const wickY = top - 12;
  const mid = Math.exp(-Math.pow((u - 0.5) / 0.23, 2));
  const pool = Math.max(0, (u - 0.65) / 0.35);
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/>`;
  s += `<defs>
    <radialGradient id="glow"><stop stop-color="#ffe79a" stop-opacity=".48"/><stop offset="1" stop-color="#ffe79a" stop-opacity="0"/></radialGradient>
    <linearGradient id="wax" x1="0" x2="1"><stop stop-color="#f1d58b"/><stop offset=".22" stop-color="#fff0b4"/><stop offset=".68" stop-color="#f5df9d"/><stop offset="1" stop-color="#dfc078"/></linearGradient>
    <linearGradient id="dish" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#d0a052"/><stop offset=".5" stop-color="#ad7639"/><stop offset="1" stop-color="#d6aa62"/></linearGradient>
  </defs>`;
  s += `<ellipse cx="160" cy="281" rx="73" ry="5" fill="#eee9df"/>`;
  s += `<path d="M93 264 Q160 251 227 264 L224 278 Q160 293 96 278Z" fill="url(#dish)"/><ellipse cx="160" cy="264" rx="67" ry="7" fill="#c7954b"/><ellipse cx="160" cy="264" rx="57" ry="4.6" fill="#896039"/><ellipse cx="160" cy="263.5" rx="51" ry="2.8" fill="#d6ae69"/>`;
  if (pool > 0) s += `<path d="M108 265 Q160 258 212 265 Q205 274 160 274 Q116 274 108 265Z" fill="#f2d98e" opacity="${f(pool)}"/>`;
  const left = 126, right = 194;
  s += `<path d="M${left} ${f(top + 7)} Q${left} ${f(top)} 135 ${f(top)} L185 ${f(top)} Q${right} ${f(top)} ${right} ${f(top + 7)} L${right} 256 L${left} 256Z" fill="url(#wax)"/>`;
  s += `<path d="M132 ${f(top + 15)} Q132 ${f(top + 8)} 139 ${f(top + 8)} L181 ${f(top + 8)} Q188 ${f(top + 8)} 188 ${f(top + 15)} L188 252 L180 252 L180 ${f(top + 20)} Q180 ${f(top + 14)} 174 ${f(top + 14)} L146 ${f(top + 14)} Q140 ${f(top + 14)} 140 ${f(top + 20)} L140 252 L132 252Z" fill="#f7e3a1" opacity=".8"/>`;
  if (mid > 0.01) {
    const d = 5 + 12 * mid;
    s += `<path d="M132 ${f(top + 20)} Q132 ${f(top + 14)} 137 ${f(top + 14)} L137 ${f(top + 20 + d)} Q132 ${f(top + 20 + d + 5)} 132 ${f(top + 20 + d)}Z" fill="#f6df9b" opacity="${f(mid)}"/>`;
    s += `<path d="M183 ${f(top + 18)} Q188 ${f(top + 14)} 189 ${f(top + 20)} L189 ${f(top + 28 + d)} Q184 ${f(top + 33 + d)} 180 ${f(top + 27 + d)} L180 ${f(top + 20)}Z" fill="#e5c77c" opacity="${f(mid)}"/>`;
  }
  s += `<path d="M151 ${f(wickY + 5)} Q151 ${f(wickY)} 156 ${f(wickY)} L164 ${f(wickY)} Q169 ${f(wickY)} 169 ${f(wickY + 5)}Z" fill="#6e5940"/><path d="M157 ${f(wickY + 1)} L161 ${f(wickY + 1)} L162 ${f(wickY + 12)} L157 ${f(wickY + 12)}Z" fill="#382f28"/>`;
  if (v < 0.28) {
    const a = (0.28 - v) / 0.28;
    s += `<path d="M160 ${f(wickY)} C154 ${f(wickY - 9)} 166 ${f(wickY - 13)} 160 ${f(wickY - 21)} C155 ${f(wickY - 28)} 163 ${f(wickY - 32)} 160 ${f(wickY - 39)}" fill="none" stroke="#bcbcbc" stroke-width="2" stroke-linecap="round" opacity="${f(a * .8)}"/>`;
  }
  if (v >= 0.28) {
    const b = (v - 0.28) / 0.72;
    const h = mix(25, 44, b);
    if (v > 0.5) s += `<circle cx="160" cy="${f(wickY - h * .45)}" r="${f(25 + 15 * b)}" fill="url(#glow)" opacity="${f(b)}"/><circle cx="160" cy="${f(wickY - h * .45)}" r="${f(42 + 17 * b)}" fill="url(#glow)" opacity="${f(b * .55)}"/>`;
    s += `<path d="M160 ${f(wickY)} C${f(160 - h * .52)} ${f(wickY - h * .32)} ${f(158 - h * .22)} ${f(wickY - h * .75)} 160 ${f(wickY - h)} C${f(172 + h * .08)} ${f(wickY - h * .66)} ${f(171 + h * .05)} ${f(wickY - h * .28)} 160 ${f(wickY)}Z" fill="#f18a27"/>`;
    s += `<path d="M160 ${f(wickY - 2)} C155 ${f(wickY - 10)} 158 ${f(wickY - h * .55)} 161 ${f(wickY - h * .72)} C168 ${f(wickY - h * .42)} 167 ${f(wickY - 10)} 160 ${f(wickY - 2)}Z" fill="#ffd34e"/>`;
    if (v > 0.85) s += `<path d="M160 ${f(wickY - 4)} Q156 ${f(wickY - 13)} 161 ${f(wickY - h * .48)} Q166 ${f(wickY - 14)} 160 ${f(wickY - 4)}Z" fill="#fff4b6"/>`;
    if (v > 0.8) s += `<circle cx="139" cy="${f(wickY - 24)}" r="1.6" fill="#ffd65b"/><circle cx="181" cy="${f(wickY - 35)}" r="1.3" fill="#ffca4b"/><circle cx="176" cy="${f(wickY - 10)}" r="1" fill="#ffe88a"/>`;
  }
  s += `</svg>`;
  return s;
}
