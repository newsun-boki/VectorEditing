function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const f = n => Number(n).toFixed(2);
  const level = mix(260, 180, u);
  const hue = v < 0.5 ? mix(202, 164, v * 2) : mix(164, 282, (v - 0.5) * 2);
  const liquid = `hsl(${f(hue)},${f(mix(64, 72, v))}%,${f(mix(47, 54, v))}%)`;
  const light = `hsl(${f(hue)},${f(mix(53, 78, v))}%,${f(mix(68, 70, v))}%)`;
  const pop = v * 38;
  const bubbleOpacity = 0.25 + 0.7 * v;
  const sparks = [
    [116, 76, 3], [202, 85, 2.5], [105, 128, 2], [216, 143, 2.5],
    [91, 184, 2], [230, 193, 2], [110, 159, 2.5], [207, 168, 2]
  ];
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/><defs>
  <linearGradient id="glass" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#d8f2f5"/><stop offset=".35" stop-color="#f4ffff"/><stop offset=".7" stop-color="#c6e8ef"/><stop offset="1" stop-color="#eaf9fa"/></linearGradient>
  <linearGradient id="potion" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${light}"/><stop offset=".28" stop-color="${liquid}"/><stop offset="1" stop-color="${liquid}"/></linearGradient>
  <radialGradient id="glow"><stop stop-color="#f5a9ff" stop-opacity=".75"/><stop offset="1" stop-color="#b834df" stop-opacity="0"/></radialGradient>
  <clipPath id="inside"><path d="M143 120 L143 158 Q143 167 132 173 C105 184 90 205 90 232 Q90 289 160 300 Q230 289 230 232 C230 205 215 184 188 173 Q177 167 177 158 L177 120 Z"/></clipPath></defs>`;
  if (v > .65) s += `<ellipse cx="160" cy="157" rx="90" ry="100" fill="url(#glow)" opacity="${f((v - .65) * 1.4)}"/>`;
  s += `<path d="M143 106 L143 158 Q143 167 132 173 C105 184 90 205 90 232 Q90 289 160 300 Q230 289 230 232 C230 205 215 184 188 173 Q177 167 177 158 L177 106 Z" fill="url(#glass)" stroke="#8eb5c2" stroke-width="4"/>
  <g clip-path="url(#inside)"><rect x="88" y="${f(level)}" width="144" height="${f(303-level)}" fill="url(#potion)"/><path d="M91 ${f(level)} Q124 ${f(level+10)} 160 ${f(level)} Q197 ${f(level-8)} 229 ${f(level)}" fill="none" stroke="${light}" stroke-width="4" opacity=".8"/>
  <path d="M99 247 Q126 275 160 280 Q196 275 221 247" fill="none" stroke="${light}" stroke-width="3" opacity=".35"/>`;
  for (let i = 0; i < 8; i++) {
    const x = 111 + ((i * 37) % 98), y = 280 - ((i * 31) % 75);
    const r = 2.2 + (i % 3) * 1.3;
    const by = y - v * (8 + (i % 4) * 6);
    s += `<circle cx="${x}" cy="${f(by)}" r="${f(r)}" fill="#d9fffc" opacity="${f(bubbleOpacity * (0.55 + (i % 3) * .15))}"/>`;
  }
  s += `</g><path d="M143 124 L143 158 Q143 167 132 173 C105 184 90 205 90 232 Q90 289 160 300 Q230 289 230 232 C230 205 215 184 188 173 Q177 167 177 158 L177 124" fill="none" stroke="#8eb5c2" stroke-width="4"/>
  <path d="M128 105 Q160 97 192 105 L190 116 Q160 123 130 116 Z" fill="#d8f1f4" stroke="#91b6c2" stroke-width="4"/><ellipse cx="160" cy="104" rx="32" ry="9" fill="#e9fbfc" stroke="#91b6c2" stroke-width="4"/><ellipse cx="160" cy="104" rx="23" ry="4.5" fill="#a9d3dc"/>
  <path d="M134 127 L134 164 Q134 173 124 180 Q104 193 99 215" fill="none" stroke="#ffffff" stroke-width="5" stroke-linecap="round" opacity=".8"/>
  <g transform="translate(0 ${f(-pop)})"><path d="M145 38 Q160 42 176 45 L187 57 L173 73 Q169 77 164 72 L143 57 Z" fill="#b97c45"/><path d="M145 38 Q160 42 176 45 L187 57 Q174 68 143 57 Z" fill="#d29a5d"/><path d="M143 57 L164 72" stroke="#986339" stroke-width="2"/></g>`;
  if (v > .3) {
    const op = f((v - .3) / .7);
    s += `<g fill="#bcefe5" opacity="${op}"><circle cx="141" cy="90" r="10"/><circle cx="151" cy="82" r="12"/><circle cx="163" cy="90" r="9"/><circle cx="153" cy="72" r="5"/></g><path d="M151 94 Q132 86 144 78 Q154 72 149 64" fill="none" stroke="#bcefe5" stroke-width="8" stroke-linecap="round" opacity="${op}"/>`;
  }
  if (v > .7) {
    for (let i = 0; i < sparks.length; i++) {
      const [x, y, r] = sparks[i];
      s += `<path d="M${x} ${y-r*2} L${x+r*.55} ${y-r*.55} L${x+r*2} ${y} L${x+r*.55} ${y+r*.55} L${x} ${y+r*2} L${x-r*.55} ${y+r*.55} L${x-r*2} ${y} L${x-r*.55} ${y-r*.55} Z" fill="#e5a5ff" opacity="${f((v-.7)*2.3)}"/>`;
    }
  }
  return s + `</svg>`;
}
