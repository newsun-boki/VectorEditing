function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => Math.round(a + (b - a) * t);
  const hex = (a, b, t) => "#" + [1, 3, 5].map(i =>
    mix(parseInt(a.slice(i, i + 2), 16), parseInt(b.slice(i, i + 2), 16), t)
      .toString(16).padStart(2, "0")
  ).join("");
  const colors = v <= 0.5
    ? [hex("#6ee7b7", "#f59e0b", v * 2), hex("#10b981", "#d97706", v * 2)]
    : [hex("#f59e0b", "#e11d48", (v - 0.5) * 2), hex("#d97706", "#9f1239", (v - 0.5) * 2)];
  const [body, edge] = colors;
  const lift = 14 * u;
  const tilt = -7 * u;
  const steam = u < 0.18 ? 0 : (u - 0.18) / 0.82;
  const f = n => Number(n).toFixed(2);
  const lidTransform = `translate(160 ${f(142 - lift)}) rotate(${f(tilt)})`;
  const wisps = steam > 0 ? `
    <g fill="none" stroke="#eadcc4" stroke-width="${f(2 + 1.1 * u)}" stroke-linecap="round" opacity="${f(0.35 + 0.55 * steam)}">
      <path d="M58 146 C49 133 61 124 57 114 C54 106 48 101 56 94 C60 90 56 87 54 86"/>
      <path d="M169 ${f(131 - lift * .45)} C183 120 177 111 172 103 C167 94 170 89 179 86 C184 84 181 79 176 76"/>
      ${u > .68 ? `<path d="M72 139 C66 128 79 121 73 112 C69 106 71 99 78 94" stroke-width="3" opacity=".7"/>
      <path d="M187 ${f(132 - lift * .5)} C198 121 190 113 197 104 C203 96 199 91 193 88" stroke-width="3" opacity=".7"/>
      <path d="M137 ${f(136 - lift * .5)} C128 125 138 118 132 110" stroke-width="2.6" opacity=".65"/>` : ""}
    </g>` : "";
  const motif = v < 0.25
    ? `<path d="M137 205 Q151 188 164 199 Q153 218 137 205 Z" fill="#059669" opacity=".9"/><path d="M139 205 L160 199" stroke="#d1fae5" stroke-width="1.5"/>`
    : v > 0.75
      ? `<g fill="#f9a8b8" stroke="#fbbf24" stroke-width="1"><circle cx="160" cy="204" r="5"/><ellipse cx="160" cy="194" rx="4" ry="8"/><ellipse cx="160" cy="214" rx="4" ry="8"/><ellipse cx="150" cy="204" rx="8" ry="4"/><ellipse cx="170" cy="204" rx="8" ry="4"/></g>`
      : `<ellipse cx="160" cy="203" rx="12" ry="14" fill="none" stroke="#f8c34f" stroke-width="5"/><circle cx="160" cy="203" r="4" fill="#ffd778"/>`;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<rect width="320" height="320" fill="#ffffff"/>
<!-- coaster -->
<rect x="78" y="268" width="164" height="14" rx="5" fill="#9a5428"/>
<rect x="83" y="272" width="154" height="5" rx="2.5" fill="#b66a32"/>
<path d="M87 279 H233" stroke="#75401f" stroke-width="1.2" opacity=".75"/>
<!-- handle -->
<path d="M222 174 C236 165 250 170 258 181 C270 198 266 222 253 233 C244 241 232 238 222 231 L225 220 C236 227 245 230 251 221 C258 211 258 192 250 184 C244 178 235 178 226 185 Z" fill="#a9501c"/>
<path d="M228 184 C241 177 252 187 253 201 C255 214 250 225 241 225 C235 225 230 222 225 218" fill="none" stroke="#d77924" stroke-width="4"/>
<!-- spout -->
<path d="M96 183 C82 171 68 154 55 145 C54 144 53 145 54 148 C57 165 63 181 69 194 C62 203 57 214 54 223 C53 227 56 228 60 225 L89 211 L100 216 Z" fill="${edge}" stroke="${edge}" stroke-width="3" stroke-linejoin="round"/>
<path d="M91 194 C78 182 68 170 62 157 C72 164 83 178 95 188" fill="${body}" opacity=".75"/>
<!-- belly -->
<ellipse cx="160" cy="206" rx="72" ry="58" fill="${edge}"/>
<ellipse cx="160" cy="203" rx="67" ry="53" fill="${body}"/>
<path d="M101 198 C119 184 139 177 160 178 C183 178 201 186 218 199" fill="none" stroke="#ffd46a" stroke-width="4" opacity=".42"/>
<ellipse cx="160" cy="215" rx="55" ry="35" fill="#ffffff" opacity=".07"/>
${motif}
<!-- lid -->
<g transform="${lidTransform}">
  <ellipse cx="0" cy="13" rx="64" ry="12" fill="${edge}"/>
  <path d="M-60 10 Q-53 -3 -39 -5 Q0 -14 39 -5 Q54 -2 60 10 Q44 18 0 18 Q-44 18 -60 10Z" fill="${body}" stroke="#f5bd47" stroke-width="2"/>
  <ellipse cx="0" cy="8" rx="52" ry="8" fill="#ffcf53" opacity=".72"/>
  <path d="M-24 -7 L-18 -17 L18 -17 L24 -7Z" fill="${edge}"/>
  <ellipse cx="0" cy="-18" rx="24" ry="5" fill="${edge}"/>
  <rect x="-3" y="-28" width="6" height="10" rx="3" fill="${edge}"/>
  <circle cx="0" cy="-31" r="7" fill="#f59e0b" stroke="#d97706" stroke-width="1.5"/>
  <circle cx="-2" cy="-33" r="2" fill="#ffd56b"/>
</g>
${wisps}
</svg>`;
}
