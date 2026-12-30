function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const color = (a, b, t) => {
    const h = s => parseInt(s, 16);
    const c = [1, 3, 5].map(i => Math.round(mix(h(a.slice(i, i + 2)), h(b.slice(i, i + 2)), t)));
    return "#" + c.map(n => n.toString(16).padStart(2, "0")).join("");
  };
  const g = smooth(0, 0.5, v);
  const p = smooth(0.5, 1, v);
  const blend = (a, b) => color(a, b, g);
  const theme = (a, b, c) => color(color(a, b, g), c, p);
  const sand = theme("#d89a39", "#18c995", "#7652e8");
  const light = theme("#f4c45e", "#70f5c1", "#c8a5ff");
  const dark = theme("#a95e22", "#087e68", "#342b91");
  const wood = theme("#946033", "#946033", "#786048");
  const woodLight = theme("#c38a4d", "#c38a4d", "#a88c68");

  const topFill = 0.9 * (1 - u);
  const botFill = 0.9 * u;
  const topY = 51 + (1 - topFill) * 76;
  const botY = 269 - botFill * 76;
  const stream = Math.sin(Math.PI * u);
  const stars = [
    [118, 111, 2.0], [145, 132, 1.7], [179, 116, 1.7], [197, 235, 2.3],
    [119, 247, 2.0], [171, 257, 1.6], [203, 252, 1.5], [160, 211, 1.2],
    [136, 237, 1.3], [187, 248, 1.2]
  ];

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
  <rect width="320" height="320" fill="#ffffff"/>
  <defs>
    <linearGradient id="glass" x1="0" y1="0" x2="1" y2="0">
      <stop stop-color="#d9f4f8"/><stop offset=".22" stop-color="#effcff"/>
      <stop offset=".55" stop-color="#c8e9ee"/><stop offset=".82" stop-color="#f8ffff"/>
      <stop offset="1" stop-color="#a8d3db"/>
    </linearGradient>
    <linearGradient id="sand" x1="0" y1="0" x2="0" y2="1">
      <stop stop-color="${light}"/><stop offset=".55" stop-color="${sand}"/><stop offset="1" stop-color="${dark}"/>
    </linearGradient>
    <linearGradient id="wood" x1="0" y1="0" x2="1" y2="0">
      <stop stop-color="${wood}"/><stop offset=".24" stop-color="${woodLight}"/>
      <stop offset=".7" stop-color="${wood}"/><stop offset="1" stop-color="${woodLight}"/>
    </linearGradient>
    <clipPath id="inside">
      <path d="M96 53 H224 C229 82 227 107 212 127 C199 145 177 155 169 168 C164 176 164 184 169 192 C177 205 199 215 212 233 C227 253 229 276 224 267 H96 C91 238 93 215 108 195 C121 178 143 169 151 160 C156 154 156 147 151 140 C143 129 121 119 108 101 C93 81 91 67 96 53Z"/>
    </clipPath>
  </defs>
  <path d="M96 48 H224 C231 79 230 105 215 126 C202 144 179 155 170 168 C164 177 164 184 170 192 C179 205 202 216 215 236 C230 257 231 278 224 272 H96 C89 244 90 216 105 194 C118 176 141 166 150 157 C155 152 155 147 150 141 C141 130 118 120 105 102 C90 80 89 68 96 48Z"
    fill="url(#glass)" stroke="#91c2ca" stroke-width="4"/>
  <g clip-path="url(#inside)">
    <rect x="91" y="50" width="138" height="220" fill="#e7f7f9" opacity=".55"/>
    <path d="M92 ${topY} Q119 ${topY - 4} 143 ${topY + 5} Q160 ${topY + 13} 178 ${topY + 3} Q204 ${topY - 4} 228 ${topY + 2} V145 Q204 159 177 170 Q160 178 143 165 Q117 149 92 143Z" fill="url(#sand)"/>
    <path d="M92 ${botY} Q117 ${botY + 5} 143 ${botY - 4} Q160 ${botY - 13} 178 ${botY - 3} Q204 ${botY + 4} 228 ${botY - 2} V280 H92Z" fill="url(#sand)"/>
    <path d="M159 164 Q160 170 158 179 L160 216 Q162 180 161 164Z" fill="${light}" opacity="${0.28 + stream * 0.72}"/>
    <path d="M160 168 C157 179 163 187 160 201" fill="none" stroke="${sand}" stroke-width="${1.5 + stream}" opacity="${stream}"/>
    <path d="M100 99 Q121 103 139 114 Q150 122 157 143 Q141 132 128 126 Q111 117 100 99Z" fill="${light}" opacity=".46"/>
    <path d="M101 260 Q126 249 143 231 Q153 220 158 202 Q163 225 177 238 Q196 253 220 261Z" fill="${dark}" opacity=".24"/>
    ${stars.map((a, i) => {
      const op = p > 0 ? 0.35 + 0.65 * ((i % 3) / 2) : (v > 0.25 ? 0.75 : 0);
      const r = a[2] * (0.65 + 0.35 * p);
      return `<path d="M${a[0]} ${a[1]-r*2} L${a[0]+r*.45} ${a[1]-r*.45} L${a[0]+r*2} ${a[1]} L${a[0]+r*.45} ${a[1]+r*.45} L${a[0]} ${a[1]+r*2} L${a[0]-r*.45} ${a[1]+r*.45} L${a[0]-r*2} ${a[1]} L${a[0]-r*.45} ${a[1]-r*.45}Z" fill="${light}" opacity="${op}"/>`;
    }).join("")}
  </g>
  <path d="M80 48 V272 M240 48 V272" stroke="${wood}" stroke-width="13" stroke-linecap="round"/>
  <path d="M80 55 V266 M240 55 V266" stroke="${woodLight}" stroke-width="4" opacity=".8"/>
  <rect x="59" y="19" width="204" height="19" rx="5" fill="url(#wood)"/>
  <rect x="67" y="34" width="186" height="17" rx="4" fill="url(#wood)"/>
  <path d="M77 25 H247 M77 41 H246" stroke="${woodLight}" stroke-width="2" opacity=".45"/>
  <rect x="67" y="269" width="186" height="17" rx="4" fill="url(#wood)"/>
  <rect x="59" y="283" width="204" height="18" rx="5" fill="url(#wood)"/>
  <path d="M77 276 H246 M77 291 H247" stroke="${woodLight}" stroke-width="2" opacity=".45"/>
  </svg>`;
  return s;
}
