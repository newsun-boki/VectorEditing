function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const colors = [
    ["#fef3c7", "#fde68a", "#b45309"],
    ["#f9a8d4", "#ec4899", "#c47a27"],
    ["#6ee7b7", "#34d399", "#9a6330"]
  ];
  const band = v < 0.5 ? 0 : 1;
  const t = v < 0.5 ? v * 2 : (v - 0.5) * 2;
  const color = (i) => {
    const a = parseInt(colors[band][i].slice(1), 16);
    const b = parseInt(colors[band + 1][i].slice(1), 16);
    const ch = [16, 8, 0].map(s => Math.round(mix((a >> s) & 255, (b >> s) & 255, t)).toString(16).padStart(2, "0"));
    return "#" + ch.join("");
  };
  const base = color(0), shade = color(1), cone = color(2);
  const slump = smooth(0, 1, u);
  const drip = smooth(0.12, 0.58, u);
  const puddle = smooth(0.65, 1, u);
  const top = mix(64, 118, slump);
  const rx = mix(35, 29, slump);
  const ry = mix(48, 29, slump);
  const esc = (x) => Number(x).toFixed(2);

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/>`;
  s += `<path d="M114 162 L206 162 L160 286 Z" fill="${cone}" stroke="#b77927" stroke-width="1.5"/>`;
  s += `<path d="M114 162 L206 162" stroke="#a96520" stroke-width="4"/>`;
  s += `<g stroke="#b76e27" stroke-width="2" opacity=".88">`;
  for (let x = 119; x <= 201; x += 18) {
    s += `<line x1="${x}" y1="164" x2="${Math.min(160, x + 43)}" y2="282"/>`;
    s += `<line x1="${x}" y1="164" x2="${Math.max(160, x - 43)}" y2="282"/>`;
  }
  s += `</g>`;

  const bottom = 164;
  const left = 160 - rx;
  const right = 160 + rx;
  const midY = top + ry;
  s += `<path d="M ${esc(left + 13)} ${esc(top + 12)}
    C ${esc(left - 5)} ${esc(top - 3)} ${esc(153)} ${esc(top - 6)} ${esc(160)} ${esc(top)}
    C ${esc(180)} ${esc(top - 6)} ${esc(right + 5)} ${esc(top + 4)} ${esc(right - 2)} ${esc(top + 22)}
    C ${esc(right + 12)} ${esc(top + 35)} ${esc(right + 6)} ${esc(midY + 5)} ${esc(181)} ${esc(bottom - 5)}
    C 176 ${esc(bottom + 4)} 169 ${esc(bottom - 3)} 165 ${esc(bottom - 1)}
    C 160 ${esc(bottom + 9)} 151 ${esc(bottom + 5)} 151 ${esc(bottom - 2)}
    C 142 ${esc(bottom + 6)} 132 ${esc(bottom + 1)} 134 ${esc(bottom - 8)}
    C ${esc(left + 1)} ${esc(midY + 8)} ${esc(left - 8)} ${esc(top + 35)} ${esc(left + 13)} ${esc(top + 12)} Z" fill="${base}"/>`;

  s += `<path d="M 137 ${esc(top + 25)} C 133 ${esc(top + 7)} 148 ${esc(top - 1)} 160 ${esc(top + 5)} C 151 ${esc(top + 5)} 143 ${esc(top + 11)} 141 ${esc(top + 24)} Z" fill="#ffffff" opacity=".28"/>`;
  s += `<path d="M 174 ${esc(top + 12)} C 190 ${esc(top + 17)} 190 ${esc(top + 32)} 183 ${esc(top + 41)} C 183 ${esc(top + 27)} 179 ${esc(top + 21)} 174 ${esc(top + 12)} Z" fill="${shade}" opacity=".72"/>`;

  const meltY = mix(164, 218, drip);
  const d1 = mix(0, 31, drip);
  const d2 = mix(0, 45, drip);
  const d3 = mix(0, 23, drip);
  s += `<path d="M 134 151 C 128 157 130 ${esc(166 + d1)} 137 ${esc(171 + d1)} C 143 ${esc(171 + d1)} 145 165 142 157 Z" fill="${base}"/>`;
  s += `<path d="M 181 149 C 186 158 183 ${esc(165 + d2)} 191 ${esc(170 + d2)} C 198 ${esc(170 + d2)} 198 161 192 153 Z" fill="${base}"/>`;
  s += `<path d="M 151 154 C 146 161 151 ${esc(166 + d3)} 157 ${esc(169 + d3)} C 164 ${esc(169 + d3)} 168 163 165 155 Z" fill="${base}"/>`;

  const specks = v < 0.22
    ? [[146, top + 28, "#d85a4a"], [171, top + 19, "#d85a4a"], [159, top + 42, "#e5a62c"]]
    : v > 0.78
      ? [[145, top + 30, "#5b392b"], [170, top + 21, "#5b392b"], [158, top + 43, "#5b392b"], [180, top + 37, "#5b392b"]]
      : [[145, top + 27, "#db2777"], [169, top + 19, "#db2777"], [155, top + 42, "#db2777"], [181, top + 34, "#db2777"]];
  specks.forEach(([x, y, c], i) => {
    s += `<circle cx="${x}" cy="${esc(y)}" r="${i === 2 ? 2.5 : 2.8}" fill="${c}" opacity=".9"/>`;
  });

  s += `<circle cx="160" cy="${esc(mix(158, 162, slump))}" r="10" fill="${shade}"/>`;
  s += `<circle cx="145" cy="116" r="2.8" fill="${shade}"/><circle cx="181" cy="124" r="2.8" fill="${shade}"/>`;
  s += `<ellipse cx="126" cy="${esc(mix(178, 194, drip))}" rx="2.2" ry="${esc(2 + 3 * drip)}" fill="${base}" opacity="${drip}"/>`;
  s += `<ellipse cx="199" cy="${esc(mix(176, 205, drip))}" rx="2.2" ry="${esc(2 + 3 * drip)}" fill="${base}" opacity="${drip}"/>`;

  s += `<ellipse cx="160" cy="288" rx="${esc(64 * puddle)}" ry="${esc(10 * puddle)}" fill="${base}" opacity="${esc(puddle)}"/>`;
  s += `<path d="M 121 190 C 117 ${esc(meltY)} 124 236 130 250 L 138 253 L 140 207 Z M 181 188 C 187 ${esc(meltY + 4)} 194 235 198 250 L 190 253 L 181 211 Z" fill="${base}" opacity="${esc(drip)}"/>`;
  s += `</svg>`;
  return s;
}
