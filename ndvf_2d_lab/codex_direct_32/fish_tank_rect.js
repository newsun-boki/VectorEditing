function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const mix = (a, b, t) => Math.round(a + (b - a) * t);
  const hex = (a, b, t) => {
    const c = (s) => parseInt(s, 16);
    return "#" + [1, 3, 5].map(i => mix(c(a.slice(i, i + 2)), c(b.slice(i, i + 2)), t).toString(16).padStart(2, "0")).join("");
  };
  const water = v < 0.5
    ? hex("#7dd3fc", "#2dd4bf", v * 2)
    : hex("#2dd4bf", "#1e3a8a", (v - 0.5) * 2);
  const plant = v < 0.5
    ? hex("#22c55e", "#159b78", v * 2)
    : hex("#159b78", "#22d3ee", (v - 0.5) * 2);
  const accent = v < 0.5
    ? hex("#f59e0b", "#fb7185", v * 2)
    : hex("#fb7185", "#e879f9", (v - 0.5) * 2);
  const surface = 200 - 102 * u;
  const fishX = 112 + 104 * u;
  const fishY = 224 - 86 * u;
  const plantTop = 222 - 95 * u;
  const night = Math.max(0, (v - 0.55) / 0.45);
  const rays = v > 0.12 && v < 0.85 ? 1 - Math.abs(v - 0.5) * 1.25 : 0;

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<rect width="320" height="320" fill="#ffffff"/>
<rect x="38" y="68" width="244" height="208" rx="5" fill="#263447"/>
<rect x="46" y="76" width="228" height="190" fill="${water}"/>
<defs><clipPath id="tank"><rect x="46" y="76" width="228" height="190"/></clipPath></defs>
<g clip-path="url(#tank)">
<rect x="46" y="${surface}" width="228" height="${Math.max(1, 242 - surface)}" fill="${water}"/>
<path d="M46 ${surface} Q66 ${surface - 3} 88 ${surface} T130 ${surface} T172 ${surface} T214 ${surface} T256 ${surface} T274 ${surface}" fill="none" stroke="#d8fff7" stroke-width="3"/>
<rect x="46" y="242" width="228" height="24" fill="#f2ca70"/>
<path d="M46 246 Q104 242 160 247 T274 245" fill="none" stroke="#e9b956" stroke-width="2"/>
${[0, 1, 2, 3].map(i => {
    const x = 78 + i * 48;
    const h = (24 + 66 * u) * (i % 2 ? 0.82 : 1);
    return `<path d="M${x} 242 Q${x - 5} ${242 - h * 0.48} ${x - 2} ${242 - h} Q${x + 8} ${242 - h * 0.58} ${x + 4} 242Z" fill="${plant}" opacity=".92"/>
<path d="M${x + 8} 242 Q${x + 17} ${242 - h * 0.45} ${x + 19} ${242 - h * 0.78} Q${x + 21} ${242 - h * 0.32} ${x + 13} 242Z" fill="${plant}" opacity=".78"/>`;
  }).join("")}
${Array.from({length: 5}, (_, i) => {
    const x = fishX - 55 + i * 29 + u * 11;
    const y = surface + 18 + ((i * 23 + (1 - u) * 30) % Math.max(25, 242 - surface - 25));
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(2 + (i % 2))}" fill="#d8fff7" opacity="${(0.45 + night * 0.5).toFixed(2)}"/>`;
  }).join("")}
<g transform="translate(${fishX.toFixed(1)} ${fishY.toFixed(1)})">
<path d="M-23 0 L-38 -15 L-37 15Z" fill="#f59e0b"/>
<path d="M-22 0 Q-11 -19 10 -16 Q25 -12 29 0 Q24 13 9 16 Q-10 18 -22 0Z" fill="#ffb21c"/>
<path d="M-5 -14 Q6 0 -5 15 Q9 11 12 0 Q9 -10 -5 -14Z" fill="${accent}"/>
<path d="M-1 -15 Q4 -25 10 -17 L8 -12 M-3 13 Q3 24 10 15" fill="#f59e0b"/>
<circle cx="18" cy="-4" r="3" fill="#263447"/><circle cx="18.8" cy="-4.8" r="1" fill="#fff"/>
</g>
${v > 0.3 ? `<path d="M88 76 L112 76 L137 ${surface} L120 ${surface}Z M168 76 L186 76 L203 ${surface} L190 ${surface}Z M230 76 L244 76 L238 ${surface} L226 ${surface}Z" fill="#ffd166" opacity="${(0.22 * rays).toFixed(2)}"/>` : ""}
${Array.from({length: 8}, (_, i) => {
    const x = 58 + ((i * 31 + u * 38) % 205);
    const y = surface + 12 + ((i * 19 + u * 47) % Math.max(20, 242 - surface - 15));
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(0.8 + (i % 3) * 0.45).toFixed(1)}" fill="${v > .7 ? "#a5f3fc" : "#fff7cc"}" opacity="${(0.18 + night * 0.55).toFixed(2)}"/>`;
  }).join("")}
</g>
<ellipse cx="91" cy="251" rx="10" ry="6" fill="#85969a"/><ellipse cx="91" cy="249" rx="6" ry="3" fill="#b8c6c6"/>
<ellipse cx="238" cy="254" rx="12" ry="7" fill="#829297"/><ellipse cx="238" cy="252" rx="7" ry="3" fill="#b8c4c2"/>
<rect x="38" y="68" width="244" height="10" rx="4" fill="#263447"/>
<rect x="38" y="266" width="244" height="10" rx="3" fill="#263447"/>
<rect x="38" y="76" width="8" height="190" fill="#263447"/><rect x="274" y="76" width="8" height="190" fill="#263447"/>
<path d="M47 80V262 M273 80V262" stroke="#a6d4d3" stroke-width="1" opacity=".38"/>
</svg>`;
  return s;
}
