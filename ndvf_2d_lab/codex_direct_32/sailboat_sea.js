function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const cx = 96 + 128 * u, wave = Math.sin(2 * Math.PI * (u + v * 0.2));
  const mix = (a, b, t) => {
    const x = parseInt(a.slice(1), 16), y = parseInt(b.slice(1), 16);
    return "#" + [16, 8, 0].map(s => Math.round(((x >> s) & 255) * (1-t) + ((y >> s) & 255) * t).toString(16).padStart(2, "0")).join("");
  };
  const calm = ["#74c2ee", "#38a3c7"], breeze = ["#d8f2f5", "#257ca8"], storm = ["#334155", "#1e3a5f"];
  const sky = v < .5 ? mix(calm[0], breeze[0], v*2) : mix(breeze[0], storm[0], (v-.5)*2);
  const sea = v < .5 ? mix(calm[1], breeze[1], v*2) : mix(breeze[1], storm[1], (v-.5)*2);
  const cloudOpacity = .15 + .85 * Math.min(1, v * 2);
  const lines = [];
  for (let i = 0; i < 5; i++) {
    const y = 213 + i * 16;
    const amp = 1 + 8 * v;
    let d = `M 34 ${y}`;
    for (let x = 34; x < 286; x += 42) {
      const yy = y + Math.sin(x * .045 + i * 1.3 + u * 2) * amp;
      d += ` Q ${x+21} ${yy-amp} ${x+42} ${yy}`;
    }
    lines.push(`<path d="${d}" fill="none" stroke="#d8f5fb" stroke-width="${1+v*2}" opacity="${.25+v*.55}"/>`);
  }
  const stormBolt = v > .62 ? `<path d="M68 45 L52 76 L65 76 L55 101 L83 65 L68 65 Z" fill="#facc15" opacity="${(v-.62)*2.63}"/>` : "";
  const sun = `<circle cx="228" cy="76" r="${14-5*v}" fill="#f5c84c" opacity="${Math.max(0,1-v*2)}"/>`;
  const clouds = `<g fill="#fff" opacity="${cloudOpacity}">
    <path d="M42 95 Q50 78 68 80 Q78 65 91 77 Q105 72 114 88 Q132 88 136 96 Z"/>
    <path d="M192 101 Q199 85 211 88 Q222 75 234 88 Q248 78 258 94 Q271 91 274 108 L194 108 Z"/>
    <path d="M77 132 Q83 123 91 127 Q100 118 108 126 Q119 121 125 132 Z"/>
  </g>`;
  const cloudsStorm = `<g fill="#1f2937" opacity="${Math.max(0,(v-.45)*1.5)}">
    <path d="M36 74 Q44 54 62 60 Q78 43 92 61 Q111 53 122 74 Q137 75 140 88 L40 89 Z"/>
    <path d="M181 70 Q194 49 211 58 Q226 41 242 59 Q261 49 278 72 L282 88 L180 88 Z"/>
  </g>`;
  const boat = `<g transform="translate(${cx} 0)">
    <path d="M-79 198 L79 198 L59 219 Q0 231 -59 219 Z" fill="#c9363c"/>
    <path d="M-79 198 L-59 219 L-43 223 L-56 198 Z" fill="#237da2"/>
    <path d="M0 69 L0 198" stroke="#244f62" stroke-width="4" stroke-linecap="round"/>
    <path d="M-4 83 L-49 174 L-4 174 Z" fill="#fffdf2" stroke="#f2eee1" stroke-width="3"/>
    <path d="M5 91 L42 174 L5 174 Z" fill="#fffdf2" stroke="#f2eee1" stroke-width="3"/>
    <path d="M-5 89 L-5 168 L-43 168 Z" fill="#dff0eb" opacity=".8"/>
    <path d="M8 99 L34 168 L8 168 Z" fill="#e6f3ed" opacity=".8"/>
  </g>`;
  const wakeLen = 8 + 34*u;
  const wake = `<path d="M${cx-78-wakeLen} 216 Q${cx-55} 201 ${cx-34} 216 T${cx+4} 216" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round" opacity=".85"/>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
    <rect width="320" height="320" fill="#ffffff"/>
    <defs><clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath></defs>
    <g clip-path="url(#med)">
      <rect x="19" y="19" width="282" height="175" fill="${sky}"/>
      ${sun}${clouds}${cloudsStorm}${stormBolt}
      <rect x="19" y="194" width="282" height="107" fill="${sea}"/>
      <path d="M19 194 H301" stroke="#c9e8e7" stroke-width="2"/>
      ${lines.join("")}
      ${v > .65 ? `<path d="M40 245 Q58 224 76 245 T112 245 Q130 218 149 244 T187 244 Q208 217 226 245 T264 245" fill="none" stroke="#f8fafc" stroke-width="5" stroke-linecap="round"/>` : ""}
      ${wake}${boat}
      ${Array.from({length: 10}, (_,i) => `<ellipse cx="${35+i*25}" cy="${268+(i%3)*7}" rx="2.3" ry="1.3" fill="#fff" opacity="${.45+.4*v}"/>`).join("")}
    </g>
  </svg>`;
}
