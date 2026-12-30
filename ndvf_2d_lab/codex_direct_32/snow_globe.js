function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = t => t * t * (3 - 2 * t);
  const dusk = smooth(Math.min(1, v * 2));
  const night = smooth(Math.max(0, (v - 0.5) * 2));
  const skyDay = "#bae6fd";
  const skyDusk = "#d896a8";
  const skyNight = "#172554";
  const sky = v < 0.5
    ? `rgb(${mix(186, 216, dusk)},${mix(230, 150, dusk)},${mix(253, 168, dusk)})`
    : `rgb(${mix(216, 23, night)},${mix(150, 37, night)},${mix(168, 84, night)})`;
  const snow = "#ffffff";
  const flakes = Math.round(28 * u);
  const f = n => Number(n).toFixed(2);
  let out = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<rect width="320" height="320" fill="#ffffff"/>
<ellipse cx="160" cy="284" rx="80" ry="8" fill="#eee9e8"/>
<path d="M88 236 L232 236 L223 285 L97 285 Z" fill="#63342f" stroke="#4c2927" stroke-width="3"/>
<path d="M95 242 L225 242 L219 277 L101 277 Z" fill="#74413b"/>
<path d="M102 250 L218 250 L215 272 L106 272 Z" fill="#63342f"/>
<circle cx="160" cy="148" r="106" fill="#b9e1eb"/>
<circle cx="160" cy="148" r="101" fill="${sky}"/>
<clipPath id="globe"><circle cx="160" cy="148" r="101"/></clipPath>
<g clip-path="url(#globe)">
<rect x="59" y="47" width="202" height="202" fill="${sky}"/>
<ellipse cx="160" cy="150" rx="103" ry="104" fill="none" stroke="#ffffff" stroke-opacity=".12" stroke-width="2"/>`;

  if (v > 0.83) {
    out += `<g fill="#fef08a" opacity="${f((v - 0.83) * 5.8)}">
<path d="M211 75a14 14 0 1 0 14 19 17 17 0 1 1-14-19z"/>
<circle cx="105" cy="84" r="1.5"/><circle cx="196" cy="68" r="1.3"/><circle cx="232" cy="113" r="1.5"/><circle cx="130" cy="65" r="1.2"/><circle cx="91" cy="129" r="1.2"/>
</g>`;
  }

  if (u > 0.68) {
    const a = (u - 0.68) / 0.32;
    out += `<g fill="none" stroke="#e8f7ff" stroke-width="1.2" opacity="${f(a * 0.34)}">
<path d="M72 117 C90 89 111 97 120 113 C127 126 115 136 104 128"/>
<path d="M201 91 C225 106 231 129 214 141 C205 147 194 140 199 132"/>
<path d="M82 175 C97 158 113 164 111 176"/>
</g>`;
  }

  out += `<path d="M71 193 Q91 201 107 194 Q125 201 142 196 Q159 204 177 196 Q196 202 213 194 Q230 199 249 191 L258 250 L62 250 Z" fill="#fff"/>
<path d="M71 193 Q91 201 107 194 Q125 201 142 196 Q159 204 177 196 Q196 202 213 194 Q230 199 249 191" fill="none" stroke="#f7d5cf" stroke-width="2"/>
<path d="M120 172 L160 140 L200 172 L194 176 L160 151 L126 176 Z" fill="#b8322a"/>
<rect x="125" y="172" width="70" height="27" fill="#9d4b3f"/>
<path d="M132 173 L152 157 L160 152 L160 172 Z" fill="#c74335"/>
<rect x="135" y="178" width="12" height="17" fill="#f1d0c5"/>
<rect x="152" y="180" width="14" height="15" fill="#603630"/>
<rect x="171" y="174" width="12" height="13" rx="1" fill="${v < 0.25 ? "#93c5fd" : v > 0.75 ? "#fef08a" : "#fcd34d"}" stroke="#754038" stroke-width="2"/>
<path d="M100 201 L114 172 L128 201 Z" fill="#17594a"/>
<path d="M95 202 L114 181 L133 202 Z" fill="#17644e"/>
<path d="M110 202 L114 192 L118 202 Z" fill="#754536"/>
<path d="M200 202 L214 171 L229 202 Z" fill="#17594a"/>
<path d="M195 202 L214 181 L234 202 Z" fill="#17644e"/>
<path d="M210 202 L214 192 L218 202 Z" fill="#754536"/>
<path d="M72 173 C82 201 105 223 139 238 Q160 246 181 238 C215 223 238 201 248 173 C242 213 221 235 187 246 Q160 253 133 246 C99 235 78 213 72 173Z" fill="#fff"/>
<path d="M69 111 C58 143 61 179 76 202" fill="none" stroke="#ffffff" stroke-width="5" stroke-linecap="round" opacity=".7"/>
<path d="M76 94 C71 106 68 119 67 131" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" opacity=".9"/>`;

  for (let i = 0; i < flakes; i++) {
    const x0 = 76 + ((i * 47 + 13) % 168);
    const y0 = 64 + ((i * 37 + 9) % 105);
    const phase = i * 1.71;
    const x = x0 + Math.sin(phase + u * 5.2) * (2 + u * 5);
    const y = 65 + ((y0 - 65 + u * (18 + (i % 4) * 7)) % 108);
    const r = i % 4 === 0 ? 2.7 : i % 3 === 0 ? 1.9 : 1.25;
    const op = 0.62 + 0.38 * (0.5 + 0.5 * Math.sin(phase + u * 3));
    out += `<circle cx="${f(x)}" cy="${f(y)}" r="${f(r)}" fill="#ffffff" opacity="${f(op)}"/>`;
    if (i % 5 === 2) {
      out += `<path d="M${f(x - 4)} ${f(y)}h8 M${f(x)} ${f(y - 4)}v8 M${f(x - 2.8)} ${f(y - 2.8)}l5.6 5.6 M${f(x + 2.8)} ${f(y - 2.8)}l-5.6 5.6" stroke="#ffffff" stroke-width="1" stroke-linecap="round" opacity="${f(op)}"/>`;
    }
  }

  if (v > 0.78) {
    out += `<ellipse cx="177" cy="195" rx="20" ry="8" fill="#fef08a" opacity="${f((v - 0.78) * 0.32)}"/>`;
  }
  out += `</g>
<circle cx="160" cy="148" r="104" fill="none" stroke="#b7dce7" stroke-width="5"/>
<circle cx="160" cy="148" r="100.5" fill="none" stroke="#f8ffff" stroke-width="1.5" opacity=".9"/>
<path d="M67 120 C71 91 84 70 104 57" fill="none" stroke="#ffffff" stroke-width="3" stroke-linecap="round" opacity=".8"/>
<path d="M74 185 C78 204 91 221 108 231" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" opacity=".75"/>
<path d="M89 237 L231 237" stroke="#4b2927" stroke-width="2" opacity=".7"/>
</svg>`;
  return out;
}
