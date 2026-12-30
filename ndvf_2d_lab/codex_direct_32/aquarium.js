function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const hex = (a, b, t) => {
    const x = a.match(/[0-9a-f]{2}/gi).map(n => parseInt(n, 16));
    const y = b.match(/[0-9a-f]{2}/gi).map(n => parseInt(n, 16));
    return "#" + x.map((n, i) => Math.round(mix(n, y[i], t)).toString(16).padStart(2, "0")).join("");
  };
  const c = (day, coral, night) => v < 0.5
    ? hex(day, coral, v * 2)
    : hex(coral, night, (v - 0.5) * 2);
  const waterY = mix(151, 119, u);
  const fishY = mix(220, 190, u);
  const night = Math.max(0, (v - 0.62) / 0.38);
  const plant = c("#559b62", "#de547f", "#26e3d2");
  const plant2 = c("#62a357", "#e3a83f", "#77edbc");
  const water = c("#50c4ca", "#22b9be", "#09345e");
  const line = c("#83aaba", "#78a7b6", "#4c8fae");
  const fishOrange = c("#f28a37", "#f78236", "#ffb64d");
  const fishWhite = c("#fff0d8", "#fff0db", "#b9f5ff");
  const coralGlow = `opacity="${(0.28 + night * 0.55).toFixed(2)}"`;
  const plants = `
    <g stroke="${plant}" stroke-width="6" stroke-linecap="round" fill="none">
      <path d="M91 258 Q75 235 79 210 M91 258 Q103 234 95 196 M91 258 Q67 243 68 225"/>
      <path d="M126 260 Q112 235 121 207 M126 260 Q144 235 139 218 M126 260 Q125 228 133 194"/>
      <path d="M190 262 Q176 238 182 218 M190 262 Q207 242 211 219 M190 262 Q190 239 194 211"/>
    </g>
    <g stroke="${plant2}" stroke-width="5" stroke-linecap="round" fill="none">
      <path d="M221 259 Q209 236 219 215 M221 259 Q235 239 237 219 M221 259 Q220 237 228 205"/>
      <path d="M255 256 Q247 234 252 217 M255 256 Q270 235 263 214"/>
    </g>
    <g fill="${plant}" opacity=".92">
      <ellipse cx="81" cy="226" rx="5" ry="11" transform="rotate(-30 81 226)"/>
      <ellipse cx="97" cy="215" rx="5" ry="12" transform="rotate(24 97 215)"/>
      <ellipse cx="121" cy="225" rx="5" ry="10" transform="rotate(-20 121 225)"/>
      <ellipse cx="137" cy="228" rx="5" ry="11" transform="rotate(25 137 228)"/>
      <ellipse cx="182" cy="232" rx="5" ry="10" transform="rotate(-15 182 232)"/>
      <ellipse cx="209" cy="231" rx="5" ry="10" transform="rotate(20 209 231)"/>
    </g>
  `;
  const bubble = (x, y, r, delay) => {
    const yy = y - (u * 12 + delay);
    const glow = night ? `filter="url(#glow)"` : "";
    return `<circle cx="${x}" cy="${yy}" r="${r}" fill="${night ? "#89ffff" : "#d9f5f6"}" fill-opacity="${night ? ".72" : ".7"}" stroke="${night ? "#80ffff" : "#9bcdd5"}" stroke-width="1.2" ${glow}/>`;
  };
  const bars = `
    <path d="M166 185 Q179 168 192 180 L192 202 Q180 211 166 198Z" fill="${fishOrange}"/>
    <path d="M184 177 Q198 168 210 180 L210 201 Q198 209 184 202Z" fill="${fishOrange}"/>
    <path d="M165 185 Q174 181 180 184 L180 201 Q172 201 165 196Z" fill="${fishWhite}"/>
    <path d="M184 177 Q189 175 194 176 L194 205 Q189 205 184 202Z" fill="${fishWhite}"/>
    <path d="M207 180 Q216 180 223 188 L215 193 L224 199 Q217 205 208 202Z" fill="${fishOrange}"/>
    <path d="M168 183 Q173 178 179 176 L184 181 L177 187Z" fill="${fishOrange}" stroke="#c45d2e" stroke-width="1"/>
    <circle cx="169" cy="188" r="2.1" fill="#29343a"/>
    <path d="M163 194 Q168 198 172 196" fill="none" stroke="#ad4f36" stroke-width="1.2"/>
  `;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
    <defs>
      <clipPath id="bowl"><path d="M78 55 C45 78 22 117 22 163 C22 224 55 271 97 291 Q160 306 223 291 C265 271 298 224 298 163 C298 117 275 78 242 55Z"/></clipPath>
      <linearGradient id="glass" x1="0" y1="0" x2="1" y2="1">
        <stop stop-color="#b9e4ee" stop-opacity=".65"/><stop offset=".45" stop-color="#e8f8fa" stop-opacity=".18"/><stop offset="1" stop-color="#9acbd9" stop-opacity=".55"/>
      </linearGradient>
      <filter id="glow" x="-100%" y="-100%" width="300%" height="300%">
        <feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>
    <rect width="320" height="320" fill="#ffffff"/>
    <g clip-path="url(#bowl)">
      <rect x="20" y="50" width="280" height="250" fill="${v > .7 ? "#082d52" : "#eaf8f8"}"/>
      <path d="M27 ${waterY} Q76 ${waterY + 12} 126 ${waterY} T298 ${waterY} L298 299 L22 299Z" fill="${water}"/>
      <ellipse cx="163" cy="${waterY + 3}" rx="132" ry="14" fill="${water}" opacity=".68"/>
      <path d="M70 265 Q118 251 160 259 Q207 249 251 264 L241 282 Q160 296 79 281Z" fill="#d7bd84"/>
      <path d="M78 271 Q160 260 243 271" fill="none" stroke="#ead69e" stroke-width="5" stroke-linecap="round"/>
      ${plants}
      <g transform="translate(0 ${fishY - 190})" ${night ? 'filter="url(#glow)"' : ""}>
        <path d="M163 190 Q167 178 180 175 Q199 169 212 181 Q220 188 216 197 Q211 207 195 207 Q177 207 166 200Z" fill="${fishOrange}" stroke="#a65335" stroke-width="1.5"/>
        ${bars}
      </g>
      ${bubble(143, 171, 4, 0)}${bubble(154, 184, 3, 4)}${bubble(240, 170, 4, 7)}${bubble(147, 198, 2.7, 2)}${bubble(229, 190, 3, 5)}
      <path d="M54 100 Q63 82 85 79 L104 82 Q89 106 77 142 L50 132Z" fill="#ffffff" opacity=".58"/>
      <path d="M70 161 Q66 204 78 236" fill="none" stroke="#ffffff" stroke-width="10" opacity=".28"/>
      <rect x="20" y="50" width="280" height="250" fill="url(#glass)" opacity=".48"/>
      ${night ? `<g ${coralGlow}>${bubble(106, 242, 2, 3)}${bubble(190, 251, 2, 7)}${bubble(248, 231, 2, 2)}</g>` : ""}
    </g>
    <path d="M78 55 C45 78 22 117 22 163 C22 224 55 271 97 291 Q160 306 223 291 C265 271 298 224 298 163 C298 117 275 78 242 55" fill="none" stroke="${line}" stroke-width="3.5"/>
    <ellipse cx="161" cy="45" rx="97" ry="22" fill="#dff2f5" stroke="${line}" stroke-width="3.5"/>
    <ellipse cx="161" cy="45" rx="81" ry="12" fill="#c7e3e9" stroke="${line}" stroke-width="2.5"/>
    <path d="M72 44 Q120 27 162 33 M184 33 Q223 35 248 44" fill="none" stroke="#ffffff" stroke-width="4" opacity=".7" stroke-linecap="round"/>
  </svg>`;
}
