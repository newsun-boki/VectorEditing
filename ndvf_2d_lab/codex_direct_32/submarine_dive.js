function render(u, v) {
  u = Number.isFinite(u) ? Math.max(0, Math.min(1, u)) : 0.5;
  v = Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0.5;
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = t => { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
  const depth = smooth(u);
  const light = smooth(v);
  const cy = lerp(96, 228, depth);
  const top = v < 0.5 ? "#38bdf8" : "#0f172a";
  const bottom = v < 0.5 ? "#0284c7" : "#1e293b";
  const sky = v < 0.5 ? "#78d8ed" : "#26374a";
  const beamOpacity = smooth((v - 0.22) / 0.34) * 0.5;
  const abyssGlow = smooth((v - 0.68) / 0.32);
  const bubbles = [
    [29, cy - 19, 2.2], [42, cy - 10, 2.7], [62, cy - 14, 2.2],
    [72, cy + 5, 2.6], [47, cy + 39, 2.3], [53, cy + 49, 2.8],
    [72, cy + 30, 3.0], [38, cy + 52, 1.8]
  ];
  let bubbleSvg = "";
  for (let i = 0; i < bubbles.length; i++) {
    const [x, y, r] = bubbles[i];
    const rise = depth * (i % 3) * 5;
    bubbleSvg += `<circle cx="${x}" cy="${y - rise}" r="${r}" fill="#a5f3fc" opacity="${0.5 + (i % 3) * 0.12}"/>`;
  }
  let abyssLife = "";
  if (abyssGlow > 0) {
    abyssLife = `
      <g opacity="${abyssGlow}">
        <path d="M242 144 Q251 130 260 144 Q256 160 251 165 Q246 159 242 144Z" fill="#22d3ee" opacity=".82"/>
        <path d="M246 158 Q240 170 245 176 M252 161 Q252 174 257 179 M257 158 Q264 169 261 176" fill="none" stroke="#67e8f9" stroke-width="2"/>
        <circle cx="251" cy="146" r="3" fill="#ecfeff"/>
        <path d="M226 190 Q237 180 248 190 Q237 201 226 190Z" fill="#06b6d4"/>
        <path d="M226 190 L218 184 L218 196Z" fill="#22d3ee"/>
        <circle cx="239" cy="189" r="1.5" fill="#ecfeff"/>
        <circle cx="275" cy="119" r="2.5" fill="#67e8f9"/>
        <circle cx="232" cy="119" r="2" fill="#a5f3fc"/>
        <circle cx="272" cy="207" r="2.5" fill="#67e8f9"/>
      </g>`;
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<defs>
  <clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath>
  <linearGradient id="ocean" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${top}"/><stop offset="1" stop-color="${bottom}"/></linearGradient>
  <linearGradient id="beam" x1="0" y1="0" x2="1" y2=".25"><stop stop-color="#fde047" stop-opacity=".72"/><stop offset="1" stop-color="#fef08a" stop-opacity=".08"/></linearGradient>
</defs>
<rect width="320" height="320" fill="#ffffff"/>
<g clip-path="url(#med)">
  <rect x="19" y="19" width="282" height="282" fill="url(#ocean)"/>
  <rect x="19" y="19" width="282" height="53" fill="${sky}"/>
  <path d="M19 147 Q60 106 104 124 T190 130 T301 111 L301 177 Q257 165 219 178 T140 174 T19 181Z" fill="#075985" opacity=".55"/>
  <path d="M19 205 Q65 189 111 202 T204 205 T301 194 L301 301 L19 301Z" fill="#0b4768" opacity=".77"/>
  <path d="M19 268 Q50 258 79 274 Q103 285 134 275 Q166 264 191 270 Q224 278 251 267 Q280 258 301 272 L301 301 L19 301Z" fill="#d9ad58"/>
  <path d="M19 279 Q54 273 82 286 Q115 297 145 286 Q177 275 203 282 Q239 294 270 279 Q290 271 301 281 L301 301 L19 301Z" fill="#edc979"/>
  <path d="M${199} ${cy + 2} L292 ${cy - 47} L292 ${cy + 45}Z" fill="url(#beam)" opacity="${beamOpacity}"/>
  ${abyssLife}
  ${bubbleSvg}
  <g transform="translate(0 ${cy - 164})">
    <path d="M74 164 Q83 146 100 143 L121 140 L127 126 L145 126 L151 141 Q174 141 190 148 L200 155 L211 157 L211 171 L198 174 Q185 185 164 187 L108 188 Q88 186 76 176Z" fill="#facc15"/>
    <path d="M85 151 Q105 143 123 145 L121 181 Q101 184 85 176Z" fill="#fbbf24"/>
    <path d="M121 140 L126 126 L145 126 L151 141Z" fill="#fbbf24"/>
    <rect x="125" y="113" width="19" height="14" rx="2" fill="#facc15"/>
    <path d="M130 116 Q136 114 140 117 L138 122 L129 122Z" fill="#164e63"/>
    <path d="M196 154 L213 148 L213 177 L196 172Z" fill="#eab308"/>
    <path d="M213 151 L220 146 L220 178 L213 174Z" fill="#facc15"/>
    <circle cx="133" cy="157" r="11" fill="#0e7490"/>
    <circle cx="133" cy="157" r="7" fill="#bae6fd"/>
    <circle cx="157" cy="158" r="10" fill="#0e7490"/>
    <circle cx="157" cy="158" r="6" fill="#bae6fd"/>
    <circle cx="178" cy="160" r="8" fill="#0e7490"/>
    <circle cx="178" cy="160" r="4.5" fill="#bae6fd"/>
    <path d="M90 149 Q97 145 105 146" stroke="#fde68a" stroke-width="3" fill="none"/>
    <path d="M82 172 Q92 183 108 184" stroke="#eab308" stroke-width="2" fill="none"/>
    <path d="M66 164 L74 158 L74 171Z" fill="#facc15"/>
  </g>
</g>
</svg>`;
}
