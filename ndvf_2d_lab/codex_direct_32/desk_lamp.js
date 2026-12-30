function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const hexMix = (a, b, t) => {
    const A = a.match(/[0-9a-f]{2}/gi).map(x => parseInt(x, 16));
    const B = b.match(/[0-9a-f]{2}/gi).map(x => parseInt(x, 16));
    return "#" + A.map((x, i) => Math.round(mix(x, B[i], t)).toString(16).padStart(2, "0")).join("");
  };
  const wall = v < 0.5 ? hexMix("#dbeafe", "#b898b0", v * 2) : hexMix("#b898b0", "#17254a", (v - 0.5) * 2);
  const wood = v < 0.5 ? hexMix("#d4a373", "#a67652", v * 2) : hexMix("#a67652", "#4a3a3a", (v - 0.5) * 2);
  const grain = hexMix(wood, "#553e35", 0.35);
  const glow = Math.max(0, (u - 0.12) / 0.88);
  const shadeX = mix(146, 182, u);
  const shadeY = u < 0.5 ? mix(174, 128, u * 2) : mix(128, 92, (u - 0.5) * 2);
  const pivotX = mix(145, 169, u);
  const pivotY = mix(170, 132, u);
  const midX = mix(116, 145, u);
  const midY = mix(218, 171, u);
  const coneOpacity = glow * (0.19 + 0.28 * u);
  const lampPath = `M84 226 L${midX} ${midY} L${pivotX} ${pivotY}`;
  const shade = `M${shadeX - 14} ${shadeY + 2} Q${shadeX - 7} ${shadeY - 20} ${shadeX + 8} ${shadeY - 15} Q${shadeX + 18} ${shadeY - 11} ${shadeX + 20} ${shadeY + 2} L${shadeX + 5} ${shadeY + 11} Z`;
  const beam = `M${shadeX + 1} ${shadeY + 8} L${mix(shadeX + 8, 188, u)} 234 L${mix(shadeX - 22, 278, u)} 234 Z`;
  const deskSpot = `M${shadeX + 2} ${shadeY + 8} L244 234 L188 234 Z`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<rect width="320" height="320" fill="#ffffff"/>
<defs>
<clipPath id="badge"><circle cx="160" cy="160" r="141"/></clipPath>
<linearGradient id="beam" x1="0" y1="0" x2="0.7" y2="1"><stop stop-color="#ffe69a" stop-opacity=".72"/><stop offset="1" stop-color="#ffc76a" stop-opacity=".08"/></linearGradient>
<radialGradient id="bulb"><stop stop-color="#fff7c5"/><stop offset="1" stop-color="#ffc94d"/></radialGradient>
</defs>
<g clip-path="url(#badge)">
<rect x="19" y="19" width="282" height="282" fill="${wall}"/>
<path d="M19 155 C50 124 91 139 128 108 C153 86 176 119 207 110 C243 100 270 91 301 110 L301 236 L19 236Z" fill="${hexMix(wall, "#ffffff", 0.10)}"/>
<path d="M19 186 C47 168 68 194 94 181 C121 166 148 191 174 182 C207 169 228 186 252 180 C274 174 288 186 301 182 L301 236 L19 236Z" fill="${hexMix(wall, "#614b66", 0.18)}"/>
<circle cx="52" cy="76" r="2.8" fill="#f1d6b5" opacity=".8"/><circle cx="263" cy="86" r="2.4" fill="#f1d6b5" opacity=".8"/><circle cx="231" cy="58" r="2" fill="#f1d6b5" opacity=".8"/>
<circle cx="62" cy="180" r="17" fill="#f4d7bd" opacity=".8"/><path d="M53 180 Q62 169 71 180 Q62 190 53 180" fill="#fff2d6" opacity=".75"/>
<rect x="19" y="236" width="282" height="65" fill="${wood}"/>
<path d="M25 251 Q83 246 140 251 T294 250 M43 276 Q74 272 102 276 M150 277 Q196 283 228 277 M242 262 Q264 257 290 261" fill="none" stroke="${grain}" stroke-width="1.4" opacity=".55"/>
${glow > 0 ? `<path d="${beam}" fill="url(#beam)" opacity="${coneOpacity}"/><path d="${deskSpot}" fill="#ffdf82" opacity="${glow * (0.08 + 0.22 * u)}"/>` : ""}
<ellipse cx="115" cy="233" rx="34" ry="8" fill="#176c6d"/>
<path d="M83 231 Q115 238 148 231 L146 236 Q115 244 84 236 Z" fill="#0d5558"/>
<path d="${lampPath}" fill="none" stroke="#0b5257" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
<path d="${lampPath}" fill="none" stroke="#278b89" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="${midX}" cy="${midY}" r="5.2" fill="#11676a"/><circle cx="${midX}" cy="${midY}" r="2.4" fill="#7ac0b2"/>
<circle cx="${pivotX}" cy="${pivotY}" r="6" fill="#11676a"/><circle cx="${pivotX}" cy="${pivotY}" r="2.6" fill="#8ac9ba"/>
<path d="${shade}" fill="#176b6d"/><path d="M${shadeX - 9} ${shadeY + 1} Q${shadeX} ${shadeY - 7} ${shadeX + 10} ${shadeY + 1} L${shadeX + 5} ${shadeY + 5} Z" fill="${glow > 0 ? "#ffd66f" : "#184f54"}" opacity="${0.35 + glow * 0.65}"/>
${glow > 0 ? `<circle cx="${shadeX + 1}" cy="${shadeY + 2}" r="${3 + glow * 2}" fill="url(#bulb)" opacity="${0.75 + glow * 0.25}"/>` : ""}
<rect x="188" y="228" width="56" height="10" rx="2" fill="#d7c3a3"/><rect x="191" y="225" width="50" height="10" rx="2" fill="#e7d6ba"/><rect x="194" y="228" width="44" height="5" rx="1" fill="#c8b394"/>
</g></svg>`;
}
