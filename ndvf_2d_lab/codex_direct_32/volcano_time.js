function render(u, v) {
  u = Number.isFinite(u) ? Math.max(0, Math.min(1, u)) : 0.5;
  v = Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0.5;

  const lerp = (a, b, t) => a + (b - a) * t;
  const mix = (a, b, t) => Math.round(lerp(a, b, t));
  const hex = (a, b, t) =>
    "#" + [1, 3, 5].map(i => mix(parseInt(a.slice(i, i + 2), 16), parseInt(b.slice(i, i + 2), 16), t).toString(16).padStart(2, "0")).join("");
  const night = Math.max(0, Math.min(1, (v - 0.62) / 0.38));
  const day = Math.max(0, Math.min(1, (0.42 - v) / 0.42));
  const sunset = Math.max(0, 1 - Math.abs(v - 0.5) * 2.3);
  const eruption = Math.max(0, (u - 0.18) / 0.82);
  const smoke = Math.max(0, Math.min(1, (u - 0.12) / 0.5));
  const skyTop = hex("#e8796b", "#67bfe2", day);
  const skyMid = hex("#f6a05e", "#8bd7ee", day);
  const skyBottom = hex("#f49a61", "#b2e5ed", day);
  const darkTop = hex(skyTop, "#111a3d", night);
  const darkMid = hex(skyMid, "#25335e", night);
  const darkBottom = hex(skyBottom, "#4a426a", night);
  const lava = hex("#ff9b36", "#ff321d", eruption);
  const id = "volcanoClip";

  let stars = "";
  for (let i = 0; i < 18; i++) {
    const x = 39 + ((i * 47) % 242);
    const y = 35 + ((i * 31) % 92);
    const op = Math.max(0, night * (0.45 + 0.5 * ((i % 4) / 3)));
    stars += `<circle cx="${x}" cy="${y}" r="${i % 3 === 0 ? 1.4 : 0.8}" fill="#fff4c8" opacity="${op.toFixed(3)}"/>`;
  }

  let waves = "";
  for (let i = 0; i < 7; i++) {
    const y = 205 + i * 12;
    const x = 35 + (i % 2) * 23;
    waves += `<path d="M${x} ${y}q18 -5 36 0t36 0t36 0t36 0t36 0" fill="none" stroke="${hex("#f7ad94", "#ff7042", night)}" stroke-width="2" opacity="${(0.25 + i * 0.035).toFixed(2)}"/>`;
  }

  const sunY = lerp(76, 178, Math.max(0, Math.min(1, v * 1.8)));
  const sunOpacity = Math.max(0, Math.min(1, 1 - night * 1.25));
  const craterGlow = Math.max(0, eruption * (0.65 + night * 0.5));

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<defs>
  <clipPath id="${id}"><circle cx="160" cy="160" r="141"/></clipPath>
  <linearGradient id="sky" x2="0" y2="1">
    <stop offset="0" stop-color="${darkTop}"/>
    <stop offset=".52" stop-color="${darkMid}"/>
    <stop offset="1" stop-color="${darkBottom}"/>
  </linearGradient>
  <linearGradient id="sea" x2="0" y2="1">
    <stop offset="0" stop-color="${hex("#a85e70", "#483f67", night)}"/>
    <stop offset="1" stop-color="${hex("#464b78", "#26345c", night)}"/>
  </linearGradient>
  <linearGradient id="mountain" x2=".8" y2="1">
    <stop offset="0" stop-color="${hex("#51413d", "#18202b", night)}"/>
    <stop offset="1" stop-color="${hex("#281f2b", "#101827", night)}"/>
  </linearGradient>
  <radialGradient id="glow">
    <stop offset="0" stop-color="#ffb52e" stop-opacity="${craterGlow.toFixed(3)}"/>
    <stop offset="1" stop-color="#ff3d19" stop-opacity="0"/>
  </radialGradient>
</defs>
<rect width="320" height="320" fill="#ffffff"/>
<g clip-path="url(#${id})">
  <rect x="19" y="19" width="282" height="282" fill="url(#sky)"/>
  ${stars}
  <circle cx="76" cy="${sunY.toFixed(2)}" r="${(25 + sunset * 4).toFixed(2)}" fill="${hex("#fff080", "#ffc052", night)}" opacity="${sunOpacity.toFixed(3)}"/>
  <path d="M19 194 Q65 188 100 195 T178 194 T245 195 T301 192 V301 H19Z" fill="url(#sea)"/>
  ${waves}
  <ellipse cx="160" cy="227" rx="113" ry="17" fill="${hex("#5c4960", "#27243d", night)}"/>
  <ellipse cx="160" cy="225" rx="96" ry="10" fill="${hex("#8e6472", "#3a3557", night)}" opacity=".8"/>
  <ellipse cx="160" cy="177" rx="68" ry="68" fill="url(#glow)"/>
  <path d="M47 225 Q71 215 91 194 Q108 179 120 160 L136 145 Q160 137 184 145 L201 165 Q215 188 231 201 Q247 216 273 225 Q239 239 207 237 Q181 248 160 241 Q133 248 109 238 Q76 240 47 225Z" fill="url(#mountain)"/>
  <path d="M71 222 Q92 208 108 186 L126 157 L140 149 L160 146 L180 150 L195 169 Q207 196 226 214 L247 225 Q217 231 196 228 Q177 238 160 233 Q137 240 117 230 Q94 233 71 222Z" fill="${hex("#45343a", "#20222b", night)}"/>
  <path d="M131 151 Q143 141 160 143 Q178 142 189 151 L182 158 Q161 152 139 159Z" fill="${hex("#ed733c", "#ff4a20", night)}"/>
  <path d="M143 155 Q151 160 148 173 Q145 184 137 195 Q134 206 125 216" fill="none" stroke="${hex("#f5763b", "#ff3e19", night)}" stroke-width="${(2 + eruption * 4).toFixed(2)}" stroke-linecap="round"/>
  <path d="M171 155 Q166 166 173 177 Q181 188 180 201 Q183 210 190 216" fill="none" stroke="${hex("#f5763b", "#ff3e19", night)}" stroke-width="${(2 + eruption * 4).toFixed(2)}" stroke-linecap="round"/>
  <path d="M158 153 Q156 166 162 177 Q165 187 158 198" fill="none" stroke="${lava}" stroke-width="${(1 + eruption * 4).toFixed(2)}" stroke-linecap="round"/>
  <g opacity="${(eruption * 0.95).toFixed(3)}">
    <path d="M151 147 Q144 133 145 120 Q145 108 151 96 M162 146 Q165 130 160 116 Q157 103 162 91 M171 146 Q180 132 177 119 Q176 110 183 101" fill="none" stroke="#ff4b1b" stroke-width="7" stroke-linecap="round"/>
    <path d="M151 147 Q147 130 151 116 Q154 103 160 90 M162 146 Q163 128 160 116 M171 146 Q178 132 177 119" fill="none" stroke="#ffca49" stroke-width="3" stroke-linecap="round"/>
  </g>
  <g opacity="${smoke.toFixed(3)}">
    <path d="M158 145 C145 133 160 124 151 113 C140 102 153 92 165 91 C158 78 170 66 183 70 C190 55 207 54 216 64 C231 65 239 78 234 89 C231 101 216 103 205 103 C195 115 182 117 172 112 C171 126 166 139 158 145Z" fill="${hex("#8c8180", "#574f5b", night)}"/>
    <path d="M166 106 C171 94 180 89 190 90 C185 80 193 71 202 70 C211 69 219 76 218 85 C227 87 228 95 220 99 C211 104 203 98 197 106 C187 112 177 111 166 106Z" fill="${hex("#aaa0a0", "#777180", night)}" opacity=".8"/>
  </g>
</g>
<circle cx="160" cy="160" r="141" fill="none" stroke="#ffffff" stroke-width="2"/>
</svg>`;
}
