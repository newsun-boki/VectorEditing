function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const space = smooth(0.62, 1, v);
  const day = 1 - smooth(0.15, 0.5, v);
  const sky = (a, b) => `rgb(${Math.round(mix(a[0], b[0], b[3]))},${Math.round(mix(a[1], b[1], b[3]))},${Math.round(mix(a[2], b[2], b[3]))})`;
  const lerpColor = (a, b, t) => `rgb(${Math.round(mix(a[0], b[0], t))},${Math.round(mix(a[1], b[1], t))},${Math.round(mix(a[2], b[2], t))})`;
  const top = lerpColor([247, 111, 93], [42, 57, 102], space);
  const mid = lerpColor([248, 145, 91], [23, 40, 83], space);
  const low = lerpColor([255, 203, 88], [13, 28, 65], space);
  const groundY = 264;
  const rocketY = mix(184, 34, u);
  const lift = smooth(0.08, 0.42, u);
  const flame = smooth(0.12, 0.35, u);
  const smoke = 1 - smooth(0.08, 0.38, u);
  const stars = Array.from({ length: 24 }, (_, i) => {
    const x = 37 + ((i * 67) % 246);
    const y = 42 + ((i * 43) % 177);
    const r = [1, 1.4, 1.8, 1.1][i % 4];
    return `<circle cx="${x}" cy="${y}" r="${r}" fill="#fff4d5" opacity="${(space * (0.45 + (i % 3) * 0.18)).toFixed(2)}"/>`;
  }).join("");
  const cloud = (x, y, s, color, opacity) => `<g transform="translate(${x} ${y}) scale(${s})" fill="${color}" opacity="${opacity}"><path d="M0 14h64c7 0 10-10 2-13-4-2-8 0-10 3C53-9 34-9 29 4 20-5 8 0 9 8 2 7-2 10 0 14z"/></g>`;
  const moon = `<path d="M251 63a18 18 0 1 0 18 25 16 16 0 0 1-18-25z" fill="#fff0bd" opacity="${space.toFixed(2)}"/>`;
  const rocket = `<g transform="translate(160 ${rocketY.toFixed(1)})">
    <path d="M0-91 C-18-76-27-48-27-20 L-24 23 -14 34 14 34 24 23 27-20 C27-48 18-76 0-91Z" fill="#f8f8f5" stroke="#344557" stroke-width="3"/>
    <path d="M-23-62 Q0-68 23-62 L26-48 -26-48Z" fill="#e96559"/>
    <path d="M-24 12 Q-43 22-40 48 L-26 40 -15 45Z" fill="#e95450" stroke="#344557" stroke-width="3" stroke-linejoin="round"/>
    <path d="M24 12 Q43 22 40 48 L26 40 15 45Z" fill="#e95450" stroke="#344557" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="0" cy="-34" r="16" fill="#8dd8ef" stroke="#344557" stroke-width="4"/>
    <circle cx="0" cy="-34" r="10" fill="#bceeff"/>
    <path d="M-3 12 Q-7 24 0 47 Q7 24 3 12 Q0 7-3 12Z" fill="#9de5f4" stroke="#344557" stroke-width="2"/>
    <path d="M-9-75 Q-3-84 0-87" fill="none" stroke="#fff" stroke-width="3" opacity=".8"/>
  </g>`;
  let exhaust = "";
  if (flame > 0.01) {
    const len = mix(22, 83, u);
    exhaust = `<path d="M151 ${rocketY + 45} Q160 ${rocketY + 49} 169 ${rocketY + 45} Q166 ${rocketY + len * 0.72} 160 ${rocketY + len} Q154 ${rocketY + len * 0.72} 151 ${rocketY + 45}" fill="#ef793c" opacity="${flame.toFixed(2)}"/>
      <path d="M155 ${rocketY + 45} Q160 ${rocketY + 51} 165 ${rocketY + 45} Q163 ${rocketY + len * 0.6} 160 ${rocketY + len * 0.82} Q157 ${rocketY + len * 0.6} 155 ${rocketY + 45}" fill="#ffd34f" opacity="${flame.toFixed(2)}"/>`;
  }
  const launchSmoke = `<g opacity="${smoke.toFixed(2)}" fill="#f5f0dc">
    <ellipse cx="160" cy="248" rx="54" ry="15"/><circle cx="124" cy="244" r="14"/><circle cx="143" cy="237" r="16"/><circle cx="177" cy="239" r="17"/><circle cx="197" cy="246" r="13"/>
  </g>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
  <defs><clipPath id="med"><circle cx="160" cy="160" r="140"/></clipPath><linearGradient id="sky" x2="0" y2="1"><stop stop-color="${top}"/><stop offset=".54" stop-color="${mid}"/><stop offset="1" stop-color="${low}"/></linearGradient></defs>
  <rect width="320" height="320" fill="#ffffff"/>
  <g clip-path="url(#med)">
    <rect x="20" y="20" width="280" height="280" fill="url(#sky)"/>
    ${cloud(39, 99, 0.9, "#fff1e4", (0.82 * day).toFixed(2))}
    ${cloud(221, 153, 0.8, "#ffe2ca", (0.85 * (1 - space)).toFixed(2))}
    ${stars}${moon}
    ${cloud(77, 229, 1.14, "#d7e5df", (0.9 * (1 - space)).toFixed(2))}
    <rect x="40" y="${groundY}" width="240" height="36" fill="${lerpColor([75, 94, 104], [31, 44, 66], space)}"/>
    <path d="M50 264h220" stroke="#d4d9d3" stroke-width="4"/>
    ${launchSmoke}${exhaust}${rocket}
  </g></svg>`;
}
