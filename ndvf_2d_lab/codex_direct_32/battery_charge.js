function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const color = v < 0.5
    ? `rgb(${Math.round(mix(14, 34, v * 2))},${Math.round(mix(165, 197, v * 2))},${Math.round(mix(233, 94, v * 2))})`
    : `rgb(${Math.round(mix(34, 245, (v - 0.5) * 2))},${Math.round(mix(197, 158, (v - 0.5) * 2))},${Math.round(mix(94, 11, (v - 0.5) * 2))})`;
  const fillTop = 272 - (28 + 160 * u);
  const eco = 1 - smooth(0.12, 0.42, v);
  const turbo = smooth(0.58, 0.9, v);
  const bars = Array.from({ length: 6 }, (_, i) => {
    const y = 184 + i * 15;
    return `<rect x="112" y="${y}" width="96" height="4" rx="2" fill="#8de7ff" opacity="${(0.78 - i * 0.035).toFixed(2)}"/>`;
  }).join("");
  const sparks = [
    [77, 177, -8, 0], [243, 177, 8, 0], [82, 208, -6, 5], [238, 208, 6, 5]
  ].map(([x, y, dx, dy]) =>
    `<path d="M${x} ${y} l${dx} ${dy} l${-dx * 0.35} ${dy + 9}" fill="none" stroke="#fde047" stroke-width="3" stroke-linecap="round" opacity="${turbo.toFixed(2)}"/>`
  ).join("");
  const sparkles = [[126, 38], [194, 39], [111, 51], [209, 51]].map(([x, y], i) =>
    `<path d="M${x} ${y - 5}v10 M${x - 5} ${y}h10" stroke="#facc15" stroke-width="2" stroke-linecap="round" opacity="${(turbo * (0.65 + 0.1 * i)).toFixed(2)}"/>`
  ).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<defs>
  <linearGradient id="frame" x2="0" y2="1"><stop stop-color="#536278"/><stop offset="1" stop-color="#3f4d60"/></linearGradient>
  <linearGradient id="charge" x2="0" y2="1"><stop stop-color="${color}"/><stop offset="1" stop-color="${v > 0.8 ? "#d97706" : v < 0.2 ? "#16a34a" : "#0284c7"}"/></linearGradient>
  <clipPath id="inside"><rect x="106" y="78" width="108" height="194" rx="10"/></clipPath>
  <radialGradient id="aura"><stop stop-color="#facc15" stop-opacity=".52"/><stop offset="1" stop-color="#facc15" stop-opacity="0"/></radialGradient>
</defs>
<rect width="320" height="320" fill="#ffffff"/>
<ellipse cx="160" cy="291" rx="70" ry="7" fill="#e7edf1"/>
<ellipse cx="160" cy="56" rx="41" ry="23" fill="url(#aura)" opacity="${turbo.toFixed(2)}"/>
<rect x="132" y="42" width="56" height="22" rx="9" fill="#68788f"/>
<rect x="139" y="47" width="42" height="12" rx="5" fill="#aab7c6"/>
<rect x="92" y="64" width="136" height="222" rx="21" fill="url(#frame)"/>
<rect x="98" y="70" width="124" height="210" rx="17" fill="#718096"/>
<rect x="104" y="76" width="112" height="198" rx="12" fill="#0a1b29"/>
<g clip-path="url(#inside)">
  <rect x="106" y="${fillTop.toFixed(2)}" width="108" height="${(272 - fillTop).toFixed(2)}" fill="url(#charge)"/>
  <path d="M110 167h100v8H110z" fill="#50d7ff" opacity="${(1 - turbo * 0.65).toFixed(2)}"/>
  <g opacity="${(1 - eco).toFixed(2)}">${bars}</g>
  <path d="M117 86v70" stroke="#b6d9e7" stroke-width="3" stroke-linecap="round" opacity=".72"/>
  <path d="M111 84v82" stroke="#e0f5ff" stroke-width="1.5" stroke-linecap="round" opacity=".65"/>
  <path d="M160 193l-17 32h14l-5 24 27-37h-15l8-19z" fill="#fff176" stroke="#fff9c4" stroke-width="2" stroke-linejoin="round" opacity="${turbo.toFixed(2)}"/>
  <path d="M160 202c-8-12-22-8-20 3 2 9 13 13 20 18 7-5 18-9 20-18 2-11-12-15-20-3z" fill="#dcfce7" opacity="${eco.toFixed(2)}"/>
  <path d="M160 214c0-10 5-15 12-17" fill="none" stroke="#16a34a" stroke-width="2" stroke-linecap="round" opacity="${eco.toFixed(2)}"/>
</g>
<rect x="92" y="64" width="136" height="222" rx="21" fill="none" stroke="#4b596d" stroke-width="5"/>
<path d="M108 77h104" stroke="#c6d1dc" stroke-width="2" opacity=".8"/>
<path d="M107 82v184" stroke="#95a4b5" stroke-width="2" opacity=".7"/>
<path d="M213 83v182" stroke="#26384a" stroke-width="3" opacity=".8"/>
<circle cx="108" cy="84" r="2.5" fill="#d6e1ea"/>
<circle cx="212" cy="84" r="2.5" fill="#d6e1ea"/>
<circle cx="108" cy="269" r="2.5" fill="#a7b4c1"/>
<circle cx="212" cy="269" r="2.5" fill="#a7b4c1"/>
<circle cx="160" cy="238" r="4" fill="#fef08a" opacity="${(smooth(0, 0.25, u) * (1 - turbo)).toFixed(2)}"/>
${sparkles}${sparks}
</svg>`;
}
