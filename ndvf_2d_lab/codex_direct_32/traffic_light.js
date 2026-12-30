function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const mix = (a, b, t) => Math.round(a + (b - a) * t);
  const hex = (a, b, t) => "#" + [1, 3, 5].map(i =>
    mix(parseInt(a.slice(i, i + 2), 16), parseInt(b.slice(i, i + 2), 16), t)
      .toString(16).padStart(2, "0")
  ).join("");
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const esc = n => Number(n).toFixed(2);
  const day = 1 - smooth(0.12, 0.48, v);
  const night = smooth(0.52, 0.9, v);
  const rain = Math.max(0, 1 - Math.abs(v - 0.5) / 0.5);
  const sky = hex("#8fa6ba", hex("#7bc8f2", "#141e38", night), day);
  const colors = ["#ef4444", "#facc15", "#22c55e"];
  const centers = [96, 150, 204];
  const weights = centers.map((_, i) => {
    const x = u * 2;
    return Math.max(0, 1 - Math.abs(x - i));
  });
  const active = weights.map((w, i) =>
    `url(#glow${i})`
  );
  const clouds = `
    <path d="M29 132 Q31 124 40 123 Q45 108 59 109 Q70 99 84 108 Q95 100 106 110 L122 120 L122 134 L32 134Z" fill="#6f8799" opacity="${esc(0.92 - day * 0.48)}"/>
    <path d="M198 98 Q203 88 214 91 Q223 78 236 87 Q251 78 263 89 Q278 87 286 101 L290 113 L198 113Z" fill="#71899a" opacity="${esc(0.9 - day * 0.48)}"/>
  `;
  let stars = "";
  for (let i = 0; i < 16; i++) {
    const x = 35 + ((i * 47) % 248);
    const y = 35 + ((i * 31) % 112);
    stars += `<circle cx="${x}" cy="${y}" r="${i % 4 === 0 ? 1.5 : 1}" fill="#e6f2ff" opacity="${esc(night * (0.35 + (i % 3) * 0.2))}"/>`;
  }
  let drops = "";
  const rainLines = [[47,164],[78,170],[108,165],[237,161],[266,167],[54,201],[84,207],[233,203],[261,198]];
  for (const [x, y] of rainLines) {
    drops += `<path d="M${x} ${y}l-7 14" stroke="#e4edf2" stroke-width="3" stroke-linecap="round" opacity="${esc(rain * 0.85)}"/>`;
  }
  let halos = "";
  for (let i = 0; i < 3; i++) {
    halos += `<radialGradient id="glow${i}"><stop offset="0" stop-color="${colors[i]}" stop-opacity=".62"/><stop offset=".48" stop-color="${colors[i]}" stop-opacity=".22"/><stop offset="1" stop-color="${colors[i]}" stop-opacity="0"/></radialGradient>
      <circle cx="160" cy="${centers[i]}" r="64" fill="url(#glow${i})" opacity="${esc(weights[i] * night)}"/>
      <circle cx="160" cy="${centers[i]}" r="35" fill="${colors[i]}" opacity="${esc(weights[i] * rain * 0.18)}"/>`;
  }
  let lamps = "";
  for (let i = 0; i < 3; i++) {
    const w = weights[i];
    const lit = w > 0;
    const lens = lit ? colors[i] : "#334155";
    lamps += `<circle cx="160" cy="${centers[i]}" r="22" fill="#0f1b2b"/>
      <circle cx="160" cy="${centers[i]}" r="19.5" fill="${lit ? lens : "#334155"}"/>
      <circle cx="160" cy="${centers[i]}" r="15.5" fill="${lit ? lens : "#3d5065"}" opacity="${lit ? esc(0.92 + 0.08 * w) : "1"}"/>
      ${lit ? `<path d="M148 ${centers[i]-11}q5-5 12-4" fill="none" stroke="#fff4c2" stroke-width="3" stroke-linecap="round" opacity=".8"/>` : ""}`;
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<defs><clipPath id="badge"><circle cx="160" cy="160" r="141"/></clipPath>${halos}</defs>
<rect width="320" height="320" fill="#ffffff"/>
<g clip-path="url(#badge)">
<circle cx="160" cy="160" r="141" fill="${sky}"/>
${stars}${clouds}
<path d="M155 238h10v63h-10z" fill="#273849"/>
<path d="M151 244h6v54h-6zM163 244h6v54h-6z" fill="#40596a"/>
<path d="M145 296h30v5h-30z" fill="#243343"/>
${drops}
${halos.replace(/<radialGradient[\s\S]*?<\/radialGradient>/g, "")}
<rect x="122" y="56" width="76" height="188" rx="15" fill="#111d2d"/>
<path d="M138 61h42q10 4 10 16v146q0 12-11 16h-41q-10-4-10-16V77q0-12 10-16z" fill="#1e2d40"/>
<path d="M130 80v130q0 8 6 11V72q-6 2-6 8z" fill="#33465a"/>
<path d="M183 57q8 4 8 14v158q0 10-8 14z" fill="#111b2a"/>
${lamps}
</g>
</svg>`;
}
