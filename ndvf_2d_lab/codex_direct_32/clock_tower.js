function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const lerpColor = (a, b, t) => {
    const hex = s => [parseInt(s.slice(1, 3), 16), parseInt(s.slice(3, 5), 16), parseInt(s.slice(5, 7), 16)];
    const A = hex(a), B = hex(b);
    return "#" + A.map((x, i) => Math.round(mix(x, B[i], t)).toString(16).padStart(2, "0")).join("");
  };
  const morning = ["#72c4f0", "#d8a678", "#fef9e7", "#f6c15e", "#845b4b"];
  const sunset = ["#ed725c", "#b86852", "#fde68a", "#f7a668", "#84453d"];
  const night = ["#17274d", "#475878", "#fef08a", "#f7cf57", "#263653"];
  const blendSet = (a, b, t) => a.map((x, i) => lerpColor(x, b[i], t));
  let colors;
  if (v <= 0.5) colors = blendSet(morning, sunset, v * 2);
  else colors = blendSet(sunset, night, (v - 0.5) * 2);
  const [sky, tower, dial, accent, shadow] = colors;
  const nightAmount = Math.max(0, (v - 0.68) / 0.32);
  const dawnAmount = Math.max(0, 1 - Math.abs(v - 0.5) * 2);
  const hourAngle = 180 - 180 * u;
  const minuteAngle = -90 + 180 * u;
  const hand = (angle, length, width) => {
    const r = angle * Math.PI / 180;
    return `<line x1="160" y1="152" x2="${(160 + Math.cos(r) * length).toFixed(2)}" y2="${(152 + Math.sin(r) * length).toFixed(2)}" stroke="#5c3e36" stroke-width="${width}" stroke-linecap="round"/>`;
  };
  let skyDetails = "";
  if (v < 0.5) {
    const sunOpacity = Math.max(0, 1 - v * 2);
    skyDetails += `<circle cx="78" cy="86" r="18" fill="#ffd36b" opacity="${sunOpacity.toFixed(3)}"/>`;
  }
  if (v > 0.5) {
    const t = Math.max(0, (v - 0.5) / 0.5);
    skyDetails += `<path d="M242 62a19 19 0 1 0 17 29 22 22 0 1 1-17-29Z" fill="#ffe6a0" opacity="${t.toFixed(3)}"/>`;
    [[72,72,2.4],[106,48,2],[205,56,2.2],[265,113,2],[89,119,1.7],[232,132,1.8]].forEach(([x,y,r],i) => {
      skyDetails += `<circle cx="${x}" cy="${y}" r="${r}" fill="#fff1b8" opacity="${(t * (0.72 + (i % 3) * 0.09)).toFixed(3)}"/>`;
    });
  }
  const ticks = Array.from({length: 12}, (_, i) => {
    const a = (i * 30 - 90) * Math.PI / 180;
    const x1 = 160 + Math.cos(a) * 24, y1 = 152 + Math.sin(a) * 24;
    const x2 = 160 + Math.cos(a) * 29, y2 = 152 + Math.sin(a) * 29;
    return `<line x1="${x1.toFixed(2)}" y1="${y1.toFixed(2)}" x2="${x2.toFixed(2)}" y2="${y2.toFixed(2)}" stroke="#73483d" stroke-width="2.5" stroke-linecap="round"/>`;
  }).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<rect width="320" height="320" fill="#ffffff"/>
<defs><clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath><radialGradient id="glow"><stop offset="0" stop-color="#ffe46b" stop-opacity=".8"/><stop offset="1" stop-color="#ffe46b" stop-opacity="0"/></radialGradient></defs>
<g clip-path="url(#med)">
<circle cx="160" cy="160" r="141" fill="${sky}"/>
${skyDetails}
<path d="M19 181 Q160 111 301 181 L301 320H19Z" fill="${accent}" opacity=".55"/>
<path d="M40 137 L160 54 L280 137 L280 301 L40 301Z" fill="${tower}"/>
<path d="M40 137 L160 54 L280 137 L266 137 L160 67 L54 137Z" fill="#f9e5a0"/>
<path d="M40 137 L160 54 L280 137 L280 145 L160 68 L40 145Z" fill="${shadow}" opacity=".28"/>
<path d="M40 137 L160 54 L280 137" fill="none" stroke="${shadow}" stroke-width="5" stroke-linejoin="round"/>
<rect x="82" y="152" width="16" height="31" fill="${shadow}" opacity=".75"/>
<rect x="222" y="152" width="16" height="31" fill="${shadow}" opacity=".75"/>
<rect x="82" y="210" width="16" height="29" fill="${shadow}" opacity=".75"/>
<rect x="222" y="210" width="16" height="29" fill="${shadow}" opacity=".75"/>
<path d="M148 301v-44a12 12 0 0 1 24 0v44Z" fill="${shadow}"/>
${nightAmount > 0 ? `<circle cx="160" cy="152" r="52" fill="url(#glow)" opacity="${nightAmount.toFixed(3)}"/>` : ""}
<circle cx="160" cy="152" r="34" fill="${dial}"/>
<circle cx="160" cy="152" r="34" fill="none" stroke="#80584b" stroke-width="1.5" opacity=".7"/>
${ticks}
${hand(hourAngle, 20, 5)}
${hand(minuteAngle, 25, 3.5)}
<circle cx="160" cy="152" r="3.5" fill="#5c3e36"/>
</g></svg>`;
}
