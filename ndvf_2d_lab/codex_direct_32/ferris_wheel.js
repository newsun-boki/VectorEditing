function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => Math.round(a + (b - a) * t);
  const color = (a, b, t) => {
    const x = a.match(/\w\w/g).map(h => parseInt(h, 16));
    const y = b.match(/\w\w/g).map(h => parseInt(h, 16));
    return "#" + x.map((n, i) => mix(n, y[i], t).toString(16).padStart(2, "0")).join("");
  };
  const lerp = (a, b, t) => a + (b - a) * t;
  const dusk = Math.max(0, 1 - Math.abs(v - 0.5) * 2);
  const day = 1 - v;
  const night = v;
  const sky = v <= 0.5 ? color("#74c4f0", "#ef7662", v * 2) : color("#ef7662", "#142244", (v - 0.5) * 2);
  const ground = v <= 0.5 ? color("#55b84a", "#ce8a43", v * 2) : color("#ce8a43", "#202b50", (v - 0.5) * 2);
  const rim = v <= 0.5 ? color("#b55c45", "#754547", v * 2) : color("#754547", "#e5a82f", (v - 0.5) * 2);
  const cabinColors = ["#e74d43", "#f5c443", "#20a99a", "#f08b36", "#5588cf", "#db5a86"];
  const angle = u * 60;
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/><defs><clipPath id="badge"><circle cx="160" cy="160" r="141"/></clipPath></defs><g clip-path="url(#badge)"><rect x="19" y="19" width="282" height="282" fill="${sky}"/>`;
  if (day > 0.04) {
    const cloudOpacity = Math.min(0.9, day * 1.2);
    s += `<g fill="#fff" opacity="${cloudOpacity}"><ellipse cx="68" cy="72" rx="27" ry="9"/><circle cx="54" cy="68" r="10"/><circle cx="69" cy="63" r="13"/><circle cx="83" cy="69" r="9"/><ellipse cx="248" cy="91" rx="25" ry="8"/><circle cx="235" cy="87" r="9"/><circle cx="250" cy="82" r="12"/><circle cx="264" cy="88" r="8"/></g>`;
  }
  if (night > 0.04) {
    s += `<g fill="#ffe69a" opacity="${night}"><circle cx="48" cy="51" r="1.5"/><circle cx="93" cy="39" r="1.3"/><circle cx="260" cy="47" r="1.7"/><circle cx="277" cy="112" r="1.2"/><circle cx="42" cy="125" r="1.2"/><circle cx="231" cy="37" r="1.2"/><path d="M247 39a13 13 0 1 0 14 19 11 11 0 0 1-14-19" fill="#ffe69a"/></g>`;
  }
  s += `<circle cx="160" cy="152" r="82" fill="#f7ad68" stroke="${rim}" stroke-width="9"/><circle cx="160" cy="152" r="77" fill="none" stroke="#ffd18b" stroke-width="2" opacity=".8"/>`;
  s += `<g transform="rotate(${angle} 160 152)" stroke="#ffe0aa" stroke-width="4" stroke-linecap="round">`;
  for (let i = 0; i < 6; i++) {
    const a = i * Math.PI / 3;
    const x = 160 + 80 * Math.cos(a), y = 152 + 80 * Math.sin(a);
    s += `<line x1="160" y1="152" x2="${x}" y2="${y}"/>`;
  }
  for (let i = 0; i < 6; i++) {
    const a = i * Math.PI / 3, x = 160 + 78 * Math.cos(a), y = 152 + 78 * Math.sin(a);
    const cabin = cabinColors[i];
    s += `<g transform="translate(${x} ${y}) rotate(${-angle})"><rect x="-8" y="-6" width="16" height="13" rx="2" fill="${cabin}" stroke="#f8d487" stroke-width="1.5"/><rect x="-4" y="-3" width="4" height="5" fill="#ffeeb0" opacity="${0.25 + night * 0.75}"/></g>`;
  }
  s += `</g><circle cx="160" cy="152" r="11" fill="#ffdf85" stroke="#884b45" stroke-width="3"/><circle cx="160" cy="152" r="4" fill="#fff2b0"/>`;
  for (let i = 0; i < 12; i++) {
    const a = (i * 30 + angle) * Math.PI / 180, x = 160 + 82 * Math.cos(a), y = 152 + 82 * Math.sin(a);
    s += `<circle cx="${x}" cy="${y}" r="${lerp(2.3, 3.5, night)}" fill="${night > 0.2 ? "#ffe06a" : "#ffe78b"}" opacity="${0.7 + night * 0.3}"/>`;
  }
  s += `<g fill="none" stroke="#754747" stroke-width="6" stroke-linecap="round"><path d="M112 254L151 153"/><path d="M208 254L169 153"/><path d="M133 254L157 156"/><path d="M187 254L163 156"/></g><path d="M160 153L120 254M160 153L200 254" fill="none" stroke="#a65349" stroke-width="3"/>`;
  s += `<rect x="19" y="254" width="282" height="47" fill="${ground}"/><path d="M19 254H301" stroke="${v < 0.25 ? "#77c95b" : "#e1a15d"}" stroke-width="3"/>`;
  s += `</g><circle cx="160" cy="160" r="141" fill="none" stroke="#ffffff" stroke-width="1"/></svg>`;
  return s;
}
