function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const lerpColor = (a, b, t) => {
    const x = a.match(/[0-9a-f]{2}/gi).map(h => parseInt(h, 16));
    const y = b.match(/[0-9a-f]{2}/gi).map(h => parseInt(h, 16));
    return "#" + x.map((n, i) => Math.round(mix(n, y[i], t)).toString(16).padStart(2, "0")).join("");
  };
  const sky = v < 0.5 ? lerpColor("#84d0f5", "#5eb8ee", v * 2) : lerpColor("#5eb8ee", "#f38864", (v - 0.5) * 2);
  const horizon = mix(240, 236, v);
  const headY = mix(188, 104, u);
  const stemTop = headY + 17;
  const tilt = (v - 0.5) * 12;
  const scale = mix(0.42, 1.08, u);
  const leaves = [];
  const leafCount = u < 0.18 ? 2 : u < 0.7 ? 4 : 6;
  for (let i = 0; i < leafCount; i++) {
    const t = (i + 1) / (leafCount + 1);
    const y = mix(235, stemTop + 20, t);
    const side = i % 2 === 0 ? -1 : 1;
    const length = mix(21, 43, u) * (0.72 + 0.28 * Math.sin((i + 1) * 2));
    const tipX = 160 + side * length;
    const tipY = y - mix(4, 12, u);
    leaves.push(`<path d="M160 ${y} Q${160 + side * length * .38} ${y - 10} ${tipX} ${tipY} Q${160 + side * length * .68} ${y + 12} 160 ${y + 5}Z" fill="${i % 2 ? "#3c9b4c" : "#55ad53"}" stroke="#398d48" stroke-width="1"/><path d="M160 ${y + 2} Q${160 + side * length * .48} ${y} ${tipX} ${tipY}" fill="none" stroke="#327f43" stroke-width="1.5"/>`);
  }
  const petalCount = 12 + Math.round(u * 8);
  let petals = "";
  for (let i = 0; i < petalCount; i++) {
    const angle = i * 360 / petalCount;
    const r = mix(8, 18, u);
    petals += `<ellipse cx="0" cy="${-r * 1.18}" rx="${mix(3, 5, u)}" ry="${mix(5, 10, u)}" fill="${i % 3 ? "#f6b928" : "#ffd34a"}" transform="rotate(${angle})"/>`;
  }
  const headR = mix(7, 17, u);
  const headX = 160 + tilt;
  const bud = u < 0.12
    ? `<ellipse cx="${headX}" cy="${headY}" rx="5" ry="8" fill="#4d9d43" stroke="#357f3a" stroke-width="2"/>`
    : `<g transform="translate(${headX} ${headY}) rotate(${tilt})">${petals}<circle r="${headR}" fill="#8b4b24"/><circle r="${headR * .72}" fill="#68401f"/><circle cx="-4" cy="-3" r="1.5" fill="#d08a34"/><circle cx="4" cy="2" r="1.5" fill="#d08a34"/><circle cx="0" cy="6" r="1.3" fill="#d08a34"/><circle cx="3" cy="-5" r="1.2" fill="#d08a34"/><circle cx="-5" cy="4" r="1.2" fill="#d08a34"/></g>`;
  const sunX = mix(82, 240, v);
  const sunY = v < .5 ? mix(82, 56, v * 2) : mix(56, 94, (v - .5) * 2);
  const sunFill = v > .65 ? "#ffb34f" : "#ffd84f";
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/><defs><clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath></defs><g clip-path="url(#med)"><rect x="19" y="19" width="282" height="282" fill="${sky}"/><circle cx="${sunX}" cy="${sunY}" r="25" fill="${sunFill}"/><circle cx="${sunX}" cy="${sunY}" r="19" fill="#ffe68a" opacity=".82"/><path d="M19 ${horizon} Q53 ${horizon - 12} 92 ${horizon + 2} Q126 ${horizon + 11} 160 ${horizon + 1} Q208 ${horizon - 9} 244 ${horizon + 2} Q274 ${horizon + 11} 301 ${horizon - 1} L301 301 L19 301Z" fill="#68b85a"/><path d="M19 257 Q55 239 93 258 Q122 274 160 257 Q202 239 236 257 Q268 273 301 253 L301 301 L19 301Z" fill="#4d9c49"/><path d="M160 242 C160 ${mix(224, stemTop + 12, u)} 160 ${stemTop + 8} ${headX} ${headY + 7}" fill="none" stroke="#398d49" stroke-width="${mix(4, 7, u)}" stroke-linecap="round"/>${leaves.join("")}<path d="M124 243 Q160 226 196 243 L190 277 Q160 289 130 277Z" fill="#b85b3e"/><ellipse cx="160" cy="243" rx="37" ry="10" fill="#8c4d32"/><ellipse cx="160" cy="239" rx="31" ry="6" fill="#a95a3a"/><path d="M131 263 Q160 271 189 263" fill="none" stroke="#cf7650" stroke-width="2" opacity=".65"/>${bud}</g><circle cx="160" cy="160" r="141" fill="none" stroke="#ffffff" stroke-width="1"/></svg>`;
}
