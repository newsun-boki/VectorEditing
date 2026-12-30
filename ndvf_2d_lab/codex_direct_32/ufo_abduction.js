function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = t => { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
  const dusk = smooth((0.5 - v) * 2);
  const night = smooth((v - 0.5) * 2);
  const skyTop = v <= 0.5
    ? `rgb(${Math.round(mix(232, 88, v * 2))},${Math.round(mix(120, 68, v * 2))},${Math.round(mix(104, 124, v * 2))})`
    : `rgb(${Math.round(mix(88, 15, (v - 0.5) * 2))},${Math.round(mix(68, 27, (v - 0.5) * 2))},${Math.round(mix(124, 56, (v - 0.5) * 2))})`;
  const skyLow = v <= 0.5
    ? `rgb(${Math.round(mix(246, 142, v * 2))},${Math.round(mix(173, 100, v * 2))},${Math.round(mix(114, 150, v * 2))})`
    : `rgb(${Math.round(mix(142, 15, (v - 0.5) * 2))},${Math.round(mix(100, 27, (v - 0.5) * 2))},${Math.round(mix(150, 56, (v - 0.5) * 2))})`;
  const hill = v <= 0.5
    ? `rgb(${Math.round(mix(104, 54, v * 2))},${Math.round(mix(136, 88, v * 2))},${Math.round(mix(86, 92, v * 2))})`
    : `rgb(${Math.round(mix(54, 24, (v - 0.5) * 2))},${Math.round(mix(88, 44, (v - 0.5) * 2))},${Math.round(mix(92, 56, (v - 0.5) * 2))})`;
  const saucerY = 74 + 72 * smooth(u);
  const scale = 0.82 + 0.18 * smooth(u);
  const beam = smooth((u - 0.18) / 0.82);
  const orbY = mix(244, 212 - 24 * smooth((u - 0.5) * 2), beam);
  const starOpacity = 0.12 + 0.88 * smooth((v - 0.18) / 0.82);
  const stars = [[54,82,1.8],[91,56,1.5],[125,83,1.4],[209,66,1.7],[252,85,1.5],[71,110,1.2],[229,103,1.2],[184,51,1.1],[104,96,1.1],[267,119,1.2]];
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/><defs><clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath><linearGradient id="sky" x2="0" y2="1"><stop stop-color="${skyTop}"/><stop offset="1" stop-color="${skyLow}"/></linearGradient><linearGradient id="beam" x2="0" y2="1"><stop stop-color="#adff67" stop-opacity=".62"/><stop offset="1" stop-color="#baff8a" stop-opacity=".08"/></linearGradient><radialGradient id="glow"><stop stop-color="#fff" stop-opacity=".95"/><stop offset="1" stop-color="#c8ff9f" stop-opacity=".1"/></radialGradient></defs><g clip-path="url(#med)"><rect x="19" y="19" width="282" height="282" fill="url(#sky)"/>`;
  stars.forEach(([x,y,r]) => {
    s += `<circle cx="${x}" cy="${y}" r="${r}" fill="#fff4ce" opacity="${starOpacity}"/>`;
  });
  if (night > 0.05) {
    s += `<path d="M239 56a17 17 0 1 0 17 20 14 14 0 0 1-17-20z" fill="#f6e9ad" opacity="${night}"/>`;
  }
  s += `<path d="M19 151 Q58 126 94 145 T160 143 T226 136 T301 147 L301 301 19 301Z" fill="${v < .5 ? '#8e6496' : '#3c416f'}" opacity=".92"/>`;
  if (beam > 0.01) {
    const top = saucerY + 11 * scale;
    s += `<path d="M160 ${top} L${mix(104,126,u)} 244 Q160 263 ${mix(214,194,u)} 244Z" fill="url(#beam)" opacity="${beam}"/>`;
    s += `<path d="M160 ${top} L${mix(138,147,u)} 239 L${mix(181,173,u)} 239Z" fill="#d8ffac" opacity="${0.10 + .15 * beam}"/>`;
  }
  s += `<path d="M19 234 Q42 221 62 235 Q82 245 102 231 Q119 222 140 235 Q160 246 180 233 Q198 224 218 235 Q238 246 258 233 Q280 220 301 234 L301 301 19 301Z" fill="${hill}"/>`;
  s += `<path d="M19 250 Q42 237 59 250 Q78 263 99 249 Q121 237 141 251 Q160 265 181 250 Q200 238 220 251 Q240 264 261 249 Q280 237 301 249 L301 301 19 301Z" fill="${v < .5 ? '#36544a' : '#29484d'}"/>`;
  s += `<path d="M19 265 Q43 251 64 267 Q82 280 104 265 Q126 252 146 268 Q163 282 184 267 Q205 252 226 267 Q247 281 267 266 Q285 253 301 265 L301 301 19 301Z" fill="${v < .5 ? '#2c4947' : '#28494d'}"/>`;
  const tree = (x, y, k) => `<path d="M${x} ${y} l${-9*k} ${18*k} h${6*k} l${-8*k} ${14*k} h${22*k} l${-8*k} ${-14*k} h${6*k}Z" fill="#17353b"/>`;
  s += tree(40,205,.8) + tree(52,214,.55) + tree(280,204,.82) + tree(270,216,.55);
  if (u < .18) {
    s += `<ellipse cx="160" cy="244" rx="11" ry="10" fill="url(#glow)" opacity=".35"/>`;
  }
  s += `<circle cx="160" cy="${orbY}" r="11" fill="url(#glow)" opacity="${beam ? .8 : .3}"/><circle cx="160" cy="${orbY}" r="6.4" fill="#fffdf0" stroke="#d9efc8" stroke-width="2"/>`;
  if (u > .72) {
    const ringY = orbY + 7;
    s += `<ellipse cx="160" cy="${ringY}" rx="${12 + 8*u}" ry="3" fill="none" stroke="#a8ff6a" stroke-width="2" opacity="${.35 + .35*beam}"/><ellipse cx="160" cy="${ringY+5}" rx="${18 + 8*u}" ry="3" fill="none" stroke="#a8ff6a" stroke-width="1.5" opacity=".3"/>`;
  }
  s += `<g transform="translate(160 ${saucerY}) scale(${scale})"><ellipse cx="0" cy="7" rx="42" ry="7" fill="#202d39"/><path d="M-39 1 Q-31 -8 0 -8 Q31 -8 39 1 Q31 10 0 10 Q-31 10 -39 1Z" fill="#d9e4df" stroke="#b7c9cc" stroke-width="1.5"/><path d="M-28 -1 Q-21 -20 0 -20 Q21 -20 28 -1Z" fill="#9ad5dc" stroke="#d1eeee" stroke-width="2"/><path d="M-23 -3 Q-17 -16 0 -16 Q17 -16 23 -3Z" fill="#536c80" opacity=".85"/><path d="M-35 2 Q0 12 35 2" fill="none" stroke="#effff0" stroke-width="3"/>`;
  [-27,-14,0,14,27].forEach(x => { s += `<circle cx="${x}" cy="3" r="2.7" fill="${v > .8 ? '#b7ff54' : '#d7ff9b'}"/>`; });
  s += `</g></g></svg>`;
  return s;
}
