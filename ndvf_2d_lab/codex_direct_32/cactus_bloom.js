function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const mix = (a, b, t) => Math.round(a + (b - a) * t);
  const hexMix = (a, b, t) => {
    const ca = a.match(/[a-f\d]{2}/gi).map(x => parseInt(x, 16));
    const cb = b.match(/[a-f\d]{2}/gi).map(x => parseInt(x, 16));
    return "#" + ca.map((x, i) => mix(x, cb[i], t).toString(16).padStart(2, "0")).join("");
  };
  const blend3 = (a, b, c, t) => t < 0.5 ? hexMix(a, b, t * 2) : hexMix(b, c, (t - 0.5) * 2);
  const day = Math.max(0, 1 - v * 2);
  const night = Math.max(0, (v - 0.5) * 2);
  const sky = blend3("#74c6f0", "#e86458", "#182348", v);
  const duneBack = blend3("#eab676", "#e79a63", "#515b85", v);
  const duneMid = blend3("#d99a61", "#cc7452", "#424d78", v);
  const duneFront = blend3("#bf7851", "#aa5745", "#303b68", v);
  const cactus = blend3("#4da656", "#667849", "#164f53", v);
  const rib = blend3("#388b49", "#53643e", "#103f49", v);
  const flower = blend3("#f044a5", "#ec4b9d", "#ff70df", v);
  const glow = 0.3 + night * 0.7;
  const sunY = 74 + Math.max(0, 1 - Math.abs(v - 0.5) * 2) * 144;
  const sunOpacity = v < 0.62 ? 1 : Math.max(0, 1 - (v - 0.62) * 8);
  const moonOpacity = Math.max(0, (v - 0.66) / 0.34);
  const bud = Math.max(0, Math.min(1, u * 2));
  const bloom = Math.max(0, (u - 0.5) * 2);

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<rect width="320" height="320" fill="#ffffff"/>
<defs><clipPath id="badge"><circle cx="160" cy="160" r="141"/></clipPath></defs>
<g clip-path="url(#badge)">
<rect x="19" y="19" width="282" height="282" fill="${sky}"/>`;

  if (v < 0.68) {
    s += `<circle cx="232" cy="${sunY}" r="${12 + day * 5}" fill="#ffd66a" opacity="${sunOpacity}"/>`;
  }
  s += `<g opacity="${moonOpacity}"><circle cx="232" cy="74" r="16" fill="#fff2be"/><circle cx="240" cy="68" r="14" fill="${sky}"/></g>`;

  const stars = [[48,58,1.5],[78,88,1],[104,45,1.2],[132,68,1],[183,48,1.5],[204,93,1],[263,48,1.4],[276,112,1],[54,183,1.5],[244,180,1],[262,197,1.8],[224,211,1]];
  stars.forEach((p, i) => {
    const op = night * (0.45 + (i % 3) * 0.2);
    s += `<circle cx="${p[0]}" cy="${p[1]}" r="${p[2]}" fill="#fff4cf" opacity="${op}"/>`;
  });

  s += `<path d="M19 224 Q51 208 83 222 T147 223 Q178 206 211 220 T265 228 Q284 235 301 224 L301 301 L19 301Z" fill="${duneBack}"/>
<path d="M19 245 Q57 232 91 247 T160 248 Q193 233 222 245 T301 247 L301 301 L19 301Z" fill="${duneMid}"/>
<path d="M19 262 Q54 236 92 260 T163 269 Q198 250 226 262 T301 260 L301 301 L19 301Z" fill="${duneFront}"/>
<path d="M130 248 L130 139 Q130 124 143 120 L143 111 Q143 104 160 104 Q177 104 177 111 L177 120 Q190 124 190 139 L190 248Z" fill="${cactus}"/>
<path d="M130 174 Q113 169 112 157 L112 137 Q112 129 105 129 Q98 129 98 138 L98 159 Q98 168 88 168 Q83 168 83 162 L83 150 Q83 128 103 124 Q124 121 130 140Z" fill="${cactus}"/>
<path d="M190 174 Q207 169 208 157 L208 151 Q208 144 215 144 Q222 144 222 152 L222 157 Q222 168 232 168 Q237 168 237 162 L237 153 Q237 134 218 130 Q197 127 190 141Z" fill="${cactus}"/>`;

  for (let y = 124; y <= 229; y += 22) {
    s += `<path d="M151 ${y} Q160 ${y - 5} 169 ${y}" fill="none" stroke="${rib}" stroke-width="3" stroke-linecap="round" opacity=".75"/>`;
  }
  s += `<path d="M103 139 Q108 135 114 140 M102 151 Q108 147 114 151 M216 139 Q222 136 227 141 M215 153 Q221 149 226 153" fill="none" stroke="${rib}" stroke-width="2.4" stroke-linecap="round"/>`;

  [[54,205,1.2],[244,211,1],[262,197,1.8]].forEach((p, i) => {
    s += `<circle cx="${p[0]}" cy="${p[1]}" r="${p[2]}" fill="#ffe087" opacity="${0.5 + night * 0.4}"/>`;
  });

  const flowers = [[160,100,1],[108,130,.82],[212,143,.82]];
  flowers.forEach((f, i) => {
    const x = f[0], y = f[1], scale = f[2];
    const petalR = 5 + bloom * 5;
    const budR = 5.5 * scale;
    const cy = y - bloom * 4;
    if (bloom > 0.001) {
      s += `<g transform="translate(${x} ${cy}) scale(${scale})" opacity="${bloom}">
<ellipse cx="0" cy="-7" rx="${petalR * .62}" ry="${petalR}" fill="${flower}"/>
<ellipse cx="7" cy="-2" rx="${petalR}" ry="${petalR * .62}" fill="${hexMix(flower, "#ff9e77", .35)}" transform="rotate(55 7 -2)"/>
<ellipse cx="4" cy="6" rx="${petalR * .62}" ry="${petalR}" fill="${flower}" transform="rotate(120 4 6)"/>
<ellipse cx="-5" cy="5" rx="${petalR}" ry="${petalR * .62}" fill="${hexMix(flower, "#ff9e77", .25)}" transform="rotate(165 -5 5)"/>
<ellipse cx="-7" cy="-2" rx="${petalR * .62}" ry="${petalR}" fill="${flower}" transform="rotate(220 -7 -2)"/>
<circle r="${2.3 + bloom}" fill="#ffd34f"/></g>`;
    }
    if (bud > 0 && bloom < 0.999) {
      const op = bud * (1 - bloom);
      s += `<path d="M${x} ${y + 5} Q${x - budR} ${y + 1} ${x - budR * .72} ${y - 4} Q${x} ${y - budR * 1.8} ${x + budR * .72} ${y - 4} Q${x + budR} ${y + 1} ${x} ${y + 5}Z" fill="${flower}" opacity="${op}"/>`;
      s += `<ellipse cx="${x - 1.2}" cy="${y - 3}" rx="1.5" ry="2.3" fill="#ff91c7" opacity="${op}"/>`;
    }
  });

  s += `</g></svg>`;
  return s;
}
