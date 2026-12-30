function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const blend = (a, b, t) => {
    const A = a.match(/\w\w/g).map(x => parseInt(x, 16));
    const B = b.match(/\w\w/g).map(x => parseInt(x, 16));
    return "#" + A.map((x, i) => Math.round(mix(x, B[i], t)).toString(16).padStart(2, "0")).join("");
  };
  const night = smooth(0.62, 1, u);
  const day = 1 - smooth(0.32, 0.62, u);
  const sunset = Math.max(0, 1 - Math.abs(u - 0.5) / 0.32);
  const autumn = 1 - Math.abs(v - 0.5) * 2;
  const winter = smooth(0.65, 1, v);
  const summer = 1 - smooth(0.12, 0.42, v);
  const skyTop = blend(blend("#70c9ec", "#ef7663", sunset), "#142849", night);
  const skyMid = blend(blend("#f8d477", "#f6a35c", sunset), "#263c69", night);
  const hill = blend(blend("#78ae58", "#d89b37", autumn), "#edf2f3", winter);
  const hill2 = blend(blend("#9bc96a", "#e7ad45", autumn), "#dce8ef", winter);
  const roof = blend("#a93624", "#eaf0f2", winter);
  const foliage = blend(blend("#62a94c", "#cb4f30", autumn), "#dce8e7", winter);
  const windowGlow = 0.12 + night * 0.88;
  const sunX = mix(218, 160, u);
  const sunY = mix(84, 139, u);
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
  <rect width="320" height="320" fill="#ffffff"/>
  <defs><clipPath id="badge"><circle cx="160" cy="160" r="140"/></clipPath>
  <linearGradient id="sky" x2="0" y2="1"><stop stop-color="${skyTop}"/><stop offset="1" stop-color="${skyMid}"/></linearGradient>
  <linearGradient id="ground" x2="0" y2="1"><stop stop-color="${hill2}"/><stop offset="1" stop-color="${hill}"/></linearGradient>
  <radialGradient id="glow"><stop stop-color="#ffe77a" stop-opacity=".95"/><stop offset="1" stop-color="#ffc34b" stop-opacity="0"/></radialGradient></defs>
  <g clip-path="url(#badge)">
  <rect x="20" y="20" width="280" height="280" fill="url(#sky)"/>`;
  if (u < 0.72) {
    s += `<circle cx="${sunX}" cy="${sunY}" r="${mix(25, 34, day)}" fill="${blend("#fff3a0", "#ffd765", sunset)}" opacity="${1 - night}"/>`;
  } else {
    s += `<path d="M223 72a25 25 0 1 0 25 34 30 30 0 0 1-25-34" fill="#f6e7b1"/>`;
  }
  if (sunset > 0.2 && night < 0.85) {
    s += `<path d="M38 91q12-19 27-7 10-14 22 2 15-7 24 8h-73zm145 0q12-18 26-7 11-13 23 1 14-8 24 6h-73z" fill="#ffd49b" opacity=".9"/>`;
  }
  if (night > 0.2) {
    [[55,62],[94,46],[142,76],[190,51],[267,62],[245,116],[75,119],[205,91]].forEach((p, i) => {
      s += `<circle cx="${p[0]}" cy="${p[1]}" r="${i % 3 === 0 ? 1.8 : 1.2}" fill="#fff5cf" opacity="${night}"/>`;
    });
  }
  s += `<path d="M20 189 Q72 164 116 190 T210 187 T300 181 V300 H20Z" fill="url(#ground)"/>
  <path d="M20 221 Q82 193 134 218 T236 214 T300 205 V300 H20Z" fill="${hill}" opacity=".92"/>`;
  if (night > 0.15) {
    s += `<ellipse cx="160" cy="207" rx="83" ry="33" fill="#101d35" opacity="${night * .18}"/>`;
  }
  const treeY = 163;
  s += `<path d="M62 226 Q67 195 64 160 M64 192L48 176 M64 183L78 166 M64 203L48 194" fill="none" stroke="#70452b" stroke-width="5" stroke-linecap="round"/>
  <g fill="${foliage}" stroke="#bd612d" stroke-width="1.5" opacity="${1 - winter * .12}">
  <circle cx="48" cy="166" r="17"/><circle cx="63" cy="148" r="19"/><circle cx="78" cy="166" r="17"/><circle cx="53" cy="183" r="17"/><circle cx="74" cy="184" r="16"/></g>
  <path d="M253 225 Q259 195 256 167 M256 193L241 179 M256 187L270 171" fill="none" stroke="#70452b" stroke-width="4" stroke-linecap="round"/>
  <g fill="${blend(foliage, "#c84e40", 0.25)}"><circle cx="242" cy="171" r="13"/><circle cx="258" cy="157" r="16"/><circle cx="272" cy="173" r="13"/><circle cx="255" cy="181" r="15"/></g>
  <path d="M79 180 L112 135 L195 135 L235 177 L230 232 L82 232Z" fill="#c8754e"/>
  <path d="M84 178 L116 132 L194 132 L230 174 L224 180 L191 143 L118 143 L91 181Z" fill="${roof}"/>
  <path d="M116 132 L194 132 L230 174 L145 174Z" fill="${roof}"/>
  <path d="M145 174 L230 174 L224 181 L145 181Z" fill="${blend("#873321", "#cbd9df", winter)}"/>
  <rect x="132" y="120" width="20" height="8" fill="#8e3c2d"/><rect x="137" y="128" width="10" height="18" fill="${blend("#b75a3d", "#eef2f2", winter)}"/>`;
  if (u > 0.28 && u < 0.8) {
    const a = (u - 0.28) / 0.52;
    s += `<path d="M142 118 C${134 + a * 5} 108 ${151 - a * 6} 99 144 88 S${158 - a * 5} 73 149 63" fill="none" stroke="#fff0db" stroke-width="5" stroke-linecap="round" opacity=".75"/>`;
  }
  s += `<path d="M169 191h20v41h-20z" fill="#874632"/><circle cx="185" cy="212" r="1.8" fill="#f2c777"/>
  <g fill="#ffd66a" stroke="#82472f" stroke-width="2">
  <rect x="99" y="191" width="17" height="23" opacity="${windowGlow}"/><rect x="124" y="191" width="17" height="23" opacity="${windowGlow}"/><rect x="201" y="192" width="18" height="23" opacity="${windowGlow}"/></g>
  <g stroke="#8b4c33" stroke-width="2"><path d="M107.5 191v23m-8.5-11h17M132.5 191v23m-8.5-11h17M210 192v23m-9-11h18"/></g>`;
  if (night > 0.5) {
    s += `<ellipse cx="160" cy="202" rx="70" ry="42" fill="url(#glow)" opacity="${night * .42}"/>`;
  }
  s += `<path d="M46 235 Q80 221 105 236 Q130 229 154 244 Q181 231 206 245 Q235 231 276 243" fill="none" stroke="${winter ? "#ffffff" : hill2}" stroke-width="${mix(2, 7, winter)}" opacity=".85"/>`;
  if (winter > 0.25) {
    s += `<path d="M85 179L116 139 191 139 223 174 208 172 190 149 119 149 99 178Z" fill="#f8fbfc" opacity="${winter}"/>
    <path d="M20 218Q74 193 130 219T236 214T300 205V300H20Z" fill="#f8fbfc" opacity="${winter * .72}"/>`;
  }
  s += `</g></svg>`;
  return s;
}
