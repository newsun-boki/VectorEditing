function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const night = smooth(0.55, 1, u);
  const day = 1 - smooth(0, 0.48, u);
  const dusk = Math.max(0, 1 - day - night);
  const storm = smooth(0.42, 1, v);
  const choppy = smooth(0.08, 0.8, v);
  const calm = 1 - choppy;
  const f = n => Number(n).toFixed(2);
  const circle = '<circle cx="160" cy="160" r="141"';
  const path = (d, fill, opacity = 1, extra = '') =>
    `<path d="${d}" fill="${fill}" opacity="${f(opacity)}" ${extra}/>`;
  const skyTop = `rgb(${Math.round(mix(119, 9, night))},${Math.round(mix(126, 17, night))},${Math.round(mix(160, 48, night))})`;
  const skyBottom = `rgb(${Math.round(mix(255, 37, night))},${Math.round(mix(151, 52, night))},${Math.round(mix(104, 91, night))})`;
  const waveY = 218 - 4 * calm + 3 * storm;
  let s = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">';
  s += '<rect width="320" height="320" fill="#ffffff"/>';
  s += `<defs>
    <clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath>
    <linearGradient id="sky" x2="0" y2="1"><stop stop-color="${skyTop}"/><stop offset="1" stop-color="${skyBottom}"/></linearGradient>
    <linearGradient id="sea" x2="0" y2="1"><stop stop-color="#5e638e"/><stop offset="1" stop-color="#292e60"/></linearGradient>
    <radialGradient id="glow"><stop stop-color="#ffe4a0" stop-opacity=".95"/><stop offset="1" stop-color="#ffbc65" stop-opacity="0"/></radialGradient>
    <linearGradient id="beam"><stop stop-color="#ffe6a2" stop-opacity=".8"/><stop offset="1" stop-color="#ffe6a2" stop-opacity="0"/></linearGradient>
  </defs><g clip-path="url(#med)">`;
  s += '<rect x="19" y="19" width="282" height="282" fill="url(#sky)"/>';
  s += `<circle cx="207" cy="119" r="${f(44 + 18 * dusk)}" fill="#ffd680" opacity="${f(.12 + .25 * dusk + .1 * day)}"/>`;
  if (night > 0.05) {
    for (const [x, y, r] of [[53,48,1.3],[92,37,1],[224,54,1.2],[265,78,1],[190,83,1.1],[77,101,1],[245,113,1]]) {
      s += `<circle cx="${x}" cy="${y}" r="${r}" fill="#fff5ce" opacity="${f(night * .9)}"/>`;
    }
  }
  const cloud = (x, y, w, h, color, op) =>
    `<path d="M${x} ${y+h} Q${x-5} ${y+h*.55} ${x+w*.12} ${y+h*.55} Q${x+w*.23} ${y} ${x+w*.43} ${y+h*.47} Q${x+w*.63} ${y+h*.13} ${x+w*.76} ${y+h*.5} Q${x+w} ${y+h*.35} ${x+w} ${y+h}Z" fill="${color}" opacity="${f(op)}"/>`;
  const cloudOpacity = .75 - .44 * night;
  s += cloud(21, 42, 137, 27, night ? '#303454' : '#77718e', cloudOpacity);
  s += cloud(188, 98, 115, 35, night ? '#313452' : '#77718e', cloudOpacity);
  s += cloud(19, 130, 143, 33, night ? '#333650' : '#88819a', .72);
  s += cloud(188, 157, 111, 27, night ? '#353750' : '#9a8190', .68);
  s += path(`M19 ${f(waveY)} Q83 ${f(waveY-4)} 132 ${f(waveY)} Q205 ${f(waveY+3)} 301 ${f(waveY-1)} L301 301 L19 301Z`, '#f49a69', .38 * (1-night));
  if (night > .1) {
    const angle = -28 + 56 * ((u * 2) % 1);
    s += `<g transform="rotate(${f(angle)} 100 97)"><path d="M99 97 L298 44 L298 150Z" fill="url(#beam)" opacity="${f(.18 + .55*night)}"/></g>`;
    s += `<circle cx="100" cy="97" r="28" fill="url(#glow)" opacity="${f(night)}"/>`;
  }
  s += path(`M19 ${f(waveY)} Q72 ${f(waveY-5)} 121 ${f(waveY)} Q183 ${f(waveY+4)} 240 ${f(waveY-1)} Q275 ${f(waveY-4)} 301 ${f(waveY)} L301 301 L19 301Z`, 'url(#sea)');
  s += `<path d="M20 225 Q47 ${f(218-5*storm)} 75 228 L91 246 L117 242 L139 263 L163 256 L184 278 L208 272 L230 287 L260 276 L301 285 L301 301 L20 301Z" fill="#343557"/>`;
  s += `<path d="M19 239 Q37 227 54 240 L67 252 L82 249 L94 263 L104 263 L114 276 L98 285 L79 276 L61 280 L44 266 L26 263Z" fill="#4a4964"/>`;
  const wavePath = (y, a, b, op) => `<path d="M19 ${f(y)} Q42 ${f(y-a)} 64 ${f(y)} T109 ${f(y)} T154 ${f(y)} T199 ${f(y)} T244 ${f(y)} T301 ${f(y)}" fill="none" stroke="${b}" stroke-width="${f(2+5*storm)}" stroke-linecap="round" opacity="${f(op)}"/>`;
  s += wavePath(234, 5 + 8*choppy, '#b9c0db', .8);
  s += wavePath(253, 8 + 12*choppy, '#ddd9e5', .9);
  s += wavePath(275, 7 + 13*storm, '#aeb9d8', .85);
  s += wavePath(291, 5 + 9*storm, '#777fae', .8);
  for (let i = 0; i < 5; i++) {
    const x = 60 + i * 32;
    const y = 242 + (i % 2) * 20;
    s += `<path d="M${x} ${y} q8 ${f(-4-8*storm)} 16 0 q-6 ${f(2+5*storm)} -11 3Z" fill="#f5f3f1" opacity="${f(.35+.55*storm)}"/>`;
  }
  const tower = '<path d="M82 201 L86 120 Q100 114 114 120 L119 201Z" fill="#eee0cb"/><path d="M86 145 L115 145 L113 158 L85 158Z" fill="#b44b42"/><path d="M84 184 L117 184 L119 201 L82 201Z" fill="#b44b42"/><path d="M86 120 L114 120 L117 128 L85 128Z" fill="#f5eadb"/>';
  s += tower;
  s += '<rect x="91" y="132" width="6" height="10" fill="#514451"/><rect x="104" y="132" width="6" height="10" fill="#514451"/><rect x="92" y="166" width="7" height="11" fill="#554454"/><rect x="105" y="166" width="7" height="11" fill="#554454"/>';
  s += '<path d="M82 119 L86 92 L114 92 L118 119Z" fill="#d7b785"/><rect x="86" y="83" width="28" height="12" fill="#6d4d4b"/><path d="M84 84 L100 73 L116 84Z" fill="#8b5146"/><path d="M97 73 L100 65 L103 73Z" fill="#59424a"/>';
  s += `<rect x="89" y="88" width="22" height="29" rx="2" fill="${night ? '#f8d98c' : '#f3ce81'}" opacity="${f(.48 + .5*night)}"/><path d="M87 94 L113 94 M87 107 L113 107 M94 84 L94 118 M106 84 L106 118" stroke="#5b4748" stroke-width="2"/>`;
  s += '<rect x="84" y="81" width="34" height="4" fill="#59444a"/><rect x="82" y="117" width="36" height="4" fill="#59444a"/>';
  s += `<circle cx="100" cy="98" r="4" fill="#fff2bd" opacity="${f(.5+.5*night)}"/>`;
  if (storm > .72) {
    s += '<path d="M242 45 L229 76 L239 75 L225 108 L252 70 L240 72 L252 45Z" fill="#fff6be" opacity=".95"/>';
  }
  if (storm > .35) {
    for (let i = 0; i < 7; i++) {
      const x = 40 + i * 34;
      s += `<path d="M${x} 73 l-8 20" stroke="#cbd4e7" stroke-width="1.2" opacity="${f(storm*.45)}"/>`;
    }
  }
  s += '</g></svg>';
  return s;
}
