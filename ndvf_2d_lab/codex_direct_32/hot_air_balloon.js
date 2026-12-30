function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = t => t * t * (3 - 2 * t);
  const night = smooth(Math.max(0, (v - 0.58) / 0.42));
  const day = 1 - smooth(Math.min(1, v / 0.5));
  const sunset = Math.max(0, 1 - Math.abs(v - 0.5) * 2);
  const skyTop = night ? "#14284b" : day ? "#60b8f0" : "#f27462";
  const skyMid = night ? "#1d3c6a" : day ? "#60b8f0" : "#f8a264";
  const skyLow = night ? "#244b72" : day ? "#79c9eb" : "#fcd382";
  const ground = night ? "#304c4c" : day ? "#74b856" : "#718044";
  const y = mix(132, 34, smooth(u));
  const x = 160;
  const sunOpacity = Math.max(day, sunset * 0.85) * (1 - night);
  const moonOpacity = night;
  const clouds = `<g fill="#fff6e8" opacity="${(0.88 + night * 0.08).toFixed(2)}">
    <path d="M40 130c-7 0-12-5-12-11s5-11 12-11c2-7 10-11 17-8 7-5 17-1 19 7 7 0 12 5 12 12 0 6-5 11-12 11z"/>
    <path d="M222 141c-7 0-12-5-12-11s5-11 12-11c2-7 10-11 17-8 7-5 17-1 19 7 7 0 12 5 12 12 0 6-5 11-12 11z"/>
  </g>`;
  const stars = [[54,72],[88,46],[120,95],[202,48],[267,102],[76,155],[245,165],[198,111]]
    .map((p,i) => `<path d="M${p[0]} ${p[1]-3}l1.2 2.1 2.3.5-2 1.4.3 2.4-1.8-1.2-2 1.2.5-2.4-1.8-1.5 2.3-.3z" fill="#ffe28a" opacity="${(night * (0.5 + (i%3)*0.18)).toFixed(2)}"/>`).join("");
  const groundY = 242;
  const basketY = y + 110;
  const flame = u < 0.14 ? 0.22 : 1;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
  <rect width="320" height="320" fill="#ffffff"/>
  <defs>
    <clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath>
    <linearGradient id="sky" x2="0" y2="1"><stop stop-color="${skyTop}"/><stop offset=".62" stop-color="${skyMid}"/><stop offset="1" stop-color="${skyLow}"/></linearGradient>
    <radialGradient id="glow"><stop stop-color="#ffd15c" stop-opacity=".9"/><stop offset="1" stop-color="#ff9c36" stop-opacity="0"/></radialGradient>
  </defs>
  <g clip-path="url(#med)">
    <rect x="19" y="19" width="282" height="282" fill="url(#sky)"/>
    <rect x="19" y="168" width="282" height="40" fill="${night ? "#284868" : day ? "#82d1ed" : "#f8a264"}" opacity="${night ? ".42" : ".95"}"/>
    <rect x="19" y="208" width="282" height="30" fill="${night ? "#2b5260" : day ? "#8dcc65" : "#f7c879"}" opacity=".9"/>
    <circle cx="232" cy="${mix(78, 182, sunset).toFixed(1)}" r="19" fill="#ffd96a" opacity="${sunOpacity.toFixed(2)}"/>
    <path d="M242 57a18 18 0 1 0 18 24 15 15 0 0 1-18-24z" fill="#fff0b6" opacity="${moonOpacity.toFixed(2)}"/>
    ${stars}${clouds}
    <path d="M19 231 Q55 218 92 231 T166 230 T238 228 T301 231 V301 H19Z" fill="${ground}"/>
    <path d="M19 250 Q57 232 99 248 T177 246 T242 245 T301 251 V301 H19Z" fill="${night ? "#3b6256" : day ? "#5c9947" : "#82924d"}"/>
    <path d="M19 273 Q58 253 99 268 T176 267 T242 264 T301 274 V301 H19Z" fill="${night ? "#244746" : day ? "#47783f" : "#637b43"}"/>
    <ellipse cx="${x}" cy="${basketY+12}" rx="27" ry="25" fill="url(#glow)" opacity="${(night ? .9 : .48).toFixed(2)}"/>
    <path d="M${x-22} ${y+80} Q${x-22} ${y+54} ${x-16} ${y+28} Q${x-9} ${y+2} ${x} ${y} Q${x+9} ${y+2} ${x+16} ${y+28} Q${x+22} ${y+54} ${x+22} ${y+80} Q${x+16} ${y+102} ${x} ${y+105} Q${x-16} ${y+102} ${x-22} ${y+80}Z" fill="${night ? "#ffd18a" : "#f3dfbd"}"/>
    <path d="M${x-22} ${y+28} Q${x-17} ${y+4} ${x-9} ${y+2} L${x-11} ${y+29}Z M${x+9} ${y+2} Q${x+17} ${y+4} ${x+22} ${y+28} L${x+11} ${y+29}Z M${x-22} ${y+58} L${x-10} ${y+58} L${x-12} ${y+88} Q${x-17} ${y+85} ${x-22} ${y+80}Z M${x+10} ${y+58} L${x+22} ${y+58} Q${x+20} ${y+81} ${x+12} ${y+88}Z" fill="#c94849"/>
    <path d="M${x-17} ${y+89} Q${x} ${y+102} ${x+17} ${y+89} L${x+13} ${y+99} Q${x} ${y+106} ${x-13} ${y+99}Z" fill="#b84145"/>
    <path d="M${x-12} ${y+103} L${x-18} ${basketY+2} M${x+12} ${y+103} L${x+18} ${basketY+2}" stroke="#704a2d" stroke-width="2"/>
    <path d="M${x-5} ${basketY-1} Q${x-11} ${basketY-12} ${x-4} ${basketY-19} Q${x+1} ${basketY-12} ${x} ${basketY-5} Q${x+8} ${basketY-15} ${x+6} ${basketY-22} Q${x+17} ${basketY-12} ${x+10} ${basketY-1}Z" fill="#ff9e30" opacity="${flame}"/>
    <path d="M${x-15} ${basketY}h30l-3 18h-24z" fill="#98633a"/>
    <path d="M${x-10} ${basketY+4}h20l-1 9h-18z" fill="#c38a52"/>
    <path d="M${x-18} ${basketY}h36" stroke="#70472b" stroke-width="3"/>
  </g>
  </svg>`;
}
