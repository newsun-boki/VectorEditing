function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const lerp = (a, b, t) => mix(a, b, t);
  const autumn = Math.max(0, 1 - Math.abs(u - 0.5) * 2);
  const summer = Math.max(0, 1 - u * 2);
  const winter = Math.max(0, (u - 0.5) * 2);
  const night = Math.max(0, (v - 0.5) * 2);
  const day = Math.max(0, 1 - v * 2);
  const sunset = 1 - day - night;
  const esc = (s) => s;
  const skyTop = night ? "#1B2A4A" : day ? "#EAF6FF" : "#FDE6C4";
  const skyBottom = night ? "#263A60" : day ? "#D9EEFA" : "#F9A86A";
  const ground = night ? "#E2EDF8" : day ? "#B9D69A" : "#B96F43";
  const groundTop = night ? "#F4F8FD" : day ? "#D8E5B4" : "#F9A86A";
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/><defs><clipPath id="med"><circle cx="160" cy="160" r="142"/></clipPath><linearGradient id="sky" x2="0" y2="1"><stop stop-color="${skyTop}"/><stop offset="1" stop-color="${skyBottom}"/></linearGradient></defs><circle cx="160" cy="160" r="142" fill="url(#sky)"/><g clip-path="url(#med)">`;
  if (day > 0.2) s += `<path d="M18 111 Q52 99 82 110 Q105 98 131 111 Q160 98 187 111 Q213 98 244 111 Q274 99 302 111 L302 126 L18 126Z" fill="#fff" opacity="${0.38 * day}"/>`;
  if (sunset > 0.05) s += `<circle cx="236" cy="126" r="23" fill="#FFF1B5" opacity="${sunset}"/>`;
  if (night > 0.05) {
    s += `<path d="M232 62a20 20 0 1 0 20 24 17 17 0 0 1-20-24Z" fill="#F7EAC2" opacity="${night}"/>`;
    [[55,62],[94,91],[128,48],[190,58],[271,102],[280,48],[75,145],[246,154],[204,39],[112,132]].forEach(([x,y],i)=>s+=`<circle cx="${x}" cy="${y}" r="${i%3===0?1.8:1.2}" fill="#FFF4D4" opacity="${night}"/>`);
  }
  s += `<path d="M0 183 Q78 165 160 170 Q242 165 320 183 L320 320 L0 320Z" fill="${groundTop}"/><path d="M0 242 Q78 230 160 236 Q242 230 320 242 L320 320 L0 320Z" fill="${ground}"/>`;
  s += `<path d="M145 251 Q145 216 143 190 Q133 176 111 159 L91 137 L98 131 Q121 151 143 165 Q136 147 125 131 L108 105 L114 100 Q134 117 148 139 Q145 117 142 96 L148 93 Q157 116 159 139 Q166 116 174 92 L181 95 Q177 120 171 143 Q187 120 206 106 L211 112 Q192 132 178 153 Q195 139 214 136 L218 142 Q198 154 178 169 Q174 205 175 251Z" fill="#6E473B"/><path d="M151 247 Q151 210 150 180 Q154 151 160 131 Q162 161 162 184 Q169 158 174 145 L178 148 Q169 179 169 207 L170 247Z" fill="#805547" opacity=".55"/>`;
  const leaves = [[84,116,12],[95,99,11],[110,88,10],[119,76,9],[139,66,9],[160,65,10],[179,67,10],[193,76,10],[204,100,10],[220,109,11],[231,124,12],[229,144,10],[211,151,9],[91,132,7],[131,82,7],[174,87,7],[219,104,7],[187,95,8]];
  const foliageAlpha = Math.min(1, summer + autumn);
  leaves.forEach(([x,y,r],i)=>{
    const color = summer > 0 ? (i%3===0?"#9AD13E":i%2?"#78B729":"#5A9620") : (i%3===0?"#F2C94C":i%2?"#E5A024":"#D97706");
    const op = summer > 0 ? summer : autumn * (i < 14 ? 0.95 : 0.45);
    s += `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" opacity="${op}"/>`;
  });
  const fallCount = Math.round(autumn * 12 + winter * 13);
  const fallen = [[104,251],[126,263],[146,252],[185,258],[204,264],[222,253],[116,265],[137,267],[195,250],[215,260],[155,261],[178,266],[95,260],[232,266]];
  for(let i=0;i<fallCount;i++){
    const [x,y]=fallen[i];
    const c = winter > 0.5 ? "#9B5438" : "#E5A024";
    s += `<path d="M${x-8} ${y}q8-8 16 0q-8 8-16 0" fill="${c}" opacity="${winter > 0.5 ? winter : autumn}"/>`;
  }
  if (autumn > 0.25) {
    [[126,219],[207,218],[184,256]].forEach(([x,y],i)=>s+=`<path d="M${x-8} ${y}q8-7 16 0q-8 7-16 0" fill="#F2C94C" opacity="${autumn*(i===2?.55:1)}"/>`);
  }
  if (night > 0.15) {
    [[68,104],[103,151],[155,74],[199,120],[251,133],[122,176],[221,188],[86,204]].forEach(([x,y],i)=>s+=`<path d="M${x} ${y-3}l2 3-2 3-2-3Z" fill="#fff" opacity="${night*(0.35+(i%3)*.2)}"/>`);
    s += `<path d="M18 242 Q80 230 160 236 Q240 230 302 242 L302 257 Q235 248 160 251 Q80 246 18 258Z" fill="#E2EDF8" opacity="${night*.8}"/>`;
  }
  s += `</g><circle cx="160" cy="160" r="142" fill="none" stroke="#fff" stroke-width="2"/></svg>`;
  return esc(s);
}
