function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const lerp = (a, b, t) => a + (b - a) * t;
  const night = Math.max(0, (v - 0.55) / 0.45);
  const day = Math.max(0, (0.45 - v) / 0.45);
  const flame = 0.16 + 0.84 * u;
  const pulse = 0.94 + 0.06 * Math.sin(u * 19 + v * 7);
  const skyTop = v < 0.5 ? (day ? "#70bfe0" : "#ed7860") : "#171d39";
  const skyLow = v < 0.5 ? (day ? "#f5d17a" : "#ffc45e") : "#a85a36";
  const tree = night ? "#172b29" : "#244c3c";
  const treeLight = night ? "#294038" : "#346347";
  const ground = night ? "#564b2b" : "#92843e";
  const esc = x => Number(x).toFixed(2);
  const flamePath = (scale, color, opacity) =>
    `<path d="M160 234 C${esc(160-23*scale)} 222 ${esc(137-25*scale)} 204 ${esc(151-9*scale)} 185 C${esc(158-3*scale)} 175 157 162 154 149 C${esc(177+5*scale)} 162 ${esc(183+7*scale)} 178 ${esc(177+8*scale)} 191 C${esc(195+8*scale)} 179 ${esc(195+14*scale)} 164 ${esc(192+14*scale)} 153 C${esc(218+13*scale)} 174 ${esc(214+18*scale)} 203 ${esc(194+15*scale)} 221 C${esc(183+7*scale)} 231 174 234 160 234Z" fill="${color}" opacity="${opacity}"/>`;
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/><defs><clipPath id="c"><circle cx="160" cy="160" r="142"/></clipPath><linearGradient id="sky" x2="0" y2="1"><stop stop-color="${skyTop}"/><stop offset="1" stop-color="${skyLow}"/></linearGradient><radialGradient id="glow"><stop stop-color="#ffc950" stop-opacity=".75"/><stop offset="1" stop-color="#ffc950" stop-opacity="0"/></radialGradient></defs><g clip-path="url(#c)"><rect x="18" y="18" width="284" height="284" fill="url(#sky)"/>`;
  if (day) s += `<circle cx="244" cy="64" r="20" fill="#fff3a0" opacity="${esc(day*.75)}"/>`;
  if (night) {
    [[61,54,1],[112,40,1.3],[218,52,1],[263,83,1.1],[86,92,0.8],[240,112,0.8],[190,38,0.7]].forEach(([x,y,r]) => {
      s += `<circle cx="${x}" cy="${y}" r="${r}" fill="#fff1bd" opacity="${esc(night*.9)}"/>`;
    });
  }
  s += `<path d="M18 196 Q58 177 95 193 Q128 174 160 192 Q199 174 228 192 Q266 174 302 194 L302 302H18Z" fill="${ground}"/><ellipse cx="160" cy="236" rx="130" ry="58" fill="url(#glow)" opacity="${esc(night*.8)}"/>`;
  const trees = [
    [31,202,1.12],[56,196,.82],[79,194,.68],[244,194,.72],[265,196,.94],[291,202,1.12]
  ];
  trees.forEach(([x,y,k], i) => {
    const h = 82*k, w = 30*k;
    s += `<path d="M${x} ${y} L${x-w/2} ${y-h*.45} L${x-w*.25} ${y-h*.42} L${x-w*.56} ${y-h*.72} L${x-w*.25} ${y-h*.68} L${x} ${y-h} L${x+w*.25} ${y-h*.68} L${x+w*.56} ${y-h*.72} L${x+w*.25} ${y-h*.42} L${x+w/2} ${y-h*.45} L${x} ${y}Z" fill="${i%2?treeLight:tree}"/>`;
  });
  s += `<path d="M36 217 Q75 202 111 215 M211 215 Q250 202 284 218" fill="none" stroke="#b4a04b" stroke-width="3" opacity=".65"/>`;
  for (let i=0;i<9;i++) {
    const x=55+i*27, y=218+(i%3)*15;
    s += `<path d="M${x} ${y} q-4 -9 -7 -11 M${x} ${y} q3 -8 7 -10" fill="none" stroke="#6b7934" stroke-width="2" opacity=".75"/>`;
  }
  s += `<ellipse cx="160" cy="240" rx="86" ry="31" fill="#c99b43"/><ellipse cx="160" cy="238" rx="75" ry="26" fill="#e4b75d"/><ellipse cx="160" cy="237" rx="63" ry="20" fill="#704b2e"/>`;
  s += `<g stroke="#64513e" stroke-width="5" stroke-linecap="round"><path d="M128 239 L190 220"/><path d="M129 220 L192 241"/></g><g stroke="#b77b42" stroke-width="2" stroke-linecap="round"><path d="M135 235 L184 222"/><path d="M136 224 L185 238"/></g>`;
  const stones = [[93,236,11],[105,249,11],[124,256,10],[146,260,10],[169,260,10],[191,255,10],[211,246,11],[226,234,10],[217,222,9],[199,215,9],[120,216,9],[103,224,9]];
  stones.forEach(([x,y,r],i) => s += `<ellipse cx="${x}" cy="${y}" rx="${r}" ry="${r*.78}" fill="${["#7a8581","#979990","#727c79","#a3a398"][i%4]}" stroke="#6b6b56" stroke-width="2"/>`);
  const height = lerp(8, 91, u) * pulse;
  if (u < .16) {
    s += `<ellipse cx="160" cy="226" rx="26" ry="8" fill="#f08b27" opacity=".5"/><path d="M151 222 Q145 210 154 201 Q160 195 156 187 M167 222 Q177 211 169 202 Q165 195 172 189" fill="none" stroke="#9e9b86" stroke-width="2" opacity="${esc(.25+u)}"/>`;
    s += `<circle cx="151" cy="222" r="4" fill="#ff9d32"/><circle cx="164" cy="219" r="5" fill="#ffd45a"/>`;
  } else {
    const sc = height / 75;
    s += flamePath(sc, "#df542b", ".96") + flamePath(sc*.78, "#ff9a2f", ".98") + flamePath(sc*.47, "#ffd34f", ".98");
  }
  for (let i=0;i<Math.round(u*7);i++) {
    const x=142+(i*17%38), y=177-i*9;
    s += `<circle cx="${x}" cy="${y}" r="${1.3+(i%2)}" fill="#ffd55b" opacity="${esc(.45+.5*u)}"/>`;
  }
  s += `</g></svg>`;
  return s;
}
