function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = t => { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
  const open = smooth(u);
  const magic = smooth(v);
  const spell = smooth(Math.max(0, (v - 0.35) / 0.65));
  const burst = smooth(Math.max(0, (v - 0.65) / 0.35));
  const esc = x => Number(x).toFixed(2);
  const path = (d, fill, opacity = 1, extra = "") =>
    `<path d="${d}" fill="${fill}" opacity="${esc(opacity)}" ${extra}/>`;
  const diamond = (x, y, r, fill, opacity = 1) =>
    `<polygon points="${esc(x)},${esc(y-r)} ${esc(x+r)},${esc(y)} ${esc(x)},${esc(y+r)} ${esc(x-r)},${esc(y)}" fill="${fill}" opacity="${esc(opacity)}"/>`;

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
  <defs>
    <radialGradient id="aura"><stop stop-color="#34d399" stop-opacity=".34"/><stop offset="1" stop-color="#34d399" stop-opacity="0"/></radialGradient>
    <radialGradient id="violet"><stop stop-color="#c026d3" stop-opacity=".55"/><stop offset="1" stop-color="#c026d3" stop-opacity="0"/></radialGradient>
    <linearGradient id="page" x2="0" y2="1"><stop stop-color="#fff5d9"/><stop offset="1" stop-color="#e8d2a0"/></linearGradient>
  </defs>
  <rect width="320" height="320" fill="#ffffff"/>`;

  const glowOpacity = magic * (1 - burst * 0.35);
  s += `<ellipse cx="160" cy="155" rx="70" ry="92" fill="url(#aura)" opacity="${esc(glowOpacity)}"/>`;
  s += `<ellipse cx="160" cy="132" rx="58" ry="100" fill="url(#violet)" opacity="${esc(burst)}"/>`;

  const left = mix(116, 44, open), right = mix(204, 276, open);
  const top = mix(150, 184, open);
  const coverLift = 1 - open;
  if (coverLift > 0.001) {
    s += path(`M160 236 Q${esc(mix(138,116,coverLift))} ${esc(mix(205,top,coverLift))} ${esc(left)} ${esc(top)} L${esc(mix(126,110,coverLift))} 246 Q145 251 160 236Z`, "#7b3927");
    s += path(`M160 236 Q${esc(mix(182,204,coverLift))} ${esc(mix(205,top,coverLift))} ${esc(right)} ${esc(top)} L${esc(mix(210,220,coverLift))} 246 Q175 251 160 236Z`, "#8b432c");
  }

  const spread = open;
  const arch = mix(28, 5, spread);
  for (let i = 0; i < 7; i++) {
    const t = i / 6;
    const xL = mix(160, left, t), xR = mix(160, right, t);
    const yEdge = mix(236, top + arch * t, t);
    const shade = i % 2 ? "#f1dfb5" : "#fff3d4";
    s += path(`M160 236 Q${esc(mix(147, xL, .55))} ${esc(mix(214, yEdge, .75))} ${esc(xL)} ${esc(yEdge)} Q${esc(mix(142,xL,.7))} ${esc(mix(231,yEdge, .5))} 160 236Z`, shade);
    s += path(`M160 236 Q${esc(mix(173, xR, .55))} ${esc(mix(214, yEdge, .75))} ${esc(xR)} ${esc(yEdge)} Q${esc(mix(178,xR,.7))} ${esc(mix(231,yEdge, .5))} 160 236Z`, shade);
  }

  s += path(`M160 236 Q${esc(mix(116,74,open))} 222 ${esc(mix(74,44,open))} ${esc(mix(182,190,open))} Q${esc(mix(124,98,open))} 213 160 236Z`, "#7d3928");
  s += path(`M160 236 Q${esc(mix(204,246,open))} 222 ${esc(mix(246,276,open))} ${esc(mix(182,190,open))} Q${esc(mix(196,222,open))} 213 160 236Z`, "#87432d");
  s += `<path d="M160 236 Q155 240 160 252 Q165 240 160 236Z" fill="#d8a747"/>`;

  const runeOpacity = magic * (1 - burst * .55);
  const runeScale = mix(.65, 1, open);
  [[160,84,8],[132,119,6],[188,119,6]].forEach(([x,y,r],i) => {
    const yy = mix(y, y - 8 * open, open);
    s += diamond(x, yy, r * runeScale, "#34d399", runeOpacity * (i === 0 ? 1 : .8));
  });
  s += `<circle cx="160" cy="107" r="2.2" fill="#059669" opacity="${esc(runeOpacity)}"/>
  <circle cx="122" cy="139" r="1.8" fill="#34d399" opacity="${esc(runeOpacity)}"/>
  <circle cx="198" cy="139" r="1.8" fill="#34d399" opacity="${esc(runeOpacity)}"/>`;

  if (open > .55) {
    const lift = smooth((open - .55) / .45);
    [0,1].forEach(i => {
      const x = i ? 185 : 135;
      const y = mix(186, 151, lift);
      s += path(`M160 218 Q${x} ${esc(y+18)} ${x} ${esc(y)} Q${i?198:122} ${esc(y+12)} 160 218Z`, "url(#page)", lift * .9);
      s += diamond(x, y + 3, 4, "#34d399", lift * magic * .8);
    });
  }

  const star = (x,y,r,fill,op) => path(`M${x} ${esc(y-r)} Q${esc(x+1)} ${esc(y-1)} ${esc(x+r)} ${y} Q${esc(x+1)} ${esc(y+1)} ${x} ${esc(y+r)} Q${esc(x-1)} ${esc(y+1)} ${esc(x-r)} ${y} Q${esc(x-1)} ${esc(y-1)} ${x} ${esc(y-r)}Z`,fill,op);
  [[160,52,8],[128,91,5],[192,91,5],[146,126,4],[174,126,4],[160,148,5]].forEach(([x,y,r]) =>
    s += star(x,y,r,"#facc15",burst)
  );

  s += `</svg>`;
  return s;
}
