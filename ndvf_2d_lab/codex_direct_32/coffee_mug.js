function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const fmt = n => Number(n).toFixed(2);
  const level = mix(244, 164, u);
  const iced = 1 - smooth(0.12, 0.48, v);
  const hot = smooth(0.52, 0.9, v);
  const latte = Math.max(0, 1 - iced - hot);
  const coffee = iced ? "#a65d28" : hot ? "#422418" : "#985526";
  const foamOpacity = latte;
  const steamOpacity = hot;
  const iceOpacity = iced;
  const liquidPath = `M80 ${fmt(level)} Q145 ${fmt(level + 14)} 210 ${fmt(level)} L207 266 Q145 290 83 267 Z`;
  const foamPath = `M80 ${fmt(level)} Q145 ${fmt(level + 14)} 210 ${fmt(level)} L210 ${fmt(level + 8)} Q145 ${fmt(level + 22)} 80 ${fmt(level + 8)} Z`;
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
<rect width="320" height="320" fill="#ffffff"/>
<defs>
<linearGradient id="glass" x1="0" x2="1"><stop stop-color="#b8d0d8" stop-opacity=".7"/><stop offset=".2" stop-color="#e9f3f5" stop-opacity=".35"/><stop offset=".8" stop-color="#d5e6eb" stop-opacity=".25"/><stop offset="1" stop-color="#b5cdd5" stop-opacity=".8"/></linearGradient>
<linearGradient id="drink" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${coffee}"/><stop offset="1" stop-color="${v < .5 ? "#82431f" : v > .7 ? "#29160f" : "#75401f"}"/></linearGradient>
<clipPath id="inside"><path d="M79 126 Q145 139 211 126 L207 270 Q145 294 83 270 Z"/></clipPath>
</defs>
<!-- handle -->
<path d="M211 151 C252 143 266 162 266 193 C266 224 250 246 211 246" fill="none" stroke="#c8dce2" stroke-width="19" stroke-linecap="round"/>
<path d="M212 153 C245 150 256 167 256 193 C256 216 245 233 212 239" fill="none" stroke="#edf5f6" stroke-width="8" stroke-linecap="round"/>
<!-- coffee -->
<g clip-path="url(#inside)">
<path d="${liquidPath}" fill="url(#drink)"/>
<path d="${foamPath}" fill="#f4e6c8" opacity="${fmt(foamOpacity)}"/>
<path d="M80 ${fmt(level + 10)} Q145 ${fmt(level + 24)} 210 ${fmt(level + 10)} L210 ${fmt(level + 17)} Q145 ${fmt(level + 31)} 80 ${fmt(level + 17)} Z" fill="#fff8e9" opacity="${fmt(foamOpacity * .75)}"/>
<!-- ice cubes -->
<g opacity="${fmt(iceOpacity)}" fill="#dff1f4" fill-opacity=".68" stroke="#fff" stroke-width="2">
<path d="M99 ${fmt(level - 18)} l29 -5 12 13 -3 23 -28 2 -12 -13z"/>
<path d="M151 ${fmt(level - 25)} l31 5 7 16 -10 18 -27 -5 -7 -18z"/>
<path d="M113 ${fmt(level + 18)} l22 -4 10 10 -4 16 -23 1 -9 -11z"/>
</g>
</g>
<!-- glass body -->
<path d="M72 126 Q145 112 218 126 L214 270 Q212 290 145 294 Q78 290 76 270 Z" fill="url(#glass)" stroke="#c7dbe1" stroke-width="5"/>
<path d="M81 132 Q145 120 209 132 L207 267 Q204 282 145 286 Q86 282 83 267 Z" fill="none" stroke="#f8fcfc" stroke-width="4" opacity=".9"/>
<ellipse cx="145" cy="126" rx="73" ry="14" fill="#dce9ec" stroke="#c1d5dc" stroke-width="4"/>
<ellipse cx="145" cy="126" rx="63" ry="9" fill="#f8fbfb" opacity=".8"/>
<!-- highlights -->
<path d="M83 139 Q85 189 87 266 Q91 275 103 276 L102 139 Z" fill="#fff" opacity=".48"/>
<path d="M194 138 Q201 180 198 267" fill="none" stroke="#fff" stroke-width="5" opacity=".45"/>
<path d="M95 287 Q145 300 196 287" fill="none" stroke="#e8f1f3" stroke-width="5"/>
`;
  if (foamOpacity > 0.01) {
    s += `<path d="M80 ${fmt(level)} Q145 ${fmt(level + 14)} 210 ${fmt(level)}" fill="none" stroke="#fff7e8" stroke-width="2" opacity="${fmt(foamOpacity)}"/>`;
  }
  if (iced > 0.01) {
    s += `<path d="M93 ${fmt(level + 30)} Q98 ${fmt(level + 45)} 96 ${fmt(level + 58)}" fill="none" stroke="#f0b36b" stroke-width="3" opacity="${fmt(iced * .65)}"/>`;
  }
  if (steamOpacity > 0.01) {
    s += `<g fill="none" stroke="#d9cdbb" stroke-linecap="round" opacity="${fmt(steamOpacity * .8)}">
<path d="M132 119 C122 103 145 93 136 78 C130 67 134 60 141 54" stroke-width="7"/>
<path d="M155 116 C166 101 148 91 158 77 C163 69 160 62 156 58" stroke-width="4"/>
<path d="M178 118 C186 108 175 99 182 91" stroke-width="3"/>
</g>`;
  }
  s += `</svg>`;
  return s;
}
