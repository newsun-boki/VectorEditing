function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = t => t * t * (3 - 2 * t);
  const growth = smooth(u);
  const season = Math.max(0, Math.min(1, (v - 0.5) * 2));
  const spring = Math.max(0, Math.min(1, (0.5 - v) * 2));
  const winter = smooth(season);
  const bloom = smooth(spring);

  const scale = lerp(0.58, 1.13, growth);
  const green = winter > 0 ? "#8d9c8b" : (bloom > 0 ? "#d98baa" : "#42974f");
  const leafDark = winter > 0 ? "#77877a" : (bloom > 0 ? "#bd6f91" : "#27814a");
  const leafLight = winter > 0 ? "#c2c9bd" : (bloom > 0 ? "#f2b9cc" : "#79c64b");
  const trunk = "#805137";
  const snow = "#f7fbff";
  const s = `translate(160 0) scale(${scale}) translate(-160 0)`;

  let out = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/>`;

  out += `<defs>
    <linearGradient id="pot" x2="0" y2="1"><stop stop-color="#e66b3e"/><stop offset="1" stop-color="#b84127"/></linearGradient>
    <linearGradient id="wood" x2="1" y2="0"><stop stop-color="#6d432d"/><stop offset=".48" stop-color="#a8734e"/><stop offset="1" stop-color="#70462f"/></linearGradient>
  </defs>`;

  out += `<g transform="${s}">
    <path d="M124 239 C130 222 141 215 148 202 C157 188 151 177 139 169 C127 161 114 159 100 153 C91 149 86 143 83 136 C94 147 108 146 121 151 C135 156 145 164 153 170 C148 155 153 144 160 133 C168 120 169 107 161 94 C173 105 177 117 172 130 C168 142 160 153 161 166 C174 158 181 147 190 136 C198 126 210 119 222 117 C211 125 205 135 198 144 C188 157 179 166 164 175 C179 174 190 165 201 161 C214 156 227 159 236 166 C222 162 211 164 201 170 C188 178 178 187 163 190 C169 202 177 213 188 222 L195 239 Z" fill="url(#wood)" stroke="#70452d" stroke-width="2"/>
    <path d="M153 236 C160 218 164 198 159 180 M150 221 C143 210 137 199 141 186 M164 184 C176 178 184 171 189 160 M167 193 C181 190 190 184 197 176 M157 169 C164 155 168 142 165 129" fill="none" stroke="#c18b63" stroke-width="3" stroke-linecap="round" opacity=".75"/>
  </g>`;

  const pads = [
    [98,151,28,17],[124,145,25,18],[83,158,24,14],[224,166,25,16],
    [202,158,24,17],[186,164,20,14],[159,101,29,22],[185,112,27,20],
    [215,128,27,19],[130,119,27,18],[104,126,25,16],[237,146,22,14]
  ];
  const small = growth < 0.55;
  const factor = small ? 0.58 + growth * 0.55 : 1;
  out += `<g transform="${s}">`;
  pads.forEach((p, i) => {
    const x = 160 + (p[0] - 160) * factor;
    const y = 150 + (p[1] - 150) * factor;
    const rx = p[2] * factor, ry = p[3] * factor;
    const op = winter;
    out += `<g opacity="${1 - op}">
      <ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${green}"/>
      <circle cx="${x-rx*.42}" cy="${y-ry*.18}" r="${ry*.68}" fill="${leafLight}"/>
      <circle cx="${x+rx*.24}" cy="${y-ry*.45}" r="${ry*.66}" fill="${i%3===0 ? leafDark : leafLight}"/>
      <circle cx="${x+rx*.55}" cy="${y+ry*.02}" r="${ry*.53}" fill="${leafDark}"/>
    </g>`;
  });
  out += `</g>`;

  if (winter > 0.02) {
    out += `<g transform="${s}" opacity="${winter}" fill="none" stroke="#e8edf1" stroke-width="5" stroke-linecap="round">
      <path d="M98 151 Q115 149 132 157 M184 163 Q203 153 223 163 M139 125 Q151 125 161 132 M177 112 Q194 108 211 123 M160 99 Q170 103 183 110"/>
    </g>`;
  }

  if (bloom > 0.05) {
    const petals = [[91,151],[108,145],[124,151],[191,161],[211,159],[230,166],[139,119],[155,105],[180,108],[204,126],[222,140]];
    petals.forEach((p, i) => {
      const x = 160 + (p[0] - 160) * factor, y = 150 + (p[1] - 150) * factor;
      out += `<g opacity="${bloom*.85}" fill="#f3b6ca"><circle cx="${x-4}" cy="${y}" r="4"/><circle cx="${x+4}" cy="${y}" r="4"/><circle cx="${x}" cy="${y-4}" r="4"/><circle cx="${x}" cy="${y+4}" r="4"/><circle cx="${x}" cy="${y}" r="2" fill="#f8d77c"/></g>`;
    });
  }

  if (winter > 0.15) {
    [[112,149],[201,160],[149,122],[189,112],[218,134]].forEach(p => {
      const x = 160 + (p[0] - 160) * factor, y = 150 + (p[1] - 150) * factor;
      out += `<ellipse cx="${x}" cy="${y}" rx="8" ry="3.5" fill="${snow}" opacity="${winter*.95}"/>`;
    });
  }

  out += `<path d="M82 235 L238 235 L229 286 Q228 292 221 292 L99 292 Q92 292 91 286 Z" fill="url(#pot)" stroke="#9b3e27" stroke-width="2"/>
    <path d="M69 239 Q69 233 76 232 L244 232 Q251 233 251 239 L247 252 Q246 256 240 256 L80 256 Q74 256 73 252 Z" fill="#d75a34" stroke="#a64028" stroke-width="2"/>
    <path d="M84 238 L236 238 L230 246 L90 246 Z" fill="#713e2b"/>
    <path d="M101 259 Q160 265 219 259 L216 281 Q160 289 104 281 Z" fill="#d85b35" opacity=".75"/>
    <path d="M92 286 L119 286 L116 296 L98 296 Q91 296 92 286 M201 286 L228 286 L227 293 Q226 298 219 298 L205 298 Z" fill="#a9412a"/>
    <path d="M77 241 L90 237 M230 237 L243 241" stroke="#f28a5a" stroke-width="2" opacity=".8"/>
    </svg>`;
  return out;
}
