function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
  const hex = c => "#" + c.map(x => x.toString(16).padStart(2, "0")).join("");
  const spring = [126, 200, 242], autumn = [246, 182, 122], winter = [168, 198, 224];
  const green = [130, 196, 88], ochre = [217, 155, 66], snow = [226, 238, 248];
  const blend = (a, b, t) => mix(a, b, t);
  let sky, hill;
  if (v <= 0.5) {
    sky = hex(blend(spring, autumn, v * 2));
    hill = hex(blend(green, ochre, v * 2));
  } else {
    sky = hex(blend(autumn, winter, (v - 0.5) * 2));
    hill = hex(blend(ochre, snow, (v - 0.5) * 2));
  }
  const snowT = Math.max(0, (v - 0.68) / 0.32);
  const terracotta = "#a94f36";
  const bladeAngle = u * 85;
  const circle = `<circle cx="160" cy="160" r="141" fill="${sky}"/>`;
  let season = "";
  if (v < 0.5) {
    season = `<path d="M28 218 Q58 204 91 216 T157 211 T225 215 T294 204 L301 236 Q266 259 230 247 T159 255 T87 244 T20 235Z" fill="${hill}"/>
      <path d="M32 218 Q61 207 85 217 M223 219 Q253 230 289 216" fill="none" stroke="#d5d96a" stroke-width="4" opacity=".65"/>`;
    for (const [x, y, c] of [[59,239,"#df5434"],[105,274,"#e5be37"],[212,250,"#df5434"],[241,262,"#e5be37"],[78,254,"#e5be37"]]) {
      season += `<path d="M${x} ${y}v10" stroke="#709747" stroke-width="1.5"/><circle cx="${x}" cy="${y}" r="3.5" fill="${c}"/>`;
    }
  } else {
    season = `<path d="M28 218 Q58 204 91 216 T157 211 T225 215 T294 204 L301 236 Q266 259 230 247 T159 255 T87 244 T20 235Z" fill="${hill}"/>
      <path d="M29 218 Q58 205 86 217 T156 212 T223 216 T294 205" fill="none" stroke="${v > .68 ? "#f5f8fb" : "#edc66b"}" stroke-width="4" opacity=".8"/>
      <path d="M31 239q10-8 18 1t17 0 M96 272q9-9 18 0t17-1 M202 247q10-8 18 1" fill="none" stroke="#e87531" stroke-width="7" opacity="${Math.max(0,1-snowT)}"/>`;
    if (snowT > 0) {
      for (const [x,y,r] of [[52,226,2],[91,241,2],[250,226,2],[277,245,2],[116,287,2],[224,272,2],[70,281,1.8],[188,232,1.7]]) {
        season += `<circle cx="${x}" cy="${y}" r="${r}" fill="#fff" opacity="${snowT}"/>`;
      }
    }
  }
  const sails = `<g transform="rotate(${bladeAngle} 160 134)" fill="${terracotta}" stroke="${terracotta}" stroke-linejoin="round">
    <path d="M157 130 L159 61 L161 130Z"/><path d="M160 131 L229 133 L160 135Z"/>
    <path d="M163 134 L161 203 L159 134Z"/><path d="M160 137 L91 135 L160 133Z"/>
    <g fill="none" stroke="#e9b47f" stroke-width="1.3">
      <path d="M158 92h4 M158 108h4 M158 121h4 M196 132v4 M212 132v4 M174 132v4 M158 151h4 M158 169h4 M158 185h4 M124 132v4 M108 132v4 M145 132v4"/>
    </g>
  </g>`;
  const tower = `<path d="M140 145 Q160 132 180 145 L185 236 L135 236Z" fill="#eee8d8" stroke="${terracotta}" stroke-width="2"/>
    <path d="M140 145 Q160 132 180 145 L178 154 Q160 146 142 154Z" fill="${terracotta}"/>
    <path d="M144 161h32 M142 176h36 M140 192h40 M138 208h44 M136 224h48" stroke="${terracotta}" stroke-width="2" fill="none"/>
    <path d="M148 152v42 M160 145v55 M172 152v42" stroke="${terracotta}" stroke-width="2" fill="none"/>
    <path d="M141 143 Q160 130 179 143 L176 147 Q160 138 144 147Z" fill="${snowT ? "#f8fbff" : terracotta}"/>`;
  let flakes = "";
  if (snowT > 0) {
    for (const [x,y] of [[45,72],[85,48],[237,68],[271,104],[57,178],[261,185],[102,91],[220,112]]) {
      flakes += `<path d="M${x-2} ${y}h4 M${x} ${y-2}v4" stroke="#fff" stroke-width="1.5" opacity="${snowT}"/>`;
    }
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
    <rect width="320" height="320" fill="#ffffff"/>
    <defs><clipPath id="med"><circle cx="160" cy="160" r="141"/></clipPath></defs>
    <g clip-path="url(#med)">${circle}${flakes}${season}${tower}${sails}
      <circle cx="160" cy="134" r="7" fill="#f7d1a3" stroke="${terracotta}" stroke-width="2"/>
      <circle cx="160" cy="134" r="2.5" fill="${terracotta}"/>
    </g></svg>`;
}
