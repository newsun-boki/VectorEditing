function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const smooth = t => t * t * (3 - 2 * t);
  const mix = (a, b, t) => a + (b - a) * t;
  const c = (a, b, t) => {
    const x = a.match(/\w\w/g).map(n => parseInt(n, 16));
    const y = b.match(/\w\w/g).map(n => parseInt(n, 16));
    return "#" + x.map((n, i) => Math.round(mix(n, y[i], t)).toString(16).padStart(2, "0")).join("");
  };
  const red = { body: "#BB1A34", dark: "#7F0E22", light: "#E84A63", string: "#FCAB40" };
  const blue = { body: "#2589E8", dark: "#165CAD", light: "#8FD3FF", string: "#7DD3FC" };
  const purple = { body: "#6D28D9", dark: "#43158E", light: "#C4B5FD", string: "#F59E0B" };
  const style = v <= .5
    ? { body: c(blue.body, red.body, smooth(v * 2)), dark: c(blue.dark, red.dark, smooth(v * 2)), light: c(blue.light, red.light, smooth(v * 2)), string: c(blue.string, red.string, smooth(v * 2)) }
    : { body: c(red.body, purple.body, smooth((v - .5) * 2)), dark: c(red.dark, purple.dark, smooth((v - .5) * 2)), light: c(red.light, purple.light, smooth((v - .5) * 2)), string: c(red.string, purple.string, smooth((v - .5) * 2)) };
  const d = u < .5 ? smooth(u * 2) : 1 - smooth((u - .5) * 2);
  const sx = mix(144, 160, d);
  const left = mix(88, 134, u);
  const right = 320 - left;
  const top = mix(38, 126, u);
  const fullness = 1 - u;
  const centerTop = top + mix(0, 9, u);
  const bodyPath = u < .5
    ? `M160 207 C${mix(142, 148, u * 2)} 204 ${left + 8} 183 ${left + 9} ${mix(145, 119, u * 2)} C${left + 8} ${mix(91, 75, u * 2)} ${mix(119, 134, u * 2)} ${centerTop} 160 ${centerTop} C${mix(201, 186, u * 2)} ${centerTop} ${right - 8} ${mix(91, 75, u * 2)} ${right - 9} ${mix(145, 119, u * 2)} C${right - 8} 183 ${mix(172, 172, u * 2)} 204 160 207 Z`
    : `M160 207 C${mix(150, 145, (u - .5) * 2)} 203 ${left + 4} 191 ${left + 8} 174 C${left + 5} 158 ${left + 5} 146 ${left + 8} 138 C${left + 12} 126 143 ${centerTop} 160 ${centerTop} C177 ${centerTop} ${right - 12} 126 ${right - 8} 138 C${right - 5} 146 ${right - 5} 158 ${right - 8} 174 C${right - 4} 191 170 203 160 207 Z`;
  let out = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320"><rect width="320" height="320" fill="#ffffff"/>`;
  out += `<path d="M160 216 C161 229 180 230 187 245 C193 258 198 273 215 290" fill="none" stroke="${style.string}" stroke-width="7" stroke-linecap="round"/>`;
  out += `<path d="${bodyPath}" fill="${style.body}"/>`;
  if (u < .5) {
    out += `<path d="M${left + 17} ${top + 31} C${left + 18} ${top + 8} 144 ${top + 3} 153 ${top + 11} C146 ${top + 30} 143 55 149 76 C153 94 146 112 139 125 C${left + 11} 113 ${left + 10} 88 ${left + 17} ${top + 31}Z" fill="${style.light}" opacity=".74"/>`;
    out += `<path d="M177 ${top + 15} C196 ${top + 28} 201 55 195 82 C192 101 201 117 202 135 C205 158 193 179 180 190 C190 164 187 143 181 122 C176 100 185 75 179 ${top + 15}Z" fill="${style.dark}" opacity=".48"/>`;
  } else {
    out += `<path d="M148 137 C139 154 145 174 154 187 C161 198 153 202 149 194 C137 182 137 161 141 145Z" fill="${style.dark}" opacity=".82"/>`;
    out += `<path d="M171 131 C182 148 171 164 179 179 C186 192 175 203 167 201 C177 185 164 169 165 156 C165 145 164 137 171 131Z" fill="${style.dark}" opacity=".75"/>`;
    out += `<path d="M156 136 C164 151 157 168 163 182 C168 195 162 202 158 201 C151 187 154 170 151 158Z" fill="${style.light}" opacity=".48"/>`;
  }
  if (u >= .28 && u < .82) {
    const k = (u - .28) / .54;
    out += `<path d="M${mix(146, 139, k)} 100 C${mix(139, 140, k)} 131 ${mix(148, 146, k)} 159 156 190" fill="none" stroke="${style.dark}" stroke-width="${mix(2, 5, k)}" opacity="${mix(.35, .72, k)}"/>`;
    out += `<path d="M${mix(174, 181, k)} 99 C${mix(180, 181, k)} 132 ${mix(171, 174, k)} 160 164 191" fill="none" stroke="${style.dark}" stroke-width="${mix(2, 5, k)}" opacity="${mix(.3, .7, k)}"/>`;
    out += `<path d="M160 88 C${mix(157, 155, k)} 127 ${mix(162, 165, k)} 158 160 188" fill="none" stroke="${style.light}" stroke-width="${mix(2, 4, k)}" opacity="${mix(.2, .45, k)}"/>`;
  }
  out += `<path d="M154 207 C152 211 154 216 160 218 C166 216 168 211 166 207Z" fill="${style.dark}"/><ellipse cx="160" cy="210" rx="9" ry="4.5" fill="${style.string}"/><ellipse cx="160" cy="223" rx="7.5" ry="8" fill="${style.body}" stroke="${style.dark}" stroke-width="2"/><path d="M156 220 Q160 217 164 220" fill="none" stroke="${style.light}" stroke-width="2" opacity=".7"/>`;
  if (v < .34) {
    out += `<g fill="#BFE8FF" opacity=".85"><circle cx="111" cy="130" r="2"/><circle cx="222" cy="159" r="2.5"/><circle cx="119" cy="193" r="1.7"/></g>`;
  }
  if (v > .66) {
    out += `<g fill="#FBBF24"><path d="M145 112l2 5 5 1-4 3 1 5-4-3-4 3 1-5-4-3 5-1z"/><path d="M177 151l1.5 3.5 3.5 1-3 2 1 4-3-2-3 2 1-4-3-2 3.5-1z"/><path d="M222 126l2 4 4 1-3 2 1 4-4-2-3 2 1-4-3-2 4-1z"/><circle cx="106" cy="168" r="2"/><circle cx="213" cy="190" r="2"/></g>`;
  }
  out += `</svg>`;
  return out;
}
