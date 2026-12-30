function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));

  const mix = (a, b, t) => a + (b - a) * t;
  const fmt = n => Number(n.toFixed(2));
  const level = mix(166, 86, u);
  const wine = v < 0.5
    ? `rgb(${Math.round(mix(243, 244, v * 2))},${Math.round(mix(220, 143, v * 2))},${Math.round(mix(138, 177, v * 2))})`
    : `rgb(${Math.round(mix(244, 136, (v - 0.5) * 2))},${Math.round(mix(143, 19, (v - 0.5) * 2))},${Math.round(mix(177, 55, (v - 0.5) * 2))})`;

  const left = level < 126 ? mix(102, 99, (166 - level) / 80) : mix(102, 100, (166 - level) / 80);
  const right = 320 - left;
  const liquidPath = `M ${fmt(left)} ${fmt(level + 3)}
    Q 160 ${fmt(level - 7)} ${fmt(right)} ${fmt(level + 3)}
    C ${fmt(right - 5)} 154 202 180 160 193
    C 118 180 ${fmt(left + 5)} 154 ${fmt(left)} ${fmt(level + 3)} Z`;

  const bubbles = v < 0.25 ? `
    <g fill="#fff8d9" opacity="0.78">
      <circle cx="137" cy="172" r="2"/><circle cx="179" cy="161" r="1.7"/>
      <circle cx="151" cy="151" r="1.4"/><circle cx="188" cy="178" r="1.2"/>
      <circle cx="128" cy="184" r="1.2"/><circle cx="165" cy="168" r="1"/>
    </g>` : "";

  const sparkleOpacity = Math.max(0, 1 - Math.abs(v - 0.5) * 4);
  const redOpacity = Math.max(0, (v - 0.7) / 0.3);
  const surfaceColor = v > 0.68 ? "#d95b79" : "#ffd0df";

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">
  <rect width="320" height="320" fill="#ffffff"/>
  <ellipse cx="160" cy="286" rx="54" ry="11" fill="#e7f1f5"/>
  <ellipse cx="160" cy="283" rx="46" ry="9" fill="#f8fcfd" stroke="#d7e8ef" stroke-width="2"/>
  <ellipse cx="160" cy="282" rx="31" ry="5" fill="#e2eff4"/>
  <path d="M156 190h8v88q0 4-4 4t-4-4z" fill="#d8eaf1"/>
  <path d="M156 196h3v80h-3z" fill="#f4fbfd" opacity=".9"/>
  <defs><clipPath id="bowl"><path d="M160 194C143 190 111 171 100 145 90 121 93 82 108 61 120 45 143 43 160 43s40 2 52 18c15 21 18 60 8 84-11 26-43 45-60 49z"/></clipPath></defs>
  <path d="M160 194C143 190 111 171 100 145 90 121 93 82 108 61 120 45 143 43 160 43s40 2 52 18c15 21 18 60 8 84-11 26-43 45-60 49z" fill="#fff" stroke="#dcecf2" stroke-width="5"/>
  <g clip-path="url(#bowl)">
    <path d="${liquidPath}" fill="${wine}"/>
    <path d="M ${fmt(left + 3)} ${fmt(level + 4)} Q160 ${fmt(level - 5)} ${fmt(right - 3)} ${fmt(level + 4)} Q160 ${fmt(level + 1)} ${fmt(left + 3)} ${fmt(level + 4)}Z" fill="${surfaceColor}" opacity=".9"/>
    <path d="M ${fmt(left + 8)} ${fmt(level + 7)} Q160 ${fmt(level + 1)} ${fmt(right - 8)} ${fmt(level + 7)}" fill="none" stroke="#fff4f7" stroke-width="2" opacity=".85"/>
    <path d="M128 169 Q142 184 159 188" fill="none" stroke="#ffe6ed" stroke-width="2" opacity=".65"/>
    ${bubbles}
    <ellipse cx="160" cy="${fmt(level + 5)}" rx="${fmt((right - left) * .42)}" ry="3" fill="#fff" opacity=".16"/>
  </g>
  <path d="M108 119C102 98 105 76 115 61c7-10 17-14 26-15" fill="none" stroke="#f5fbfd" stroke-width="5" stroke-linecap="round"/>
  <path d="M133 77q5-10 13-13" fill="none" stroke="#ffffff" stroke-width="3" stroke-linecap="round" opacity=".95"/>
  <path d="M211 92q8 20-2 41" fill="none" stroke="#f7fcfd" stroke-width="3" stroke-linecap="round"/>
  <path d="M205 130q-3 7-6 10" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"/>
  <path d="M179 87l2-4 2 4 4 2-4 2-2 4-2-4-4-2z" fill="#ffd2df" opacity="${fmt(sparkleOpacity)}"/>
  <path d="M184 101l1.5-3 1.5 3 3 1.5-3 1.5-1.5 3-1.5-3-3-1.5z" fill="#ffe1e9" opacity="${fmt(sparkleOpacity * .8)}"/>
  <g fill="none" stroke="#b91c45" stroke-width="1.6" opacity="${fmt(redOpacity * .5)}">
    <path d="M145 38q10-8 0-15"/><path d="M171 34q12-7 5-16"/>
  </g>
  </svg>`;
}
