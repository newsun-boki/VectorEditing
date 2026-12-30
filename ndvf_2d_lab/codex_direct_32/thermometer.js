function render(u, v) {
  u = Math.max(0, Math.min(1, Number(u) || 0));
  v = Math.max(0, Math.min(1, Number(v) || 0));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = t => t * t * (3 - 2 * t);
  const lerpColor = (a, b, t) => {
    const x = a.match(/\w\w/g).map(h => parseInt(h, 16));
    const y = b.match(/\w\w/g).map(h => parseInt(h, 16));
    return "#" + x.map((n, i) => Math.round(mix(n, y[i], t)).toString(16).padStart(2, "0")).join("");
  };
  const cold = "#38bdf8", warm = "#f59e0b", hot = "#ef4444";
  const mercury = u < 0.5 ? lerpColor(cold, warm, smooth(u * 2)) : lerpColor(warm, hot, smooth((u - 0.5) * 2));
  const level = u < 0.5 ? mix(206, 132, smooth(u * 2)) : mix(132, 58, smooth((u - 0.5) * 2));
  const coldT = 1 - smooth(u * 2), hotT = smooth((u - 0.5) * 2);
  const snowT = 1 - smooth(v * 2), sunT = smooth((v - 0.5) * 2);
  const cloudT = Math.max(0, 1 - Math.abs(v - 0.5) * 2);
  let s = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320" width="320" height="320">';
  s += '<rect width="320" height="320" fill="#ffffff"/>';
  s += '<g>';
  s += '<circle cx="160" cy="251" r="38" fill="#f8fbfd" stroke="#d7e3e9" stroke-width="4"/>';
  s += '<path d="M144 222V58a16 16 0 0 1 32 0v164a38 38 0 1 1-32 0Z" fill="#f8fbfd" stroke="#d7e3e9" stroke-width="4"/>';
  s += '<path d="M151 132H169V228a27 27 0 1 1-18 0Z" fill="' + mercury + '"/>';
  s += '<path d="M159 61V216" stroke="#fff" stroke-width="3" opacity=".65" stroke-linecap="round"/>';
  s += '<circle cx="160" cy="250" r="27" fill="' + mercury + '"/>';
  s += '<path d="M151 230a22 22 0 0 0 0 40" fill="none" stroke="#fff" stroke-width="3" opacity=".22"/>';
  s += '<circle cx="160" cy="250" r="5" fill="#ffd56a" opacity="' + (0.85 - hotT * 0.35) + '"/>';
  for (let i = 0; i < 7; i++) {
    const y = 77 + i * 19;
    s += '<line x1="182" y1="' + y + '" x2="' + (i % 2 ? 192 : 196) + '" y2="' + y + '" stroke="#59717d" stroke-width="2.5" stroke-linecap="round"/>';
  }
  s += '</g>';
  // Soft cloud, matching the reference at v = 0.5.
  s += '<g opacity="' + (0.12 + cloudT * 0.88) + '">';
  s += '<path d="M72 109c-7 0-12-5-12-12 0-7 5-12 12-13 2-11 11-18 22-18 10 0 18 5 22 14 9 0 17 7 17 16 0 8-6 14-15 14H72Z" fill="#f5fbfe" stroke="#d9eaf2" stroke-width="4" stroke-linejoin="round"/>';
  s += '</g>';
  // Snowflake emblem.
  s += '<g opacity="' + snowT + '" stroke="#9dd5ed" stroke-width="2.2" stroke-linecap="round">';
  s += '<path d="M76 77v18M68.2 81.5l15.6 9M68.2 90.5l15.6-9M76 77l-3 4M76 77l3 4M76 95l-3-4M76 95l3-4M68.2 81.5l5 .3M68.2 81.5l2.2 4.5M83.8 90.5l-5-.3M83.8 90.5l-2.2-4.5M68.2 90.5l5-.3M68.2 90.5l2.2-4.5M83.8 81.5l-5 .3M83.8 81.5l-2.2 4.5"/>';
  s += '<path d="M244 114l4 4-4 4-4-4 4-4Zm24 0 3 3-3 3-3-3-3 3 3 3 3-3M54 124l2 2m18 8 2 2" fill="none"/>';
  s += '</g>';
  // Breeze strokes transition into crystals and heat sparks.
  s += '<g fill="none" stroke-linecap="round">';
  s += '<g stroke="#9ccfe2" stroke-width="2" opacity="' + (0.15 + cloudT * 0.85) + '"><path d="M244 115h8m-8 7h13m-13 7h7"/><circle cx="54" cy="125" r="1.5" fill="#9ccfe2" stroke="none"/><circle cx="75" cy="137" r="1.5" fill="#9ccfe2" stroke="none"/></g>';
  s += '<g stroke="#f59e0b" stroke-width="2" opacity="' + sunT + '"><path d="M244 115l4 4m-4 4 4-4m20-7v6m0 5v6m-5-11h10"/><circle cx="54" cy="125" r="2" fill="#f59e0b" stroke="none"/><circle cx="75" cy="137" r="2" fill="#f59e0b" stroke="none"/></g>';
  s += '<g stroke="#7dd3fc" stroke-width="2" opacity="' + coldT + '"><path d="M244 115v9m-4-7 8 5m-8 0 8-5m20-4v9m-4-7 8 5m-8 0 8-5"/><circle cx="54" cy="125" r="2" fill="#7dd3fc" stroke="none"/><circle cx="75" cy="137" r="2" fill="#7dd3fc" stroke="none"/></g>';
  s += '</g>';
  // Sun with tapered triangular rays.
  s += '<g opacity="' + sunT + '">';
  for (let i = 0; i < 12; i++) {
    const a = i * Math.PI / 6;
    const x1 = 76 + Math.cos(a) * 23, y1 = 86 + Math.sin(a) * 23;
    const x2 = 76 + Math.cos(a - 0.11) * 31, y2 = 86 + Math.sin(a - 0.11) * 31;
    const x3 = 76 + Math.cos(a + 0.11) * 31, y3 = 86 + Math.sin(a + 0.11) * 31;
    s += '<polygon points="' + x1 + ',' + y1 + ' ' + x2 + ',' + y2 + ' ' + x3 + ',' + y3 + '" fill="#fbbf24"/>';
  }
  s += '<circle cx="76" cy="86" r="19" fill="#fbbf24"/><circle cx="76" cy="86" r="14" fill="#fde68a"/>';
  s += '</g>';
  // Frost glints and gentle heat shimmer at the temperature extremes.
  s += '<g fill="none" stroke="#7dd3fc" stroke-width="2" opacity="' + coldT + '"><path d="M145 246l5 5m-5 0 5-5m20 9 4 4m-4 0 4-4"/></g>';
  s += '<g fill="none" stroke="#ef4444" stroke-width="2" stroke-linecap="round" opacity="' + hotT * 0.65 + '"><path d="M146 51c4-3 8 3 12 0s8-3 12 0M149 43c3-2 6 2 9 0s6-2 9 0"/></g>';
  s += '</svg>';
  return s;
}
