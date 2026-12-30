function decI16(b64, scale) {
  const bin = atob(b64), n = bin.length >> 1, buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(buf), out = new Float32Array(n), inv = 1.0 / scale;
  for (let i = 0; i < n; i++) out[i] = i16[i] * inv;
  return out;
}
const FOURIER = (() => {
  const K = 12, M = 3, cols = 7, f = new Float32Array(K * cols);
  for (let k = 0; k < K; k++) {
    const ang = (2 * Math.PI * k) / K; f[k * cols] = 1.0;
    for (let m = 1; m <= M; m++) { f[k*cols+(2*m-1)] = Math.cos(m*ang); f[k*cols+(2*m)] = Math.sin(m*ang); }
  }
  return f;
})();
function hermiteW(t, B) {
  const w = new Float32Array(B), sp = 1.0/(B-1); let s = 0;
  for (let k = 0; k < B; k++) { const d = Math.abs(t - k*sp)/sp; if (d < 1) { const v = 1 - 3*d*d + 2*d*d*d; w[k]=v; s+=v; } }
  if (s > 1e-8) for (let k = 0; k < B; k++) w[k] /= s;
  return w;
}
function eval1d(arr, w) {
  if (typeof arr[0] === 'number') { let s = 0; for (let i=0;i<w.length;i++) s += w[i]*arr[i]; return s; }
  const D = arr[0].length, out = new Array(D).fill(0);
  for (let i=0;i<w.length;i++) if (w[i]>1e-7) for (let d=0;d<D;d++) out[d] += w[i]*arr[i][d];
  return out;
}
function eval2d(grid, wu, wv) {
  if (typeof grid[0][0] === 'number') {
    let s = 0;
    for (let a=0;a<wu.length;a++) if (wu[a]>1e-7) for (let b=0;b<wv.length;b++) if (wv[b]>1e-7) s += wu[a]*wv[b]*grid[a][b];
    return s;
  }
  const D = grid[0][0].length, out = new Array(D).fill(0);
  for (let a=0;a<wu.length;a++) if (wu[a]>1e-7) for (let b=0;b<wv.length;b++) if (wv[b]>1e-7) {
    const ww = wu[a]*wv[b]; for (let d=0;d<D;d++) out[d] += ww*grid[a][b][d];
  }
  return out;
}
function interpCav(y, yg, xg) {
  const yc = Math.max(yg[0], Math.min(yg[yg.length-1], y));
  let idx = 1; while (idx < yg.length - 1 && yg[idx] < yc) idx++;
  const frac = (yc - yg[idx-1]) / Math.max(1e-6, yg[idx] - yg[idx-1]);
  return xg[idx-1] + frac * (xg[idx] - xg[idx-1]);
}
const DEC = {};
function decNdvf(key, raw) {
  if (DEC[key]) return DEC[key];
  const decMlp = ls => ls.map(L => ({ in: L.in, out: L.out, w: decI16(L.w, 2000), b: decI16(L.b, 2000) }));
  const bc = decI16(raw.bc, 4000), xyf = new Float32Array(raw.N * 6);
  for (let i = 0; i < raw.N; i++) {
    const x = bc[i*2], y = bc[i*2+1];
    xyf[i*6]=x; xyf[i*6+1]=y; xyf[i*6+2]=Math.sin(Math.PI*x); xyf[i*6+3]=Math.sin(Math.PI*y);
    xyf[i*6+4]=Math.cos(Math.PI*x); xyf[i*6+5]=Math.cos(Math.PI*y);
  }
  const dm = {
    N: raw.N, K: raw.K, B: raw.B, mode: raw.mode, cdb: raw.cdb, bc, xyf,
    bl: decI16(raw.bl, 4000), dc: decI16(raw.dc, 2000), sc: decI16(raw.sc, 1500),
    ro: decI16(raw.ro, 2000), ha: decI16(raw.ha, 2000), dr: decI16(raw.dr, 2000),
    al: decI16(raw.al, 1500), rgb0: decI16(raw.rgb0, 4000),
    warpAdd: !!raw.warp.add,
    warpU: raw.warp.add ? decMlp(raw.warp.u) : null,
    warpV: raw.warp.add ? decMlp(raw.warp.v) : null,
    warpNet: raw.warp.add ? null : decMlp(raw.warp.net),
  };
  DEC[key] = dm; return dm;
}
function runMlp(layers, inp) {
  let cur = inp;
  for (let li = 0; li < layers.length; li++) {
    const L = layers[li], nxt = new Float32Array(L.out), last = (li === layers.length - 1);
    for (let o = 0; o < L.out; o++) {
      let s = L.b[o], off = o * L.in;
      for (let j = 0; j < L.in; j++) s += L.w[off + j] * cur[j];
      nxt[o] = last ? s : (s / (1 + Math.exp(-s)));
    }
    cur = nxt;
  }
  return cur;
}
function ndvfPathsTagged(dm, u, v, viewSize, bands=null) {
  const wu = hermiteW(u, dm.B), wv = hermiteW(v, dm.B), actIdx = [], actW = [];
  for (let a = 0; a < dm.B; a++) if (wu[a] > 1e-7) for (let b = 0; b < dm.B; b++) {
    const ww = wu[a]*wv[b]; if (ww > 1e-7) { actIdx.push(a*dm.B+b); actW.push(ww); }
  }
  const nActK = actIdx.length, PI = Math.PI;
  const uf = [u, Math.sin(PI*u), Math.cos(PI*u), Math.sin(2*PI*u), Math.cos(2*PI*u)];
  const vf = [v, Math.sin(PI*v), Math.cos(PI*v), Math.sin(2*PI*v), Math.cos(2*PI*v)];
  const amp = Math.min(1.0, Math.hypot(u, v));
  const K = dm.K, px = new Float32Array(K), py = new Float32Array(K);
  const buckets = {0: [], 1: [], 2: []};
  for (let i = 0; i < dm.N; i++) {
    let sxL=0, syL=0, aL=0; const base25 = i*25;
    for (let q=0;q<nActK;q++) { const kk=base25+actIdx[q], ww=actW[q]; sxL+=ww*dm.sc[kk*2]; syL+=ww*dm.sc[kk*2+1]; aL+=ww*dm.al[kk]; }
    const sx = 1.6/(1+Math.exp(-sxL)), sy = 1.6/(1+Math.exp(-syL));
    const sm = 0.5*(sx+sy), alpha = (1/(1+Math.exp(-(3.5+0.4*(aL-3.6))))) * (1/(1+Math.exp(-(sm-0.11)*55)));
    if (alpha < 0.03) continue;
    let dcx=0, dcy=0, rotL=0, r0=0, g0=0, b0=0, dr=0, dg=0, db=0;
    for (let q=0;q<nActK;q++) {
      const kk=base25+actIdx[q], ww=actW[q];
      dcx+=ww*dm.dc[kk*2]; dcy+=ww*dm.dc[kk*2+1]; rotL+=ww*dm.ro[kk];
      r0+=ww*dm.rgb0[kk*3]; g0+=ww*dm.rgb0[kk*3+1]; b0+=ww*dm.rgb0[kk*3+2];
      dr+=ww*dm.dr[kk*3]; dg+=ww*dm.dr[kk*3+1]; db+=ww*dm.dr[kk*3+2];
    }
    const dx=0.35*Math.tanh(dcx), dy=0.35*Math.tanh(dcy), rot=0.65*PI*Math.tanh(rotL), cosR=Math.cos(rot), sinR=Math.sin(rot);
    const xf=dm.xyf, xOff=i*6;
    let wx, wy;
    if (dm.warpAdd) {
      const oU = runMlp(dm.warpU, new Float32Array([xf[xOff],xf[xOff+1],xf[xOff+2],xf[xOff+3],xf[xOff+4],xf[xOff+5],uf[0],uf[1],uf[2],uf[3],uf[4]]));
      const oV = runMlp(dm.warpV, new Float32Array([xf[xOff],xf[xOff+1],xf[xOff+2],xf[xOff+3],xf[xOff+4],xf[xOff+5],vf[0],vf[1],vf[2],vf[3],vf[4]]));
      wx = 0.14*u*Math.tanh(oU[0]) + 0.14*v*Math.tanh(oV[0]);
      wy = 0.14*u*Math.tanh(oU[1]) + 0.14*v*Math.tanh(oV[1]);
    } else {
      const o = runMlp(dm.warpNet, new Float32Array([xf[xOff],xf[xOff+1],xf[xOff+2],xf[xOff+3],xf[xOff+4],xf[xOff+5],uf[0],uf[1],uf[2],uf[3],uf[4],vf[0],vf[1],vf[2],vf[3],vf[4]]));
      wx = 0.18*amp*Math.tanh(o[0]);
      wy = 0.18*amp*Math.tanh(o[1]);
    }
    const hx = new Float32Array(7), hy = new Float32Array(7);
    for (let m=0;m<7;m++) {
      let ax=0, ay=0;
      for (let q=0;q<nActK;q++) { const off=(base25+actIdx[q])*14+m*2; ax+=actW[q]*dm.ha[off]; ay+=actW[q]*dm.ha[off+1]; }
      hx[m]=0.075*Math.tanh(ax); hy[m]=0.075*Math.tanh(ay);
    }
    const cx=dm.bc[i*2]+wx+dx, cy=dm.bc[i*2+1]+wy+dy;
    let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9; const blOff=i*K*2;
    for (let k=0;k<K;k++) {
      let dlx=0, dly=0; const fOff=k*7;
      for (let m=0;m<7;m++) { const fb=FOURIER[fOff+m]; dlx+=fb*hx[m]; dly+=fb*hy[m]; }
      const lx=(dm.bl[blOff+k*2]+dlx)*sx, ly=(dm.bl[blOff+k*2+1]+dly)*sy;
      const gx=(lx*cosR-ly*sinR+cx)*viewSize, gy=(lx*sinR+ly*cosR+cy)*viewSize;
      px[k]=gx; py[k]=gy;
      if (gx<minX) minX=gx; if (gx>maxX) maxX=gx; if (gy<minY) minY=gy; if (gy>maxY) maxY=gy;
    }
    if (Math.max(maxX-minX, maxY-minY) < 0.8) continue;
    let dStr = `M ${((px[0]+px[K-1])*0.5).toFixed(1)} ${((py[0]+py[K-1])*0.5).toFixed(1)}`;
    for (let k=0;k<K;k++) { const kn=(k+1)%K; dStr += ` Q ${px[k].toFixed(1)} ${py[k].toFixed(1)} ${((px[k]+px[kn])*0.5).toFixed(1)} ${((py[k]+py[kn])*0.5).toFixed(1)}`; }
    dStr += ' Z';
    const r=Math.max(0,Math.min(255,Math.round((r0+dm.cdb*Math.tanh(dr))*255)));
    const g=Math.max(0,Math.min(255,Math.round((g0+dm.cdb*Math.tanh(dg))*255)));
    const b=Math.max(0,Math.min(255,Math.round((b0+dm.cdb*Math.tanh(db))*255)));
    const hex = '#' + ((1<<24)+(r<<16)+(g<<8)+b).toString(16).slice(1);
    const op = alpha > 0.98 ? '' : ` fill-opacity="${alpha.toFixed(3)}"`;
    const bIdx = bands ? bands[i] : 2;
    buckets[bIdx].push(`<path fill="${hex}"${op} d="${dStr}"/>`);
  }
  return buckets;
}
function ptsToPath(pts, rgb, alpha, smooth, S) {
  const K = pts.length; let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9;
  const px = new Float32Array(K), py = new Float32Array(K);
  for (let k=0;k<K;k++) { const gx=pts[k][0]*S, gy=pts[k][1]*S; px[k]=gx; py[k]=gy; if (gx<minX) minX=gx; if (gx>maxX) maxX=gx; if (gy<minY) minY=gy; if (gy>maxY) maxY=gy; }
  if (Math.max(maxX-minX, maxY-minY) < 0.8) return null;
  let dStr;
  if (smooth) {
    dStr = `M ${((px[0]+px[K-1])*0.5).toFixed(1)} ${((py[0]+py[K-1])*0.5).toFixed(1)}`;
    for (let k=0;k<K;k++) { const kn=(k+1)%K; dStr += ` Q ${px[k].toFixed(1)} ${py[k].toFixed(1)} ${((px[k]+px[kn])*0.5).toFixed(1)} ${((py[k]+py[kn])*0.5).toFixed(1)}`; }
    dStr += ' Z';
  } else {
    dStr = `M ${px[0].toFixed(1)} ${py[0].toFixed(1)}`;
    for (let k=1;k<K;k++) dStr += ` L ${px[k].toFixed(1)} ${py[k].toFixed(1)}`;
    dStr += ' Z';
  }
  const r=Math.max(0,Math.min(255,Math.round(rgb[0]*255))), g=Math.max(0,Math.min(255,Math.round(rgb[1]*255))), b=Math.max(0,Math.min(255,Math.round(rgb[2]*255)));
  const hex = '#' + ((1<<24)+(r<<16)+(g<<8)+b).toString(16).slice(1);
  const op = alpha > 0.98 ? '' : ` fill-opacity="${alpha.toFixed(3)}"`;
  return `<path fill="${hex}"${op} d="${dStr}"/>`;
}
function evalHybridUnified(key, H, u, v, incRes=true, isV2=false, S=320) {
  const wu = hermiteW(u, 5), wv = hermiteW(v, 5);
  const paths = [], liqStates = {};
  const resBuckets = (incRes && H.res) ? ndvfPathsTagged(decNdvf(key+':res', H.res), u, v, S, isV2 ? H.res_bands : null) : {0:[],1:[],2:[]};
  const bgEnd = isV2 ? H.bg_end_idx : H.layers.length;
  const fgStart = isV2 ? H.fg_start_idx : H.layers.length;

  function emitRange(i0, i1) {
    for (let idx = i0; idx < i1; idx++) {
      const L = H.layers[idx];
      if (L.ltype === 'fill') {
        const h = eval1d(L.h_mono, L.fill_axis === 'v' ? wv : wu);
        const ySurf = L.y_bot - h * (L.y_bot - L.y_top);
        liqStates[L.id] = { y_surf: ySurf, y_bot: L.y_bot, y_grid: L.y_grid, xL_grid: L.xL_grid, xR_grid: L.xR_grid };
        const fillAlpha = 1 / (1 + Math.exp(-(h - 0.035) * 65));
        if (fillAlpha < 0.02) continue;
        const ys=[], xLs=[], xRs=[];
        for (let k=0;k<9;k++) { const yy=ySurf+(k/8)*(L.y_bot-ySurf); ys.push(yy); xLs.push(interpCav(yy,L.y_grid,L.xL_grid)); xRs.push(interpCav(yy,L.y_grid,L.xR_grid)); }
        const rip = eval2d(L.ripple, wu, wv).map(x => 0.008 * Math.tanh(x));
        const pts = [];
        for (let k=0;k<9;k++) pts.push([xLs[k], ys[k]]);
        for (let k=8;k>=0;k--) pts.push([xRs[k], ys[k]]);
        for (let k=0;k<5;k++) {
          const tt=0.15+0.70*(k/4), xt=xRs[0]+tt*(xLs[0]-xRs[0]), bow=L.men_ry*0.45*Math.sin(Math.PI*tt);
          const wv_y=rip[0]*Math.sin(Math.PI*tt)+rip[1]*Math.sin(2*Math.PI*tt)+rip[2]*Math.sin(3*Math.PI*tt);
          pts.push([xt, ySurf+bow+wv_y]);
        }
        const ib=eval2d(L.init_body_rgb,wu,wv), db=eval2d(L.d_body_rgb,wu,wv);
        const pb=ptsToPath(pts, [0,1,2].map(c=>Math.max(0,Math.min(1,ib[c]+0.25*Math.tanh(db[c])))), fillAlpha, true, S);
        if (pb) paths.push(pb);
        if (L.has_core) {
          const cv = Math.max(0, Math.min(1, eval2d(L.init_core_vis, wu, wv)));
          if (cv > 0.04) {
            const ic=eval2d(L.init_core_rgb,wu,wv), dc=eval2d(L.d_core_rgb,wu,wv);
            const depth=Math.max(0.02,L.y_bot-ySurf), cyc=ySurf+0.56*depth, ryc=Math.min(0.14,0.38*depth*cv);
            const xlm=interpCav(cyc,L.y_grid,L.xL_grid), xrm=interpCav(cyc,L.y_grid,L.xR_grid);
            const cxc=0.5*(xlm+xrm), rxc=0.44*(xrm-xlm)*L.core_scale*cv, cPts=[];
            for (let k=0;k<16;k++) { const a=2*Math.PI*k/16; cPts.push([cxc+rxc*Math.cos(a), cyc+ryc*Math.sin(a)]); }
            const pc=ptsToPath(cPts, [0,1,2].map(c=>Math.max(0,Math.min(1,ic[c]+0.25*Math.tanh(dc[c])))), 1/(1+Math.exp(-(cv-0.10)*55)), true, S);
            if (pc) paths.push(pc);
          }
        }
        const im=eval2d(L.init_men_rgb,wu,wv), dm=eval2d(L.d_men_rgb,wu,wv);
        const cxm=0.5*(xLs[0]+xRs[0]), rxm=Math.max(0.01,0.5*(xRs[0]-xLs[0])), rym=L.men_ry*(0.45+0.55*Math.max(0.2,Math.min(1.0,rxm/0.20))), mPts=[];
        for (let k=0;k<16;k++) { const a=2*Math.PI*k/16; mPts.push([cxm+rxm*Math.cos(a), ySurf+rym*Math.sin(a)]); }
        const pm=ptsToPath(mPts, [0,1,2].map(c=>Math.max(0,Math.min(1,im[c]+0.25*Math.tanh(dm[c])))), fillAlpha, true, S);
        if (pm) paths.push(pm);
      } else {
        const vis = Math.max(0, Math.min(1, eval2d(L.init_vis, wu, wv)));
        if (vis < 0.03) continue;
        const tAmp = isV2 ? 0.055 : 0.035, rAmp = isV2 ? 0.30 : 0.25, sAmp = isV2 ? 0.32 : 0.22;
        const tx = eval2d(L.init_tx, wu, wv) + tAmp*Math.tanh(eval1d(L.d_tx_u, wu) + eval1d(L.d_tx_v, wv));
        const ty = eval2d(L.init_ty, wu, wv) + tAmp*Math.tanh(eval1d(L.d_ty_u, wu) + eval1d(L.d_ty_v, wv));
        const rot = eval2d(L.init_rot, wu, wv) + rAmp*Math.tanh(eval1d(L.d_rot_u, wu) + eval1d(L.d_rot_v, wv));
        const dsu = eval1d(L.d_sc_u, wu), dsv = eval1d(L.d_sc_v, wv);
        const dsc0 = sAmp*Math.tanh(dsu[0]+dsv[0]), dsc1 = sAmp*Math.tanh(dsu[1]+dsv[1]);
        let sx, sy, alpha;
        if (L.max_alpha >= 0.95) {
          sx = Math.max(0.005, eval2d(L.init_sx, wu, wv)*(1+dsc0)*vis);
          sy = Math.max(0.005, eval2d(L.init_sy, wu, wv)*(1+dsc1)*vis);
          alpha = 1/(1+Math.exp(-(vis-0.10)*55));
        } else {
          sx = Math.max(0.01, eval2d(L.init_sx, wu, wv)*(1+dsc0));
          sy = Math.max(0.01, eval2d(L.init_sy, wu, wv)*(1+dsc1));
          alpha = vis * L.max_alpha;
        }
        if (alpha < 0.03) continue;
        let cx, cy;
        if (L.liquid_ref && liqStates[L.liquid_ref]) {
          const fl = liqStates[L.liquid_ref], depth = Math.max(0.025, fl.y_bot - fl.y_surf);
          cy = fl.y_bot - L.liquid_rel_f*depth + 0.015*ty;
          const xl = interpCav(cy, fl.y_grid, fl.xL_grid), xr = interpCav(cy, fl.y_grid, fl.xR_grid);
          cx = 0.5*(xl+xr) + L.liquid_rel_x*0.42*(xr-xl) + 0.015*tx;
        } else { cx = L.center[0] + tx; cy = L.center[1] + ty; }
        const cosR = Math.cos(rot), sinR = Math.sin(rot);
        const pts = L.local.map(p => { const lx=p[0]*sx, ly=p[1]*sy; return [lx*cosR-ly*sinR+cx, lx*sinR+ly*cosR+cy]; });
        const ir = eval2d(L.init_rgb, wu, wv);
        let rgb;
        if (isV2) {
          const dr2 = eval2d(L.d_rgb_2d, wu, wv);
          rgb = [0,1,2].map(c => Math.max(0, Math.min(1, ir[c] + 0.35*Math.tanh(dr2[c]))));
        } else {
          const dru = eval1d(L.d_rgb_u, wu), drv = eval1d(L.d_rgb_v, wv);
          rgb = [0,1,2].map(c => Math.max(0, Math.min(1, ir[c] + 0.22*Math.tanh(dru[c]+drv[c]))));
        }
        const pp = ptsToPath(pts, rgb, alpha, L.smooth, S); if (pp) paths.push(pp);
      }
    }
  }

  emitRange(0, bgEnd);
  for (const p of resBuckets[0]) paths.push(p);
  emitRange(bgEnd, fgStart);
  for (const p of resBuckets[1]) paths.push(p);
  emitRange(fgStart, H.layers.length);
  for (const p of resBuckets[2]) paths.push(p);

  let inner = paths.join(''), defs = '';
  if (H.clip_circle) {
    const [ccx, ccy, ccr] = H.clip_circle.map(x => x * S);
    const cidClean = key.replace(/[^a-zA-Z0-9_]/g, '_');
    defs = `<defs><clipPath id="mc_${cidClean}"><circle cx="${ccx.toFixed(1)}" cy="${ccy.toFixed(1)}" r="${ccr.toFixed(1)}"/></clipPath></defs>`;
    inner = `<g clip-path="url(#mc_${cidClean})">${inner}</g>`;
  }
  return { svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${S} ${S}" width="${S}" height="${S}">${defs}<rect width="${S}" height="${S}" fill="#ffffff"/>${inner}</svg>`, paths: paths.length };
}
