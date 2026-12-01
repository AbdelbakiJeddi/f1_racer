// Mini-PPO: a 1-D lane-keeping car trained by real PPO (GAE, clip, epochs, mini-batches, Adam).
// State: y (m from centre), psi (heading error, rad). Action: steering in [-1, 1].
// Actor: mu = w·[y, psi, 1], sigma = exp(logStd). Critic: linear in 6 features, fitted to returns.
const MiniPPO = (() => {
  const DT = 1 / 30, V = 2.0, LIMIT = 0.46, T_MAX = 150, STEER_GAIN = 3.0;

  function rng(seed) {  // mulberry32: same seed, same run
    let a = seed >>> 0;
    const u = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const n = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
    return { u, n };
  }

  const reward = y => Math.exp(-y * y / (2 * 0.25 * 0.25));
  const feat = (y, p) => [1, y, p, y * y, p * p, y * p];

  function step(s, a, R) {
    const steer = Math.max(-1, Math.min(1, a));
    const psi = s.psi + STEER_GAIN * steer * DT + 0.03 * R.n();
    const y = s.y + V * Math.sin(psi) * DT;
    return { y, psi };
  }

  function makeAdam(n, lr) {
    const m = new Array(n).fill(0), v = new Array(n).fill(0); let t = 0;
    return { lr, step(p, g) { t++; for (let i = 0; i < n; i++) { m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] * g[i];
      p[i] += this.lr * (m[i] / (1 - .9 ** t)) / (Math.sqrt(v[i] / (1 - .999 ** t)) + 1e-8); } } };
  }

  function fitCritic(X, y) {  // ridge least squares on 6 features
    const d = 6, A = [...Array(d)].map(() => new Array(d).fill(0)), b = new Array(d).fill(0);
    for (let k = 0; k < X.length; k++) for (let i = 0; i < d; i++) { b[i] += X[k][i] * y[k]; for (let j = 0; j < d; j++) A[i][j] += X[k][i] * X[k][j]; }
    for (let i = 0; i < d; i++) A[i][i] += 1e-3 * X.length;
    for (let i = 0; i < d; i++) {  // Gauss-Jordan
      let p = i; for (let r = i + 1; r < d; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
      [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
      for (let r = 0; r < d; r++) if (r !== i) { const f = A[r][i] / A[i][i]; for (let c = i; c < d; c++) A[r][c] -= f * A[i][c]; b[r] -= f * b[i]; }
    }
    return b.map((v, i) => v / A[i][i]);
  }

  // o: {lr, clip, epochs, minibatches, lam, gamma, ent, std0, steps, seed, adaptive, desiredKl}
  function create(o) {
    const R = rng(o.seed ?? 1);
    const P = { w: [0, 0, 0], logStd: Math.log(o.std0 ?? 0.5) };
    let crit = new Array(6).fill(0), lr = o.lr;
    const adam = makeAdam(4, lr);
    let s = null, t = 0;
    const reset = () => { s = { y: (R.u() - .5) * .4, psi: (R.u() - .5) * .4 }; t = 0; };
    reset();
    const mu = (y, p) => P.w[0] * y + P.w[1] * p + P.w[2];
    const Vf = (y, p) => feat(y, p).reduce((a, f, i) => a + f * crit[i], 0);

    function iterate() {
      const B = [], done = [], tout = [], next = [];
      let epRet = 0; const rets = [], lens = [];
      for (let k = 0; k < o.steps; k++) {
        const m = mu(s.y, s.psi), sd = Math.exp(P.logStd), a = m + sd * R.n();
        const s2 = step(s, a, R); t++;
        const r = reward(s2.y), term = Math.abs(s2.y) > LIMIT, trunc = !term && t >= T_MAX;
        const logp = -((a - m) ** 2) / (2 * sd * sd) - P.logStd;
        B.push({ y: s.y, p: s.psi, a, r, logp }); done.push(term); tout.push(trunc); next.push(s2);
        epRet += r;
        if (term || trunc) { rets.push(epRet); lens.push(t); epRet = 0; reset(); } else s = s2;
      }
      // GAE with the time-out bootstrap (rsl_rl: reward += gamma * V on time-outs)
      const g = o.gamma, lam = o.lam, n = B.length, adv = new Array(n), ret = new Array(n);
      const vals = B.map(b => Vf(b.y, b.p));
      let A = 0;
      for (let k = n - 1; k >= 0; k--) {
        const last = k === n - 1, endEp = done[k] || tout[k];
        const vNext = done[k] ? 0 : (tout[k] || last) ? Vf(next[k].y, next[k].psi) : vals[k + 1];
        const delta = B[k].r + g * vNext - vals[k];
        A = delta + (endEp ? 0 : g * lam * A);
        adv[k] = A; ret[k] = A + vals[k];
      }
      crit = fitCritic(B.map(b => feat(b.y, b.p)), ret);
      const mean = adv.reduce((a, b) => a + b, 0) / n, sdA = Math.sqrt(adv.reduce((a, b) => a + (b - mean) ** 2, 0) / n) + 1e-8;
      const An = adv.map(v => (v - mean) / sdA);
      let clipped = 0, total = 0, kl = 0;
      const eps = o.clip > 0 ? o.clip : Infinity, mbs = Math.floor(n / o.minibatches);
      for (let e = 0; e < o.epochs; e++) {
        const idx = [...Array(n).keys()]; for (let i = n - 1; i > 0; i--) { const j = Math.floor(R.u() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
        for (let mb = 0; mb < o.minibatches; mb++) {
          const gr = [0, 0, 0, 0]; let klb = 0;
          for (let q = mb * mbs; q < (mb + 1) * mbs; q++) {
            const k = idx[q], b = B[k], m = mu(b.y, b.p), sd = Math.exp(P.logStd);
            const logp = -((b.a - m) ** 2) / (2 * sd * sd) - P.logStd, ratio = Math.exp(logp - b.logp);
            klb += b.logp - logp; total++;
            const blocked = (An[k] > 0 && ratio > 1 + eps) || (An[k] < 0 && ratio < 1 - eps);
            if (blocked) { clipped++; continue; }
            const c = An[k] * ratio, dmu = (b.a - m) / (sd * sd), dls = (b.a - m) ** 2 / (sd * sd) - 1;
            gr[0] += c * dmu * b.y; gr[1] += c * dmu * b.p; gr[2] += c * dmu; gr[3] += c * dls;
          }
          for (let i = 0; i < 4; i++) gr[i] /= mbs;
          gr[3] += o.ent;  // d(entropy)/d(logStd) = 1
          const norm = Math.hypot(...gr); if (norm > 1) for (let i = 0; i < 4; i++) gr[i] /= norm;  // max_grad_norm 1
          const p = [...P.w, P.logStd]; adam.lr = lr; adam.step(p, gr); P.w = p.slice(0, 3); P.logStd = Math.max(-4, p[3]);
          klb /= mbs; kl = klb;
          if (o.adaptive) { if (klb > 2 * o.desiredKl) lr = Math.max(1e-5, lr / 1.5); else if (klb < o.desiredKl / 2 && klb > 0) lr = Math.min(0.05, lr * 1.5); }
        }
      }
      const avg = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN;
      return { ret: avg(rets), len: avg(lens), std: Math.exp(P.logStd), kl, clipFrac: clipped / total, lr, w: P.w.slice(), episodes: rets.length };
    }

    function rollout(seed, deterministic) {  // one episode trace for drawing
      const Rr = rng(seed); let st = { y: .2, psi: .15 }; const tr = [st];
      for (let k = 0; k < T_MAX; k++) {
        const a = mu(st.y, st.psi) + (deterministic ? 0 : Math.exp(P.logStd) * Rr.n());
        st = step(st, a, Rr); tr.push(st); if (Math.abs(st.y) > LIMIT) break;
      }
      return tr;
    }
    return { iterate, rollout, params: P };
  }
  return { create, LIMIT, T_MAX, DT, V };
})();
if (typeof module !== 'undefined') module.exports = MiniPPO;
