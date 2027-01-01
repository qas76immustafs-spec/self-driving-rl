/* Browser port of drivelearn/ (rng.py, track.py, env.py, policies.py).
 * Kept line-for-line equivalent to the Python so the same seed gives the
 * same track and the same trained network drives the same way.
 * tests/test_js_parity.py checks this with Node. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Sim = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ------------------------------------------------------------ rng.py
  function Mulberry32(seed) { this.state = seed >>> 0; }
  Mulberry32.prototype.nextU32 = function () {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t = (t ^ ((t + Math.imul(t ^ (t >>> 7), t | 61)) >>> 0)) >>> 0;
    return (t ^ (t >>> 14)) >>> 0;
  };
  Mulberry32.prototype.random = function () { return this.nextU32() / 4294967296; };
  Mulberry32.prototype.uniform = function (lo, hi) { return lo + (hi - lo) * this.random(); };

  // ---------------------------------------------------------- track.py
  const N_POINTS = 256, RADIUS = 100.0, HALF_WIDTH = 8.0, SAMPLES_PER_SPAN = 16;
  const MIN_TURN_RADIUS = 1.6 * HALF_WIDTH;

  function bspline(p0, p1, p2, p3, t) {
    const u = 1 - t, t2 = t * t, t3 = t * t * t;
    const a = u * u * u, b = 3 * t3 - 6 * t2 + 4, c = -3 * t3 + 3 * t2 + 3 * t + 1, d = t3;
    return [(a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0]) / 6,
            (a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]) / 6];
  }

  function controlPoints(rng) {
    const k = 10 + Math.floor(rng.random() * 5);
    const step = 2 * Math.PI / k, pts = [];
    for (let i = 0; i < k; i++) {
      const ang = i * step + rng.uniform(-0.3, 0.3) * step;
      const rad = RADIUS * rng.uniform(0.55, 1.0);
      pts.push([rad * Math.cos(ang), rad * Math.sin(ang)]);
    }
    return pts;
  }

  function spline(ctrl) {
    const k = ctrl.length, out = [];
    const m = (i) => ctrl[((i % k) + k) % k];
    for (let i = 0; i < k; i++)
      for (let j = 0; j < SAMPLES_PER_SPAN; j++)
        out.push(bspline(m(i - 1), m(i), m(i + 1), m(i + 2), j / SAMPLES_PER_SPAN));
    return out;
  }

  function resample(poly, n) {
    const closed = poly.concat([poly[0]]), seg = [], cum = [0];
    for (let i = 0; i < closed.length - 1; i++) {
      const s = Math.hypot(closed[i + 1][0] - closed[i][0], closed[i + 1][1] - closed[i][1]);
      seg.push(s); cum.push(cum[i] + s);
    }
    const total = cum[cum.length - 1], out = [];
    let j = 0;
    for (let i = 0; i < n; i++) {
      const target = total * i / n;
      while (cum[j + 1] < target) j++;
      const f = (target - cum[j]) / seg[j];
      out.push([closed[j][0] + f * (closed[j + 1][0] - closed[j][0]),
                closed[j][1] + f * (closed[j + 1][1] - closed[j][1])]);
    }
    return out;
  }

  function minTurnRadius(p) {
    const n = p.length;
    let best = Infinity;
    for (let i = 0; i < n; i++) {
      const a = p[(i - 1 + n) % n], b = p[i], c = p[(i + 1) % n];
      const ab = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const bc = Math.hypot(c[0] - b[0], c[1] - b[1]);
      const ca = Math.hypot(a[0] - c[0], a[1] - c[1]);
      const cross = Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
      if (cross > 1e-12) best = Math.min(best, ab * bc * ca / (2 * cross));
    }
    return best;
  }

  function makeTrack(seed, maxTries = 100) {
    const rng = new Mulberry32(seed);
    let center = null;
    for (let t = 0; t < maxTries; t++) {
      center = resample(spline(controlPoints(rng)), N_POINTS);
      if (minTurnRadius(center) >= MIN_TURN_RADIUS) break;
    }
    const n = center.length, tangent = [], left = [], right = [], cumLen = [0];
    for (let i = 0; i < n; i++) {
      const nx = center[(i + 1) % n], pv = center[(i - 1 + n) % n];
      let tx = nx[0] - pv[0], ty = nx[1] - pv[1];
      const l = Math.hypot(tx, ty); tx /= l; ty /= l;
      tangent.push([tx, ty]);
      left.push([center[i][0] - HALF_WIDTH * ty, center[i][1] + HALF_WIDTH * tx]);
      right.push([center[i][0] + HALF_WIDTH * ty, center[i][1] - HALF_WIDTH * tx]);
      const s = Math.hypot(nx[0] - center[i][0], nx[1] - center[i][1]);
      cumLen.push(cumLen[i] + s);
    }
    const segs = [];
    for (const wall of [left, right])
      for (let i = 0; i < n; i++) {
        const a = wall[i], b = wall[(i + 1) % n];
        segs.push([a[0], a[1], b[0], b[1]]);
      }
    return { seed, center, left, right, tangent, cumLen, segs,
             length: cumLen[n], halfWidth: HALF_WIDTH };
  }

  // ------------------------------------------------------------ env.py
  const DT = 0.1, ACCEL = 25.0, DRAG = 0.3, V_MAX = 50.0, TURN_RATE = 2.5, GRIP = 40.0;
  const CAR_RADIUS = 1.5, N_RAYS = 9, RAY_LEN = 60.0, CRASH_PENALTY = 5.0;
  const LAPS_TO_FINISH = 2, MAX_STEPS = 1500, SEARCH_WINDOW = 8;
  const RAY_ANGLES = [];
  for (let i = 0; i < N_RAYS; i++) RAY_ANGLES.push(-Math.PI / 2 + Math.PI * i / (N_RAYS - 1));

  function castRays(x, y, heading, segs) {
    const out = new Array(N_RAYS);
    for (let r = 0; r < N_RAYS; r++) {
      const ang = heading + RAY_ANGLES[r], dx = Math.cos(ang), dy = Math.sin(ang);
      let best = RAY_LEN;
      for (let s = 0; s < segs.length; s++) {
        const g = segs[s];
        const qx = g[0] - x, qy = g[1] - y, ex = g[2] - g[0], ey = g[3] - g[1];
        const denom = dx * ey - dy * ex;
        if (Math.abs(denom) <= 1e-12) continue;
        const t = (qx * ey - qy * ex) / denom, u = (qx * dy - qy * dx) / denom;
        if (t >= 0 && u >= 0 && u <= 1 && t < best) best = t;
      }
      out[r] = best;
    }
    return out;
  }

  function trackPosition(track, x, y, idx) {
    const n = track.center.length;
    let bi = -1, bd = Infinity;
    for (let k = -SEARCH_WINDOW; k <= SEARCH_WINDOW; k++) {
      const c = (((idx + k) % n) + n) % n;
      const d2 = (track.center[c][0] - x) ** 2 + (track.center[c][1] - y) ** 2;
      if (d2 < bd) { bd = d2; bi = c; }
    }
    const rx = x - track.center[bi][0], ry = y - track.center[bi][1];
    const [tx, ty] = track.tangent[bi];
    return { i: bi, s: track.cumLen[bi] + (rx * tx + ry * ty), lateral: tx * ry - ty * rx };
  }

  function Car(track, start = 0) {
    this.track = track;
    this.x = track.center[start][0]; this.y = track.center[start][1];
    this.heading = Math.atan2(track.tangent[start][1], track.tangent[start][0]);
    this.speed = 0; this.idx = start; this.s = track.cumLen[start];
    this.progress = 0; this.steps = 0; this.crashed = false; this.finished = false;
    this.trail = [];
  }
  Car.prototype.rays = function () { return castRays(this.x, this.y, this.heading, this.track.segs); };
  Car.prototype.obs = function () {
    const r = this.rays().map((d) => d / RAY_LEN);
    r.push(this.speed / V_MAX);
    return r;
  };
  Car.prototype.step = function (action) {
    const steer = Math.max(-1, Math.min(1, action[0]));
    const throttle = Math.max(-1, Math.min(1, action[1]));
    this.speed = Math.max(0, Math.min(V_MAX, this.speed + (throttle * ACCEL - DRAG * this.speed) * DT));
    const maxTurn = Math.min(TURN_RATE, GRIP / Math.max(this.speed, 1e-6));
    this.heading += steer * maxTurn * DT;
    this.x += this.speed * Math.cos(this.heading) * DT;
    this.y += this.speed * Math.sin(this.heading) * DT;
    this.steps += 1;
    const tr = this.track, p = trackPosition(tr, this.x, this.y, this.idx);
    let ds = p.s - this.s;
    if (ds < -tr.length / 2) ds += tr.length; else if (ds > tr.length / 2) ds -= tr.length;
    this.idx = p.i; this.s = p.s; this.progress += ds;
    let reward = ds / (V_MAX * DT), done = false;
    if (Math.abs(p.lateral) > tr.halfWidth - CAR_RADIUS) { reward -= CRASH_PENALTY; this.crashed = done = true; }
    else if (this.progress >= LAPS_TO_FINISH * tr.length) { this.finished = done = true; }
    else if (this.steps >= MAX_STEPS) { done = true; }
    this.trail.push([this.x, this.y, this.speed]);
    return { reward, done, laps: this.progress / tr.length };
  };

  // ------------------------------------------------------- policies.py
  function Policy(data) {
    this.mean = data.obs_mean; this.std = data.obs_std; this.clip = data.obs_clip;
    this.layers = data.layers; this.meta = data.meta || {};
  }
  Policy.prototype.act = function (obs) {
    let h = obs.map((v, i) => Math.max(-this.clip, Math.min(this.clip, (v - this.mean[i]) / this.std[i])));
    for (let k = 0; k < this.layers.length; k++) {
      const { W, b } = this.layers[k], out = new Array(W.length);
      for (let o = 0; o < W.length; o++) {
        let s = b[o];
        for (let i = 0; i < h.length; i++) s += W[o][i] * h[i];
        out[o] = k < this.layers.length - 1 ? Math.tanh(s) : s;
      }
      h = out;
    }
    return h;
  };

  return { Mulberry32, makeTrack, castRays, trackPosition, Car, Policy,
           constants: { DT, V_MAX, N_RAYS, RAY_LEN, RAY_ANGLES, HALF_WIDTH, MAX_STEPS, LAPS_TO_FINISH } };
});
