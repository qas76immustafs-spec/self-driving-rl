/* Interactive demo: draws the simulator from sim.js and drives it with the
 * trained network, the hand-tuned baseline, and (optionally) the keyboard. */
(async function () {
  "use strict";
  const S = window.Sim, C = S.constants;
  const cv = document.getElementById("c"), ctx = cv.getContext("2d");
  const el = (id) => document.getElementById(id);
  const COL = { agent: "#ffb81c", base: "#569cff", you: "#ff6b8b" };

  const index = await (await fetch("policies/index.json")).json();
  const baseline = (await (await fetch("baseline.json")).json()).params;
  const policies = {};
  async function loadPolicy(file) {
    if (!policies[file]) policies[file] = new S.Policy(await (await fetch(file)).json());
    return policies[file];
  }
  for (const s of index) {
    const o = document.createElement("option");
    o.value = s.file;
    o.textContent = s.iter === "best" ? "Fully trained (best)" :
      s.iter === 0 ? "Untrained (random weights)" : `After ${(s.env_steps / 1000).toFixed(0)}k steps of practice`;
    if (s.iter === "best") o.selected = true;
    el("brain").appendChild(o);
  }

  // hand-tuned controller, identical to drivelearn.policies.WallFollower
  function wallFollower(obs) {
    const n = C.N_RAYS, h = Math.floor(n / 2);
    let right = 0, left = 0;
    for (let i = 0; i < h; i++) right += obs[i];
    for (let i = h + 1; i < n; i++) left += obs[i];
    right /= h; left /= n - h - 1;
    const front = obs[h];
    const steer = Math.max(-1, Math.min(1, baseline.gain * (left - right)));
    const thr = front > baseline.fast ? 1 : front > baseline.slow ? baseline.coast : baseline.brake;
    return [steer, thr];
  }

  const keys = {};
  addEventListener("keydown", (e) => {
    keys[e.key.toLowerCase()] = true;
    if (el("raceYou").checked && ["arrowup", "arrowdown", "arrowleft", "arrowright", " "].includes(e.key.toLowerCase()))
      e.preventDefault();
  });
  addEventListener("keyup", (e) => { keys[e.key.toLowerCase()] = false; });
  function human() {
    const l = keys.arrowleft || keys.a, r = keys.arrowright || keys.d;
    const u = keys.arrowup || keys.w, d = keys.arrowdown || keys.s;
    return [(l ? 1 : 0) - (r ? 1 : 0), u ? 1 : d ? -1 : 0];
  }

  let track, racers = [], view, acc = 0, seed = 1000055;

  async function setup() {
    track = S.makeTrack(seed);
    const pol = await loadPolicy(el("brain").value);
    racers = [{ name: "RL agent", color: COL.agent, car: new S.Car(track), ctl: (o) => pol.act(o), rays: true }];
    if (el("raceBase").checked)
      racers.push({ name: "Hand-tuned rules", color: COL.base, car: new S.Car(track), ctl: wallFollower });
    if (el("raceYou").checked)
      racers.push({ name: "You", color: COL.you, car: new S.Car(track), ctl: human, waitForKey: true });
    view = fit(track);
    acc = 0;
  }

  function fit(tr) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of tr.left.concat(tr.right)) {
      x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
    }
    const pad = 30, s = Math.min((cv.width - 2 * pad) / (x1 - x0), (cv.height - 2 * pad) / (y1 - y0));
    const cx = cv.width / 2 - s * (x0 + x1) / 2, cy = cv.height / 2 + s * (y0 + y1) / 2;
    return (p) => [cx + s * p[0], cy - s * p[1]];
  }

  function area(poly) {
    let a = 0;
    for (let i = 0; i < poly.length; i++) {
      const p = poly[i], q = poly[(i + 1) % poly.length];
      a += p[0] * q[1] - q[0] * p[1];
    }
    return Math.abs(a / 2);
  }
  function path(poly) {
    ctx.beginPath();
    poly.forEach((p, i) => { const [x, y] = view(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.closePath();
  }

  function draw() {
    ctx.fillStyle = "#0e1117"; ctx.fillRect(0, 0, cv.width, cv.height);
    const [outer, inner] = area(track.left) > area(track.right) ? [track.left, track.right] : [track.right, track.left];
    path(outer); ctx.fillStyle = "#2c313c"; ctx.fill();
    path(inner); ctx.fillStyle = "#0e1117"; ctx.fill();
    ctx.strokeStyle = "#e6e8ee"; ctx.lineWidth = 2;
    path(outer); ctx.stroke(); path(inner); ctx.stroke();
    const a = view(track.left[0]), b = view(track.right[0]);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 5; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();

    for (const r of racers) {
      const car = r.car, t = car.trail;
      ctx.lineWidth = 3;
      for (let i = Math.max(1, t.length - 120); i < t.length; i++) {
        ctx.strokeStyle = r.color; ctx.globalAlpha = 0.25 + 0.75 * (t[i][2] / C.V_MAX);
        ctx.beginPath(); ctx.moveTo(...view(t[i - 1])); ctx.lineTo(...view(t[i])); ctx.stroke();
      }
      ctx.globalAlpha = 1;
      if (r.rays && el("showRays").checked && !car.crashed && !car.finished) {
        const rays = car.rays();
        ctx.strokeStyle = "rgba(120,255,170,.7)"; ctx.fillStyle = "rgb(120,255,170)"; ctx.lineWidth = 1;
        rays.forEach((d, i) => {
          const ang = car.heading + C.RAY_ANGLES[i];
          const e = view([car.x + d * Math.cos(ang), car.y + d * Math.sin(ang)]);
          ctx.beginPath(); ctx.moveTo(...view([car.x, car.y])); ctx.lineTo(...e); ctx.stroke();
          ctx.beginPath(); ctx.arc(e[0], e[1], 3, 0, 7); ctx.fill();
        });
      }
      const L = 4.2, W = 2.2, c = Math.cos(car.heading), s = Math.sin(car.heading);
      ctx.beginPath();
      [[L, W], [L, -W], [-L, -W], [-L, W]].forEach(([px, py], i) => {
        const p = view([car.x + px * c - py * s, car.y + px * s + py * c]);
        i ? ctx.lineTo(...p) : ctx.moveTo(...p);
      });
      ctx.closePath(); ctx.fillStyle = car.crashed ? "#ff5a5a" : r.color; ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke();
    }
  }

  function stats() {
    el("stats").innerHTML = racers.map((r) => {
      const c = r.car;
      const status = c.crashed ? "crashed" : c.finished ? `finished ${(c.steps * C.DT).toFixed(1)} s`
        : r.waitForKey && c.steps === 0 ? "press ↑ to start"
        : `lap ${Math.min(Math.floor(c.progress / track.length) + 1, C.LAPS_TO_FINISH)}/${C.LAPS_TO_FINISH} · ${(c.steps * C.DT).toFixed(1)} s`;
      return `<div><span><span class="dot" style="background:${r.color}"></span>${r.name}</span><span>${status}</span></div>`;
    }).join("") + `<div><span>Track seed</span><span>${seed}</span></div>`;
  }

  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    acc += dt * Number(el("speed").value);
    while (acc >= C.DT) {
      acc -= C.DT;
      for (const r of racers) {
        const c = r.car;
        if (c.crashed || c.finished || c.steps >= C.MAX_STEPS) continue;
        const act = r.ctl(c.obs());
        if (r.waitForKey && c.steps === 0 && act[1] <= 0) continue;
        c.step(act);
      }
    }
    draw(); stats();
    requestAnimationFrame(frame);
  }

  el("newTrack").onclick = () => { seed = 1 + Math.floor(Math.random() * 2e9); setup(); };
  el("restart").onclick = setup;
  for (const id of ["brain", "raceBase", "raceYou"]) el(id).onchange = setup;
  await setup();
  requestAnimationFrame(frame);
})();
