// Duck13 assembly bench: drag a part to its place, it goes in the way the real one does.
// Units are mm, z is up. Every part's mesh is stored where it ends up in the finished robot;
// "offset" is how far it currently is from there.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);

const MATS = {
  cream: ['#f1e7d2', .62, 0], graphite: ['#3b4148', .6, 0], orange: ['#f0852d', .58, 0], bush: ['#cfd6dc', .6, 0],
  servo: ['#1d1f23', .5, 0], servoblue: ['#2b62c9', .38, 0], label: ['#c9a24a', .5, .1], silver: ['#c9ced3', .32, .9], steel: ['#9aa1a8', .35, .85],
  gold: ['#d9b04a', .32, .9], white: ['#f4f4f1', .5, 0], black: ['#17181a', .55, 0], red: ['#cf3b34', .5, 0], yellow: ['#e4bb32', .5, 0],
  orange2: ['#e08a2e', .5, 0], pcbblue: ['#1f55a5', .5, 0], pcbdark: ['#20262d', .5, 0], pcbgreen: ['#1f7a4b', .5, 0], cell: ['#3f9d8f', .4, 0],
  foam: ['#8a8f94', .95, 0], terminal: ['#2f8a5b', .5, 0], glass: ['#0b1016', .12, .1], screen: ['#63e6ee', .4, 0],
};
const KIND = { printed: 'Printed', servo: 'Bought', horn: 'Bought', board: 'Bought', small: 'Printed' };
const FAST = { nut: 'M3 nut', washer: 'M3 washer', S2x8: "servo's own screw" };
const fastName = (k) => FAST[k] || k.replace('x', ' × ');

function start(saved) {
  const D = window.DUCK;
  const { comps, steps, groups } = D;
  const ids = Object.keys(comps);

  // ---------------------------------------------------------------- state
  let S = { mode: 'guided', step: 0, free: [], filter: 'all' };
  const load = () => { try { return JSON.parse(localStorage.getItem('duck13-bench')); } catch { return null; } };
  const init = saved && saved.mode ? saved : load();
  if (init) S = { ...S, ...init, step: Math.min(init.step | 0, steps.length), free: (init.free || []).filter((c) => comps[c]) };
  const save = () => { try { localStorage.setItem('duck13-bench', JSON.stringify(S)); } catch { /* private window */ } };
  window.claude?.hot?.snapshot?.(() => S);

  const stepOf = {};                                          // part -> the step that brings it
  steps.forEach((s, i) => s.ids.forEach((c) => { stepOf[c] = i; }));
  const joinOf = {};                                          // group -> the step that fits it
  steps.forEach((s, i) => { if (s.join) joinOf[s.join] = i; });
  const chain = (c) => { const o = []; for (let g = comps[c].sub; g; g = groups[g].parent) o.push(g); return o; };
  const members = (g) => ids.filter((c) => chain(c).includes(g));
  // screws travel with one part: the step's own, or the nearest part of the group it fits
  const gap = (c, p) => Math.min(...comps[c].meshes.map((m) => new THREE.Box3(V(m.lo), V(m.hi)).distanceToPoint(p)));
  const carrier = steps.map((s) => (s.join ? members(s.join).filter((c) => comps[c].kind === 'printed').sort((a, b) => gap(a, V(s.screws[0]?.p || [0, 0, 0])) - gap(b, V(s.screws[0]?.p || [0, 0, 0])))[0] : s.ids[0]));
  const sections = [];
  steps.forEach((s, i) => { const l = sections.at(-1); if (l?.name === s.section) l.end = i + 1; else sections.push({ name: s.section, start: i, end: i + 1 }); });

  const isIn = (c) => (S.mode === 'guided' ? stepOf[c] < S.step : S.free.includes(c));
  const screwsIn = (i) => (S.mode === 'guided' ? i < S.step
    : (steps[i].join ? isIn(carrier[i]) && isIn(nearest(i)) : isIn(steps[i].ids[0])));
  const nearestCache = {};
  function nearest(i) {                                       // free build: the part that a group is fitted to
    if (nearestCache[i]) return nearestCache[i];
    const p = V(steps[i].screws[0]?.p || [0, 0, 0]), own = new Set(members(steps[i].join));
    let best = carrier[i], bd = 1e9;
    for (const c of ids) if (!own.has(c) && stepOf[c] < i) { const d = box(c).distanceToPoint(p); if (d < bd) { bd = d; best = c; } }
    return (nearestCache[i] = best);
  }
  function restOffset(c, at = S.step) {                        // where a fitted part stands right now
    const o = new THREE.Vector3();
    if (S.mode === 'guided') for (const g of chain(c)) if (joinOf[g] >= at) o.add(V(groups[g].park));
    return o;
  }

  // ---------------------------------------------------------------- scene
  const canvas = $('#view');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = .95;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  const scene = new THREE.Scene();
  const pm = new THREE.PMREMGenerator(renderer);
  scene.environment = pm.fromScene(new RoomEnvironment(), .04).texture;
  scene.environmentIntensity = 1;
  const camera = new THREE.PerspectiveCamera(32, 1, 5, 6000);
  camera.up.set(0, 0, 1);
  camera.position.set(900, 620, 620);
  const sun = new THREE.DirectionalLight('#fff', 1.7);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.radius = 5;
  sun.shadow.normalBias = .6;
  Object.assign(sun.shadow.camera, { left: -420, right: 420, top: 420, bottom: -420, near: 50, far: 2000 });
  scene.add(sun, sun.target);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = !calm;
  controls.dampingFactor = .12;
  controls.minDistance = 90;
  controls.maxDistance = 2600;
  controls.zoomToCursor = true;

  // ---------------------------------------------------------------- meshes
  const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
  function geometry(m) {                                       // smooth where the surface is smooth, sharp at edges
    const q = new Uint16Array(bytes(m.v)), f = m.w ? new Uint32Array(bytes(m.f)) : new Uint16Array(bytes(m.f));
    const n = m.n, P = new Float32Array(n * 3), k = [0, 1, 2].map((i) => (m.hi[i] - m.lo[i]) / 65535);
    for (let i = 0; i < n * 3; i++) P[i] = m.lo[i % 3] + q[i] * k[i % 3];
    const nf = f.length / 3, N = new Float32Array(nf * 3), A = new Float32Array(nf);
    const first = new Uint32Array(n + 1);
    for (let t = 0; t < nf; t++) {
      const [a, b, c] = [f[3 * t] * 3, f[3 * t + 1] * 3, f[3 * t + 2] * 3];
      const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx, l = Math.hypot(x, y, z) || 1;
      N[3 * t] = x / l; N[3 * t + 1] = y / l; N[3 * t + 2] = z / l; A[t] = l;
      for (let j = 0; j < 3; j++) first[f[3 * t + j] + 1]++;
    }
    for (let i = 0; i < n; i++) first[i + 1] += first[i];
    const fill = first.slice(), adj = new Uint32Array(f.length);
    for (let i = 0; i < f.length; i++) adj[fill[f[i]]++] = (i / 3) | 0;
    const op = new Float32Array(f.length * 3), on = new Float32Array(f.length * 3);
    for (let i = 0; i < f.length; i++) {
      const v = f[i], t = (i / 3) | 0, nx = N[3 * t], ny = N[3 * t + 1], nz = N[3 * t + 2];
      let x = 0, y = 0, z = 0;
      for (let j = first[v]; j < first[v + 1]; j++) {
        const o = adj[j];
        if (N[3 * o] * nx + N[3 * o + 1] * ny + N[3 * o + 2] * nz > .82) { x += N[3 * o] * A[o]; y += N[3 * o + 1] * A[o]; z += N[3 * o + 2] * A[o]; }
      }
      const l = Math.hypot(x, y, z) || 1;
      op.set([P[3 * v], P[3 * v + 1], P[3 * v + 2]], 3 * i);
      on.set([x / l, y / l, z / l], 3 * i);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(op, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(on, 3));
    return g;
  }
  const mats = {};
  const mat = (n) => mats[n] || (mats[n] = new THREE.MeshStandardMaterial({
    color: MATS[n][0], roughness: MATS[n][1], metalness: MATS[n][2], ...(n === 'screen' ? { emissive: '#39c9d6', emissiveIntensity: .9 } : {}) }));
  const boxes = {};
  const box = (c) => boxes[c] || (boxes[c] = comps[c].meshes.reduce((b, m) => b.union(new THREE.Box3(V(m.lo), V(m.hi))), new THREE.Box3()));
  const centre = (c) => box(c).getCenter(new THREE.Vector3());

  const nodes = {};
  function node(c) {
    if (nodes[c]) return nodes[c];
    const g = new THREE.Group();
    g.name = c;
    for (const m of comps[c].meshes) {
      const o = new THREE.Mesh(geometry(m), mat(m.m));
      o.castShadow = o.receiveShadow = true;
      o.userData.c = c;
      g.add(o);
    }
    g.visible = false;
    scene.add(g);
    return (nodes[c] = g);
  }

  // ---------------------------------------------------------------- fasteners
  const fastGeo = {};
  function fastener(k) {                                       // along +z: the direction it is driven in; z = 0 is the head's seat
    const dark = new THREE.MeshStandardMaterial({ color: '#2a2d31', roughness: .4, metalness: .7 });
    if (!fastGeo[k]) {
      const parts = [], cyl = (r, h, z, seg = 20) => { const g = new THREE.CylinderGeometry(r, r, h, seg); g.rotateX(Math.PI / 2); g.translate(0, 0, z + h / 2); return g; };
      if (k === 'nut') { const s = new THREE.Shape(); for (let i = 0; i < 6; i++) s[i ? 'lineTo' : 'moveTo'](3.17 * Math.cos(i * Math.PI / 3), 3.17 * Math.sin(i * Math.PI / 3)); s.holes.push(new THREE.Path().absarc(0, 0, 1.5, 0, Math.PI * 2)); parts.push(new THREE.ExtrudeGeometry(s, { depth: 2.4, bevelEnabled: false })); }
      else if (k === 'washer') { const s = new THREE.Shape().absarc(0, 0, 3.5, 0, Math.PI * 2); s.holes.push(new THREE.Path().absarc(0, 0, 1.6, 0, Math.PI * 2)); parts.push(new THREE.ExtrudeGeometry(s, { depth: .5, bevelEnabled: false, curveSegments: 20 })); }
      else {
        const big = k[0] === 'M' && k[1] === '3', L = +k.split('x')[1], r = big ? 2.85 : 1.9, h = big ? 1.65 : 1.5;
        parts.push(cyl(r, h, -h), cyl(big ? 1.45 : .95, L, 0), cyl(big ? 1.15 : .8, .06, -h - .05, big ? 6 : 4));
      }
      fastGeo[k] = parts;
    }
    const steel = mat('steel'), g = new THREE.Group();
    fastGeo[k].forEach((q, i) => { const m = new THREE.Mesh(q, i === 2 ? dark : steel); m.castShadow = true; m.raycast = () => {}; g.add(m); });
    return g;
  }
  const screwNodes = {};
  function screwsOf(i) {
    if (screwNodes[i]) return screwNodes[i];
    const Zp = new THREE.Vector3(0, 0, 1);
    return (screwNodes[i] = steps[i].screws.map((s) => {
      const g = fastener(s.k), d = V(s.d);
      g.quaternion.setFromUnitVectors(Zp, d);
      g.position.copy(V(s.p));
      g.userData = { p: V(s.p), d, q: g.quaternion.clone() };
      g.visible = false;
      node(carrier[i]).add(g);
      return g;
    }));
  }

  // ---------------------------------------------------------------- the ghost: where the next part goes
  const ghostMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: .3, depthWrite: false });
  const ghostFront = new THREE.MeshBasicMaterial({ transparent: true, opacity: .16, depthWrite: false, depthTest: false });
  const ghost = new THREE.Group();
  scene.add(ghost);
  function setGhost(list, offsetOf) {
    ghost.clear();
    for (const c of list) for (const m of node(c).children) if (m.isMesh) for (const mt of [ghostMat, ghostFront]) {
      const o = new THREE.Mesh(m.geometry, mt);
      o.position.copy(offsetOf(c));
      o.raycast = () => {};
      ghost.add(o);
    }
  }

  // ---------------------------------------------------------------- floor
  const all = ids.reduce((b, c) => b.union(box(c)), new THREE.Box3());
  const mid = all.getCenter(new THREE.Vector3());
  const floor = new THREE.Mesh(new THREE.CircleGeometry(900, 64), new THREE.ShadowMaterial({ opacity: .16 }));
  floor.position.set(mid.x, 0, all.min.z - .5);
  floor.receiveShadow = true;
  floor.raycast = () => {};
  scene.add(floor);
  sun.target.position.copy(mid);
  sun.position.copy(mid).add(new THREE.Vector3(380, 300, 760));

  // ---------------------------------------------------------------- tweens
  const tweens = new Set();
  const ease = (t) => (t < .5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
  function tween(ms, fn, delay = 0) {
    return new Promise((res) => {
      if (calm || ms <= 0) { fn(1); res(); return; }
      const t = { t0: performance.now() + delay, ms, fn, res };
      tweens.add(t);
    });
  }
  let need = true;
  const draw = () => { need = true; };
  controls.addEventListener('change', draw);
  let camTween = 0, explode = 0, busy = false, playing = false, solo = null, chosen = null, serial = 0;
  let last = 0;
  function frame(now) { requestAnimationFrame(frame); tick(now); }
  setInterval(() => { if (tweens.size && performance.now() - last > 250) tick(performance.now()); }, 120);   // page in the background
  function tick(now) {
    last = now;
    for (const t of [...tweens]) {
      const k = Math.min(1, (now - t.t0) / t.ms);
      if (k < 0) continue;
      t.fn(ease(k));
      need = true;
      if (k >= 1) { tweens.delete(t); t.res(); }
    }
    if (ghost.children.length && !calm) { const a = .5 + .5 * Math.sin(now / 420); ghostMat.opacity = .2 + .2 * a + (near ? .25 : 0); ghostFront.opacity = .08 + .1 * a + (near ? .12 : 0); need = true; }
    controls.update();
    if (need) { need = false; renderer.render(scene, camera); }
  }

  function look(b, dir, ms = 700) {                            // frame a box from a direction, free of the panels
    const c = b.getCenter(new THREE.Vector3()), r = Math.max(48, b.getSize(new THREE.Vector3()).length() / 2);
    const half = Math.tan(camera.fov * Math.PI / 360) * Math.min(freeArea().h / canvas.clientHeight, freeArea().w / canvas.clientHeight);
    const p1 = c.clone().addScaledVector(dir.clone().normalize(), r / half * 1.0);
    const p0 = camera.position.clone(), t0 = controls.target.clone(), my = ++camTween;
    const r0 = p0.clone().sub(t0), r1 = p1.clone().sub(c), s0 = new THREE.Spherical().setFromVector3(new THREE.Vector3(r0.x, r0.z, -r0.y)), s1 = new THREE.Spherical().setFromVector3(new THREE.Vector3(r1.x, r1.z, -r1.y));
    let dt = s1.theta - s0.theta; dt -= Math.round(dt / (2 * Math.PI)) * 2 * Math.PI;
    return tween(ms, (k) => {
      if (my !== camTween) return;
      const s = new THREE.Spherical(s0.radius + (s1.radius - s0.radius) * k, s0.phi + (s1.phi - s0.phi) * k, s0.theta + dt * k), v = new THREE.Vector3().setFromSpherical(s);
      controls.target.lerpVectors(t0, c, k);
      camera.position.set(v.x, -v.z, v.y).add(controls.target);
      draw();
    });
  }
  controls.addEventListener('start', () => { camTween++; });

  const bench = (c, at = S.step) => (S.mode === 'guided' ? chain(c).filter((g) => joinOf[g] >= at).join() : '');
  function viewStep(ms) {                                      // look at the place where the next part goes
    if (S.mode !== 'guided' || S.step >= steps.length) return look(shown(), new THREE.Vector3(1, .62, .42), ms);
    const s = steps[S.step], b = new THREE.Box3(), list = s.join ? members(s.join) : s.ids, parkAfter = S.step + (s.join ? 1 : 0);
    const own = new THREE.Box3();
    for (const c of list) own.union(box(c).clone().translate(restOffset(c, parkAfter)));
    b.copy(own).union(own.clone().translate(V(s.path[0]).multiplyScalar(s.join ? .8 : .45)));
    const around = own.clone().expandByScalar(own.getSize(new THREE.Vector3()).length() < 60 ? 45 : 25);
    const d = V(s.path[0]), side = Math.sign(own.getCenter(new THREE.Vector3()).y) || 1;
    const dir = Math.abs(d.x) > Math.abs(d.y) + Math.abs(d.z) ? new THREE.Vector3(Math.sign(d.x) * .75, .8, .4)
      : Math.abs(d.y) > Math.abs(d.z) ? new THREE.Vector3(.75, Math.sign(d.y), .4) : new THREE.Vector3(1, .7 * side, d.z < 0 ? -.35 : .62);
    return look(b.union(around), dir, ms);
  }
  function shown() {
    const b = new THREE.Box3();
    for (const c of ids) if (nodes[c]?.visible) b.union(box(c).clone().translate(nodes[c].position));
    return b.isEmpty() ? all.clone() : b;
  }

  // ---------------------------------------------------------------- put the scene in line with the state
  const loose = new Map();                                     // parts taken out of the tray and laid down
  function explodeOffset(c) {
    const o = new THREE.Vector3();
    if (!explode) return o;
    const add = (p, l) => { const v = V(p); if (v.length()) o.addScaledVector(v.normalize(), l * explode); };
    const s = steps[stepOf[c]];
    add(s.path[0], comps[c].kind === 'small' || comps[c].kind === 'horn' ? 38 : 70);
    if (S.mode === 'free' || S.step >= steps.length) for (const g of chain(c)) add(steps[joinOf[g]].path[0], g.endsWith('_leg') ? 130 : 85);
    if (/^(neck|bush_neck|sv_head|horn_head|head|bush_head|ear|face|comp_oled|comp_esp32cam)/.test(c)) o.z += 95 * explode;
    if (/^(head_|ear|face|comp_oled|comp_esp32cam)/.test(c) && c !== 'head_mount') o.z += 95 * explode;
    return o;
  }
  function sync() {
    for (const c of ids) {
      const on = isIn(c), lay = loose.get(c);
      if (!on && !lay && !nodes[c]) continue;
      const g = node(c);
      g.visible = on || !!lay;
      if (solo && solo !== c) g.visible = false;
      g.position.copy(on ? restOffset(c).add(explodeOffset(c)) : lay || g.position);
    }
    steps.forEach((s, i) => { const on = screwsIn(i); if (on || screwNodes[i]) for (const g of screwsOf(i)) { g.visible = on; g.position.copy(g.userData.p).addScaledVector(g.userData.d, -28 * explode); g.quaternion.copy(g.userData.q); } });
    showGhost();
    draw();
  }
  function showGhost() {
    if (S.mode === 'guided' && S.step < steps.length && !explode && !solo && !busy) {
      const s = steps[S.step];
      setGhost(s.join ? members(s.join) : s.ids, (c) => restOffset(c, S.step + (s.join ? 1 : 0)));
    } else ghost.clear();
  }

  // ---------------------------------------------------------------- fit a step
  async function fit(i, speed = 1) {
    const s = steps[i], my = serial;
    const list = s.join ? members(s.join) : s.ids;
    busy = true;
    ghost.clear();
    const end = Object.fromEntries(list.map((c) => [c, restOffset(c, s.join ? i + 1 : i)]));
    const lead = list[0], from = list.map((c) => {
      const g = node(c);
      if (!g.visible) g.position.copy(end[c]).add(V(s.path[0]).multiplyScalar(s.join ? 1 : Math.min(1, 80 / V(s.path[0]).length())));
      g.visible = true;
      return g.position.clone().sub(end[c]);
    });
    const way = s.path.map(V);
    if (!s.join && way[0].length() > 55) way[0].multiplyScalar(way.length > 2 ? 1 : 55 / way[0].length());
    if (from[0].distanceTo(way[0]) < 3) way.shift();
    let a = from[0].clone();
    const move = (v) => list.forEach((c) => { node(c).position.copy(end[c]).add(v); });
    for (const w of way) {
      const L = a.distanceTo(w), p = a.clone();
      await tween(Math.min(900, 160 + L * 5) / speed, (k) => { if (my === serial) move(p.clone().lerp(w, k)); });
      if (my !== serial) return false;
      a = w;
    }
    await Promise.all(screwsOf(i).map((g, n) => {
      const u = g.userData, spin = new THREE.Quaternion(), ax = new THREE.Vector3(0, 0, 1), small = u.d;
      g.visible = false;
      return tween(420 / speed, (k) => {
        if (my !== serial) return;
        g.visible = true;
        g.position.copy(u.p).addScaledVector(small, -34 * (1 - k));
        g.quaternion.copy(u.q).multiply(spin.setFromAxisAngle(ax, (1 - k) * 14));
      }, n * 55 / speed);
    }));
    if (my !== serial) return false;
    list.forEach((c) => loose.delete(c));
    busy = false;
    return true;
  }
  async function doStep(speed = 1) {
    if (busy || S.step >= steps.length) return;
    if (explode) setExplode(0);
    if (solo) endSolo();
    const i = S.step;
    if (!await fit(i, speed)) return;
    S.step = i + 1;
    after();
  }
  async function doFree(c) {
    const my = ++serial, g = node(c), p0 = g.visible ? g.position.clone() : V(steps[stepOf[c]].path[0]).normalize().multiplyScalar(90);
    g.visible = true;
    await tween(420, (k) => { if (my === serial) g.position.copy(p0).multiplyScalar(1 - k); });
    loose.delete(c);
    if (!S.free.includes(c)) S.free.push(c);
    if (S.free.length === ids.length) say('That is every part. Pull the slider to see how it comes apart.');
    after(false);
  }
  function after(move = true) {
    save();
    sync();
    paint();
    if (move) viewStep();
  }
  function stop() { playing = false; serial++; busy = false; tweens.clear(); }

  // ---------------------------------------------------------------- dragging
  const ray = new THREE.Raycaster(), ptr = new THREE.Vector2(), plane = new THREE.Plane();
  let drag = null, near = false;
  const aim = (e) => { const r = canvas.getBoundingClientRect(); ptr.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1); ray.setFromCamera(ptr, camera); };
  const onScreen = (v) => { const r = canvas.getBoundingClientRect(), q = v.clone().project(camera); return [r.left + (q.x + 1) / 2 * r.width, r.top + (1 - q.y) / 2 * r.height]; };
  function pick(e) {
    aim(e);
    const h = ray.intersectObjects(Object.values(nodes).filter((g) => g.visible), true)[0];
    return h ? { c: h.object.userData.c, at: h.point } : null;
  }
  function goal(list) {                                        // where this part belongs, if it can go there now
    const s = steps[S.step];
    if (S.mode === 'free') return new THREE.Vector3();
    if (s && (s.join ? list.length > 1 || members(s.join).includes(list[0]) : s.ids.includes(list[0]))) return restOffset(list[0], S.step + (s.join ? 1 : 0));
    return null;
  }
  function begin(list, e, at) {
    if (explode) setExplode(0);
    if (solo) endSolo();
    const c = list[0], g = node(c), dir = camera.getWorldDirection(new THREE.Vector3()), tgt = goal(list);
    const cen = list.reduce((b, k) => b.union(box(k)), new THREE.Box3()).getCenter(new THREE.Vector3());
    const through = at || (tgt ? cen.clone().add(tgt) : controls.target.clone());
    plane.setFromNormalAndCoplanarPoint(dir, through);
    drag = { list, id: e.pointerId, cen, tgt, base: list.map((k) => node(k).position.clone().sub(g.position)), grab: at ? at.clone().sub(cen).sub(g.position) : new THREE.Vector3(), was: at ? list.map((k) => node(k).position.clone()) : null };
    controls.enabled = false;
    document.body.classList.add('dragging');
    list.forEach((k) => { node(k).visible = true; });
    move(e);
  }
  function move(e) {
    if (!drag) return;
    aim(e);
    const h = ray.ray.intersectPlane(plane, new THREE.Vector3());
    if (!h) return;
    const p = h.sub(drag.grab).sub(drag.cen);
    drag.list.forEach((k, i) => node(k).position.copy(p).add(drag.base[i]));
    near = false;
    if (drag.tgt) {
      const [ax, ay] = onScreen(drag.cen.clone().add(p)), [bx, by] = onScreen(drag.cen.clone().add(drag.tgt));
      const d = Math.hypot(ax - bx, ay - by);
      near = d < 90;
      if (d < 26) { drop(e); return; }
    }
    $('#tray').classList.toggle('take', inTray(e));
    draw();
  }
  const inTray = (e) => { const r = $('#tray').getBoundingClientRect(); return e.clientX > r.left && e.clientX < r.right && e.clientY > r.top && e.clientY < r.bottom; };
  function drop(e) {
    const d = drag;
    drag = null;
    controls.enabled = true;
    document.body.classList.remove('dragging');
    $('#tray').classList.remove('take');
    const hit = near;
    near = false;
    if (!d) return;
    const c = d.list[0];
    if (hit && !(e && inTray(e) && !d.was)) { S.mode === 'free' ? doFree(c) : doStep(); return; }
    if (d.list.length > 1 || (d.was && isIn(c))) { sync(); return; }          // a group goes back to its bench
    if (e && inTray(e)) { loose.delete(c); node(c).visible = false; sync(); paint(); return; }
    loose.set(c, node(c).position.clone());
    if (S.mode === 'guided' && stepOf[c] !== S.step) {
      const [ax, ay] = onScreen(d.cen.clone().add(node(c).position)), t = d.cen.clone().add(restOffset(c)), [bx, by] = onScreen(t);
      say(Math.hypot(ax - bx, ay - by) < 90 ? `Not yet. Step ${S.step + 1} comes first: ${steps[S.step].title.toLowerCase()}.` : `Laid down. ${comps[c].name} is fitted in step ${stepOf[c] + 1}.`);
    }
    sync();
    paint();
  }
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button || busy || drag) return;
    const h = pick(e);
    canvas._down = [e.clientX, e.clientY, h?.c];
    if (!h) return;
    const s = steps[S.step];
    if (loose.has(h.c)) start2(e, [h.c], h.at);
    else if (S.mode === 'guided' && s?.join && !explode && members(s.join).includes(h.c)) start2(e, members(s.join), h.at);
    else if (S.mode === 'free' && !explode && e.shiftKey) { S.free = S.free.filter((k) => k !== h.c); loose.set(h.c, node(h.c).position.clone()); start2(e, [h.c], h.at); }
  }, true);
  function start2(e, list, at) { e.stopImmediatePropagation(); try { canvas.setPointerCapture(e.pointerId); } catch { /* gone */ } begin(list, e, at); }
  addEventListener('pointermove', (e) => { if (drag && e.pointerId === drag.id) move(e); });
  addEventListener('pointerup', (e) => { if (drag && e.pointerId === drag.id) drop(e); });
  addEventListener('pointercancel', (e) => { if (drag && e.pointerId === drag.id) { near = false; drop(null); } });
  canvas.addEventListener('pointerup', (e) => {
    const d = canvas._down;
    if (d && Math.hypot(e.clientX - d[0], e.clientY - d[1]) < 5) choose(d[2] || null);
    canvas._down = null;
  });

  // ---------------------------------------------------------------- panels
  let sayT;
  function say(t) { const n = $('#say'); n.textContent = t; n.style.bottom = `${$('#tools').offsetHeight + 28}px`; n.classList.add('on'); clearTimeout(sayT); sayT = setTimeout(() => n.classList.remove('on'), 4200); }

  // small pictures of the parts, drawn a few at a time
  let tiny;
  function picture(c, cv) {
    if (!tiny) {
      const r = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
      r.setSize(176, 132, false);
      r.toneMapping = THREE.NeutralToneMapping;
      const sc = new THREE.Scene();
      sc.environment = new THREE.PMREMGenerator(r).fromScene(new RoomEnvironment(), .04).texture;
      const l = new THREE.DirectionalLight('#fff', 1.6); l.position.set(3, 2, 6); sc.add(l);
      const cam = new THREE.PerspectiveCamera(24, 4 / 3, 1, 5000); cam.up.set(0, 0, 1);
      r.toneMappingExposure = .72;
      tiny = { r, sc, cam };
    }
    const g = new THREE.Group();
    for (const m of node(c).children) if (m.isMesh) g.add(new THREE.Mesh(m.geometry, m.material));
    const cen = centre(c), R = box(c).getSize(new THREE.Vector3()).length() / 2;
    tiny.cam.position.copy(cen).add(new THREE.Vector3(1, .8, .75).normalize().multiplyScalar(R / Math.sin(12 * Math.PI / 180) * .93));
    tiny.cam.lookAt(cen);
    tiny.sc.add(g);
    tiny.r.render(tiny.sc, tiny.cam);
    tiny.sc.remove(g);
    cv.getContext('2d').drawImage(tiny.r.domElement, 0, 0);
  }
  const drawn = new Map(), todo = [];                         // each picture is drawn once and kept
  let drawing = 0;
  function show(cv) {
    const old = drawn.get(cv.dataset.c);
    if (old) { cv.getContext('2d').drawImage(old, 0, 0); return; }
    todo.push(cv);
    if (!drawing) drawing = setTimeout(next, 0);
  }
  function next() {
    drawing = 0;
    for (let n = 0; n < 4 && todo.length;) {
      const cv = todo.shift();
      if (!cv.isConnected) continue;
      picture(cv.dataset.c, cv); n++;
      const keep = document.createElement('canvas'); keep.width = cv.width; keep.height = cv.height;
      keep.getContext('2d').drawImage(cv, 0, 0); drawn.set(cv.dataset.c, keep);
    }
    if (todo.length) drawing = setTimeout(next, 0);
  }

  let held = null;                                             // a card under the finger that may become a drag
  addEventListener('pointermove', (e) => {
    if (!held || drag || busy || e.pointerId !== held.id) return;
    const dx = Math.abs(e.clientX - held.x), dy = Math.abs(e.clientY - held.y);
    if (Math.hypot(dx, dy) < 7 || (e.pointerType === 'touch' && (innerWidth > 760 ? dx < dy : dy < dx))) return;
    const h = held;
    held = null;
    h.b._moved = true;
    try { h.b.releasePointerCapture(e.pointerId); } catch { /* not held */ }
    begin([h.c], e);
  });
  for (const n of ['pointerup', 'pointercancel']) addEventListener(n, () => { held = null; });

  const cards = {};
  function card(c) {
    if (cards[c]) return cards[c];
    const b = el('button', 'card'), cv = el('canvas');
    b.type = 'button';
    cv.width = 176; cv.height = 132; cv.dataset.c = c;
    cv.setAttribute('aria-hidden', 'true');
    b.append(cv, el('span', 'n', comps[c].name), el('span', 'k', KIND[comps[c].kind]));
    show(cv);
    b.addEventListener('pointerdown', (e) => { if (!e.button) { held = { c, b, x: e.clientX, y: e.clientY, id: e.pointerId }; b._moved = false; } });
    b.addEventListener('dragstart', (e) => e.preventDefault());
    b.addEventListener('click', () => { if (b._moved) { b._moved = false; return; } choose(c); });
    b.addEventListener('dblclick', () => place(c));
    return (cards[c] = b);
  }
  function place(c) {
    if (busy || isIn(c)) return;
    if (S.mode === 'free') doFree(c);
    else if (stepOf[c] === S.step) doStep();
    else say(`Not yet. Step ${S.step + 1} comes first: ${steps[S.step].title.toLowerCase()}.`);
  }

  function choose(c) {
    chosen = c;
    if (solo && solo !== c) endSolo();
    paintInfo();
  }
  function paintInfo() {
    const p = $('#info');
    p.replaceChildren();
    p.hidden = !chosen;
    if (!chosen) return;
    const c = chosen, k = comps[c], x = el('button', 'x', 'Close');
    x.type = 'button';
    x.onclick = () => choose(null);
    p.append(el('h3', '', k.name), x);
    if (k.info) p.append(el('p', '', k.info));
    const dl = el('dl'), row = (a, b) => { if (b) dl.append(el('dt', '', a), el('dd', '', b)); };
    if (k.file) row('File', k.file);
    if (k.row) { row('Print in', `${k.row.material}, ${k.row.colour}`); row('Weight', `${Math.round(+k.row.solid_g_PLA)} g if solid`); }
    row('Size', k.size.map((v) => Math.round(v * 10) / 10).join(' × ') + ' mm');
    row('Step', `${stepOf[c] + 1}, ${steps[stepOf[c]].section}`);
    p.append(dl);
    const acts = el('div', 'row'), a = el('button', '', solo === c ? 'Show the rest again' : 'Look at it alone');
    a.type = 'button';
    a.onclick = () => {
      if (solo === c) { endSolo(); viewStep(); } else {
        endSolo();
        solo = c;
        if (!isIn(c) && !loose.has(c)) { loose.set(c, new THREE.Vector3()); tmpSolo = c; }
        sync();
        look(box(c).clone().translate(node(c).position), new THREE.Vector3(1, .8, .6));
      }
      paintInfo();
    };
    acts.append(a);
    if (isIn(c) && S.mode === 'free') { const o = el('button', '', 'Take it off'); o.type = 'button'; o.onclick = () => { S.free = S.free.filter((q) => q !== c); after(false); }; acts.append(o); }
    if (!isIn(c)) { const o = el('button', '', 'Place it'); o.type = 'button'; o.onclick = () => { endSolo(); place(c); }; acts.append(o); }
    p.append(acts);
  }
  let tmpSolo = null;
  function endSolo() { solo = null; if (tmpSolo) { loose.delete(tmpSolo); node(tmpSolo).visible = false; tmpSolo = null; } sync(); }

  function paintTray() {
    const box_ = $('#cards'), want = S.filter, keep = box_.scrollTop + box_.scrollLeft;
    const cur = S.mode === 'guided' ? steps[Math.min(S.step, steps.length - 1)].section : null;
    const secs = [...sections].sort((a, b) => (b.name === cur) - (a.name === cur));
    const frag = document.createDocumentFragment();
    let n = 0;
    for (const s of secs) {
      const list = steps.slice(s.start, s.end).flatMap((q) => q.ids).filter((c) => !isIn(c) && !(loose.has(c) && c !== tmpSolo) && (want === 'all' || (want === 'printed') === (KIND[comps[c].kind] === 'Printed')));
      if (!list.length) continue;
      n += list.length;
      frag.append(el('h3', '', s.name));
      const g = el('div', 'grid');
      for (const c of list) { const b = card(c); b.classList.toggle('next', S.mode === 'guided' && stepOf[c] === S.step); b.classList.toggle('sel', c === chosen); g.append(b); }
      frag.append(g);
    }
    if (!n) frag.append(el('p', 'none', S.filter === 'all' ? 'Every part is on the robot.' : 'None left here.'));
    box_.replaceChildren(frag);
    box_.scrollTop = box_.scrollLeft = 0;
    if (S.mode === 'free') { box_.scrollTop = keep; box_.scrollLeft = keep; }
    for (const b of document.querySelectorAll('#filter button')) b.setAttribute('aria-pressed', String(b.dataset.f === S.filter));
    $('#left').textContent = `${ids.filter((c) => !isIn(c)).length} left`;
  }

  function counts(sc) { const m = new Map(); for (const s of sc) m.set(s.k, (m.get(s.k) || 0) + 1); return [...m].map(([k, v]) => `${v} × ${fastName(k)}`); }
  function paintStep() {
    const g = S.mode === 'guided', done = g ? S.step >= steps.length : S.free.length === ids.length;
    const s = steps[Math.min(S.step, steps.length - 1)];
    $('#where').textContent = !g ? 'Free build' : done ? 'Finished' : `Step ${S.step + 1} of ${steps.length}, ${s.section}`;
    $('#title').textContent = done ? 'Your Duck13 is complete' : g ? s.title : 'Any part, any order';
    $('#text').textContent = done ? 'Pull the slider to take it apart, or tap any part to see its file and size.'
      : g ? s.text : 'Drag parts from the tray. Each one finds its own place. Hold Shift and drag to pull a part off again.';
    const f = $('#fast');
    f.replaceChildren();
    if (g && !done) { for (const t of counts(s.screws)) f.append(el('li', '', t)); if (s.tools) f.append(el('li', 'tool', s.tools)); }
    $('#how').textContent = !g || done ? '' : s.join ? 'Drag the finished group onto its outline.' : 'Drag the marked part onto its outline.';
    $('#do').hidden = !g || done;
    $('#play').hidden = !g || done;
    $('#play').textContent = playing ? 'Pause' : 'Play the build';
    $('#undo').disabled = g ? S.step === 0 : !S.free.length;
    $('#bar').style.width = `${(g ? S.step / steps.length : S.free.length / ids.length) * 100}%`;
    const sel = $('#jump');
    if (!sel.options.length) { sections.forEach((q, i) => sel.append(new Option(q.name, i))); sel.append(new Option('Finished robot', sections.length)); }
    sel.value = String(done && g ? sections.length : sections.findIndex((q) => S.step >= q.start && S.step < q.end));
    sel.parentElement.hidden = !g;
    for (const b of document.querySelectorAll('#mode button')) b.setAttribute('aria-pressed', String(b.dataset.m === S.mode));
  }
  function paint() { paintStep(); paintTray(); paintInfo(); }

  function setExplode(v) {
    explode = v;
    $('#explode').value = v * 100;
    sync();
  }
  async function play() {
    if (playing) { playing = false; paintStep(); return; }
    playing = true;
    paintStep();
    while (playing && S.step < steps.length) { await doStep(1.6); if (playing) await new Promise((r) => setTimeout(r, calm ? 500 : 420)); }
    playing = false;
    paintStep();
  }
  $('#do').onclick = () => doStep();
  $('#play').onclick = play;
  $('#undo').onclick = () => {
    stop();
    if (S.mode === 'guided') { if (S.step) S.step--; } else S.free.pop();
    for (const c of ids) if (nodes[c] && !isIn(c) && !loose.has(c)) nodes[c].visible = false;
    after(S.mode === 'guided');
  };
  $('#jump').onchange = (e) => { stop(); loose.clear(); S.step = sections[+e.target.value]?.start ?? steps.length; after(); };
  for (const b of document.querySelectorAll('#mode button')) b.onclick = () => { if (S.mode === b.dataset.m) return; stop(); loose.clear(); endSolo(); S.mode = b.dataset.m; chosen = null; explode = 0; $('#explode').value = 0; after(); };
  for (const b of document.querySelectorAll('#filter button')) b.onclick = () => { S.filter = b.dataset.f; save(); paintTray(); };
  let sure = 0;
  $('#reset').onclick = () => {
    if (Date.now() - sure > 3500) { sure = Date.now(); say('Press "Start over" once more to clear this build.'); return; }
    sure = 0; stop(); loose.clear(); endSolo(); if (S.mode === 'guided') S.step = 0; else S.free = []; chosen = null; setExplode(0); after();
  };
  $('#fitview').onclick = () => (explode || S.step >= steps.length || S.mode === 'free' ? look(shown(), new THREE.Vector3(1, .62, .42)) : viewStep());
  $('#explode').oninput = (e) => { if (busy) return; explode = e.target.value / 100; sync(); };
  $('#explode').onchange = () => look(shown(), camera.position.clone().sub(controls.target), 500);
  $('#theme').onclick = () => { const r = document.documentElement; r.dataset.theme = dark() ? 'light' : 'dark'; tint(); };
  addEventListener('keydown', (e) => {
    if (e.target.closest?.('input,select')) return;
    if (e.key === 'Escape') { if (drag) { near = false; drop(null); } else choose(null); }
    if ((e.ctrlKey || e.metaKey) && e.key === 'z') { e.preventDefault(); $('#undo').click(); }
  });

  const dark = () => { const t = document.documentElement.dataset.theme; return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; };
  function tint() {
    const c = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
    ghostMat.color.set(c); ghostFront.color.set(c);
    floor.material.opacity = dark() ? .45 : .16;
    mat('graphite').color.set(dark() ? '#565e67' : '#3b4148');
    mat('servo').color.set(dark() ? '#30343a' : '#1d1f23');
    $('#theme').textContent = dark() ? 'Light' : 'Dark';
    draw();
  }
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', tint);
  new MutationObserver(tint).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  function freeArea() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (innerWidth > 760) { const c = Math.max(w * .4, w - $('#step').offsetWidth - 32); return { x: c / 2, y: (h - 60) / 2, w: c, h: h - 80 }; }
    const top = Math.min(h * .46, $('#step').offsetHeight + 12), low = $('#tools').offsetHeight + 12;
    return { x: w / 2, y: (top + h - low) / 2, w, h: Math.max(80, h - top - low) };
  }
  function size() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    const f = freeArea();                                      // centre the picture beside the step card, not behind it
    camera.setViewOffset(w, h, w / 2 - f.x, h / 2 - f.y, w, h);
    camera.updateProjectionMatrix();
    draw();
  }
  const ro = new ResizeObserver(size);
  ro.observe(canvas);
  ro.observe($('#step'));
  size();
  tint();
  after(false);
  viewStep(0);
  document.body.classList.add('ready');
  requestAnimationFrame(frame);
  window.bench = { state: () => S, doStep, screen: () => { const s = steps[S.step], l = s.join ? members(s.join) : s.ids, c = l[0]; const b = l.reduce((q, k) => q.union(box(k)), new THREE.Box3()).getCenter(new THREE.Vector3()); return { target: onScreen(b.clone().add(restOffset(c, S.step + (s.join ? 1 : 0)))), at: onScreen(b.clone().add(restOffset(c))) }; } };
}

const boot = (saved) => {
  if (window.DUCK) { start(saved); return; }
  fetch('data.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((d) => { window.DUCK = d; start(saved); })
    .catch(() => { $('#loading').textContent = 'The parts did not load. Check the connection and reload the page.'; });
};
if (window.claude?.hot?.ready) window.claude.hot.ready(boot); else boot(window.claude?.hot?.data ?? {});
