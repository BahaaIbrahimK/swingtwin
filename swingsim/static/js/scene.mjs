// 3-D view of the flight volume. World frame = the Crazyflie's: x forward, y left, z up, metres.
// Everything is drawn at true scale (the drone is 10 cm motor to motor, the bead 15 mm).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const COL = {
  bg: 0x111110, floor: 0x161615, gridMajor: 0x3a3a37, gridMinor: 0x232321, volume: 0x2f2f2c,
  anchor: 0x898781, frame: 0x9a9a93, dark: 0x2e2e2c, motor: 0x5d5d58, prop: 0xc3c2b7,
  string: 0xc3c2b7, stringSlack: 0x6c6b66, bead: 0xd95926, accent: 0x3987e5, sp: 0xc3c2b7,
  shadow: 0x3a3a37, axisX: 0xb5524f, axisY: 0x4f9a55, axisZ: 0x4f7fc0,
};

function label(text, color = '#898781', px = 26) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  ctx.font = `${px}px Consolas, monospace`;
  const w = Math.ceil(ctx.measureText(text).width) + 8;
  c.width = w; c.height = px + 8;
  ctx.font = `${px}px Consolas, monospace`;
  ctx.fillStyle = color; ctx.textBaseline = 'middle';
  ctx.fillText(text, 4, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  const k = 0.0035;
  s.scale.set(c.width * k, c.height * k, 1);
  s.renderOrder = 10;
  return s;
}

function lineSegs(points, color, opacity = 1) {
  const g = new THREE.BufferGeometry().setFromPoints(points);
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }));
}

function zCylinder(r, h, mat, seg = 16) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, seg), mat);
  m.rotation.x = Math.PI / 2; // three.js cylinders run along y; ours along z
  return m;
}

class Trail {
  constructor(n, color, bg) {
    this.n = n; this.count = 0;
    this.pos = new Float32Array(n * 3);
    this.col = new Float32Array(n * 3);
    this.c0 = new THREE.Color(color); this.bg = new THREE.Color(bg);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(this.col, 3));
    this.line = new THREE.Line(g, new THREE.LineBasicMaterial({ vertexColors: true }));
    this.line.frustumCulled = false;
  }
  clear() { this.count = 0; this.line.geometry.setDrawRange(0, 0); }
  push(p) {
    if (this.count === this.n) { this.pos.copyWithin(0, 3); this.count--; }
    this.pos.set(p, this.count * 3);
    this.count++;
    const c = new THREE.Color();
    for (let i = 0; i < this.count; i++) { // fade from the background to the colour
      c.copy(this.bg).lerp(this.c0, (i + 1) / this.count);
      this.col[3 * i] = c.r; this.col[3 * i + 1] = c.g; this.col[3 * i + 2] = c.b;
    }
    const g = this.line.geometry;
    g.attributes.position.needsUpdate = true;
    g.attributes.color.needsUpdate = true;
    g.setDrawRange(0, this.count);
  }
}

export class FlightView {
  constructor(container, onFloorClick) {
    this.container = container;
    this.onFloorClick = onFloorClick;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(COL.bg);
    container.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xdedcd4, 0x202020, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(2, -3, 5);
    this.scene.add(sun);

    this.persp = new THREE.PerspectiveCamera(45, 1, 0.005, 100);
    // default view: from the -y side, a little behind and above, ~1.15 m away (looking past the
    // volume's corners, so no anchor or edge lines up behind the drone)
    this.persp.position.set(-0.3, -1.05, 0.68);
    this.controls = new OrbitControls(this.persp, this.renderer.domElement);
    this.controls.target.set(0, 0, 0.3);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 0.15;
    this.controls.maxDistance = 12;
    this.ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 50);
    this.sideSpan = 1.6; // m shown vertically in the side view
    this.mode = 'orbit';
    this.follow = true;
    this.spin = [0, 0, 0, 0];
    this.lastFrame = performance.now();
    this.tel = null;
    this.raycaster = new THREE.Raycaster();
    this.floorPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);

    this._installPicking();
    this.renderer.domElement.addEventListener('wheel', (e) => {
      if (this.mode !== 'side') return;
      this.sideSpan = Math.min(8, Math.max(0.3, this.sideSpan * (e.deltaY > 0 ? 1.1 : 1 / 1.1)));
      e.preventDefault();
    }, { passive: false });
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
  }

  // ------------------------------------------------------------------ static scenery
  setup(hello) {
    const d = hello.drone, v = hello.volume;
    this.hello = hello;
    const hx = v.x / 2, hy = v.y / 2;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(v.x, v.y),
      new THREE.MeshStandardMaterial({ color: COL.floor, roughness: 1 }));
    floor.position.z = -0.0015;
    this.scene.add(floor);
    const minor = [], major = [];
    for (let x = -hx; x <= hx + 1e-9; x += 0.25) {
      const arr = Math.abs(x - Math.round(x)) < 1e-6 ? major : minor;
      arr.push(new THREE.Vector3(x, -hy, 0), new THREE.Vector3(x, hy, 0));
    }
    for (let y = -hy; y <= hy + 1e-9; y += 0.25) {
      const arr = Math.abs(y - Math.round(y)) < 1e-6 ? major : minor;
      arr.push(new THREE.Vector3(-hx, y, 0), new THREE.Vector3(hx, y, 0));
    }
    this.scene.add(lineSegs(minor, COL.gridMinor), lineSegs(major, COL.gridMajor));
    for (let x = Math.ceil(-hx); x <= hx; x++) {
      const s = label(`${x} m`); s.position.set(x, -hy - 0.12, 0); this.scene.add(s);
    }
    for (let y = Math.ceil(-hy); y <= hy; y++) {
      if (y === 0) continue;
      const s = label(`${y} m`); s.position.set(-hx - 0.18, y, 0); this.scene.add(s);
    }
    // flight volume and Loco anchors
    const box = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(v.x, v.y, v.z)),
      new THREE.LineBasicMaterial({ color: COL.volume }));
    box.position.z = v.z / 2;
    this.scene.add(box);
    const am = new THREE.MeshStandardMaterial({ color: COL.anchor, roughness: .7 });
    for (const a of v.anchors) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, 0.05), am);
      m.position.set(a[0], a[1], Math.max(0.025, Math.min(a[2], v.z - 0.025)));
      this.scene.add(m);
    }
    // world axes at the origin
    const L = 0.35;
    const ax = (to, c) => { const l = lineSegs([new THREE.Vector3(0, 0, 0.001), to], c); this.scene.add(l); };
    ax(new THREE.Vector3(L, 0, 0.001), COL.axisX); ax(new THREE.Vector3(0, L, 0.001), COL.axisY);
    ax(new THREE.Vector3(0, 0, L), COL.axisZ);
    const lx = label('x', '#b5524f', 30); lx.position.set(L + 0.04, 0, 0.01);
    const ly = label('y', '#4f9a55', 30); ly.position.set(0, L + 0.04, 0.01);
    const lz = label('z', '#4f7fc0', 30); lz.position.set(0, 0, L + 0.04);
    this.scene.add(lx, ly, lz);

    this.drone = this._buildDrone(d);
    this.scene.add(this.drone);
    // drop line + floor ring under the drone (depth cue)
    this.drop = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: COL.shadow }));
    this.drop.frustumCulled = false;
    this.dropRing = new THREE.Mesh(new THREE.RingGeometry(0.035, 0.042, 32),
      new THREE.MeshBasicMaterial({ color: COL.shadow }));
    this.scene.add(this.drop, this.dropRing);
    // string and bead
    this.string = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: COL.string }));
    this.stringSlack = new THREE.LineDashedMaterial({ color: COL.stringSlack, dashSize: 0.012, gapSize: 0.008 });
    this.stringTaut = this.string.material;
    this.string.frustumCulled = false;
    this.bead = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14),
      new THREE.MeshStandardMaterial({ color: COL.bead, roughness: .45, emissive: 0x3a1408 }));
    // the bead is drawn at true size (15 mm) plus a fixed 7 px dot so it is visible at any zoom
    this.beadDot = new THREE.Points(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3()]),
      new THREE.PointsMaterial({ color: COL.bead, size: 7, sizeAttenuation: false }));
    this.beadDot.frustumCulled = false;
    this.scene.add(this.beadDot);
    this.beadTrail = new Trail(150, COL.bead, COL.bg);
    this.droneTrail = new Trail(500, 0x6c6b66, COL.bg);
    this.scene.add(this.string, this.bead, this.beadTrail.line, this.droneTrail.line);
    // setpoint (HL commander output) and go-to target markers
    this.sp = new THREE.Group();
    const c = 0.03;
    this.sp.add(lineSegs([new THREE.Vector3(-c, 0, 0), new THREE.Vector3(c, 0, 0), new THREE.Vector3(0, -c, 0),
      new THREE.Vector3(0, c, 0), new THREE.Vector3(0, 0, -c), new THREE.Vector3(0, 0, c)], COL.sp, 0.9));
    this.sp.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(
      Array.from({ length: 32 }, (_, i) => new THREE.Vector3(0.022 * Math.cos(i / 32 * 2 * Math.PI), 0.022 * Math.sin(i / 32 * 2 * Math.PI), 0))),
      new THREE.LineBasicMaterial({ color: COL.sp })));
    this.scene.add(this.sp);
    this.target = new THREE.Group();
    const tRing = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.058, 40), new THREE.MeshBasicMaterial({ color: COL.accent, side: THREE.DoubleSide }));
    const fRing = new THREE.Mesh(new THREE.RingGeometry(0.06, 0.07, 40), new THREE.MeshBasicMaterial({ color: COL.accent, transparent: true, opacity: .55 }));
    this.targetRing = tRing; this.targetFloor = fRing;
    this.targetPole = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, 1)]),
      new THREE.LineDashedMaterial({ color: COL.accent, dashSize: 0.03, gapSize: 0.02 }));
    this.targetPole.frustumCulled = false;
    this.target.add(tRing, fRing, this.targetPole);
    this.target.visible = false;
    this.scene.add(this.target);
  }

  _buildDrone(d) {
    const g = new THREE.Group();
    const frame = new THREE.MeshStandardMaterial({ color: COL.frame, roughness: .55, metalness: .1 });
    const dark = new THREE.MeshStandardMaterial({ color: COL.dark, roughness: .8 });
    const motorM = new THREE.MeshStandardMaterial({ color: COL.motor, roughness: .4, metalness: .5 });
    for (const [x, y] of d.rotors_xy) {
      const len = Math.hypot(x, y);
      const arm = new THREE.Mesh(new THREE.BoxGeometry(len, 0.005, 0.0035), frame);
      arm.position.set(x / 2, y / 2, 0);
      arm.rotation.z = Math.atan2(y, x);
      g.add(arm);
    }
    const pcb = new THREE.Mesh(new THREE.BoxGeometry(0.034, 0.034, 0.0018), dark);
    const deck = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.03, 0.0015), new THREE.MeshStandardMaterial({ color: 0x24302a, roughness: .8 }));
    deck.position.z = 0.009;
    const batt = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.018, 0.008), new THREE.MeshStandardMaterial({ color: 0x55544f, roughness: .7 }));
    batt.position.z = -0.006;
    const nose = new THREE.Mesh(new THREE.ConeGeometry(0.004, 0.012, 12), new THREE.MeshBasicMaterial({ color: COL.accent }));
    nose.rotation.z = -Math.PI / 2; // cone points +x: the drone's front
    nose.position.set(0.024, 0, 0.002);
    g.add(pcb, deck, batt, nose);
    this.props = [];
    this.discs = [];
    d.rotors_xy.forEach(([x, y], i) => {
      const motor = zCylinder(0.0055, 0.011, motorM); motor.position.set(x, y, 0.0035); g.add(motor);
      const leg = zCylinder(0.0016, d.leg_height - 0.004, frame, 8);
      leg.position.set(x, y, -(d.leg_height + 0.004) / 2); g.add(leg);
      const foot = new THREE.Mesh(new THREE.SphereGeometry(0.0025, 8, 6), frame);
      foot.position.set(x, y, -d.leg_height + 0.0025); g.add(foot);
      const guard = new THREE.Mesh(new THREE.TorusGeometry(d.guard_radius, 0.0011, 6, 40), frame);
      guard.position.set(x, y, 0.009); g.add(guard);
      const prop = new THREE.Group();
      prop.position.set(x, y, 0.0105);
      const blade = new THREE.Mesh(new THREE.BoxGeometry(2 * d.prop_radius, 0.0055, 0.0008),
        new THREE.MeshStandardMaterial({ color: COL.prop, roughness: .5 }));
      prop.add(blade);
      const disc = new THREE.Mesh(new THREE.CircleGeometry(d.prop_radius, 32),
        new THREE.MeshBasicMaterial({ color: COL.prop, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
      g.add(prop);
      disc.position.set(x, y, 0.0102); g.add(disc);
      this.props.push(prop); this.discs.push(disc);
    });
    const hook = new THREE.Mesh(new THREE.SphereGeometry(0.0022, 10, 8), motorM);
    hook.position.set(...d.attach_offset);
    g.add(hook);
    this.hookLocal = new THREE.Vector3(...d.attach_offset);
    return g;
  }

  // ------------------------------------------------------------------ live state
  update(tel) {
    if (!this.drone) return;
    if (this.tel && tel.t < this.tel.t) { this.beadTrail.clear(); this.droneTrail.clear(); }
    this.tel = tel;
    const p = tel.state.pos, q = tel.state.quat;
    this.drone.position.set(p[0], p[1], p[2]);
    this.drone.quaternion.set(q[0], q[1], q[2], q[3]);
    this.droneTrail.push(p);
    this.drop.geometry.setFromPoints([new THREE.Vector3(p[0], p[1], p[2]), new THREE.Vector3(p[0], p[1], 0.001)]);
    this.dropRing.position.set(p[0], p[1], 0.0012);
    const sw = tel.swing;
    this.bead.visible = this.string.visible = this.beadDot.visible = !!sw.present;
    if (sw.present) {
      const pp = sw.payload_pos;
      this.bead.position.set(pp[0], pp[1], pp[2]);
      this.beadDot.position.set(pp[0], pp[1], pp[2]);
      this.bead.scale.setScalar(sw.radius_m);
      this.drone.updateMatrixWorld();
      const hook = this.hookLocal.clone().applyMatrix4(this.drone.matrixWorld);
      this.string.geometry.setFromPoints([hook, new THREE.Vector3(pp[0], pp[1], pp[2])]);
      this.string.material = sw.taut ? this.stringTaut : this.stringSlack;
      if (!sw.taut) this.string.computeLineDistances();
      this.beadTrail.push(pp);
    }
    this.sp.visible = !!tel.setpoint.active;
    if (tel.setpoint.active) this.sp.position.set(...tel.setpoint.pos);
  }

  setTarget(x, y, z) {
    if (!this.target) return;
    this.target.visible = true;
    this.targetFloor.position.set(x, y, 0.002);
    this.targetRing.position.set(x, y, z);
    this.targetPole.geometry.setFromPoints([new THREE.Vector3(x, y, 0), new THREE.Vector3(x, y, z)]);
    this.targetPole.computeLineDistances();
  }

  setMode(mode) { this.mode = mode; }
  setFollow(on) { this.follow = on; }

  resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.persp.aspect = w / h;
    this.persp.updateProjectionMatrix();
    this.aspect = w / h;
  }

  frame() {
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastFrame) / 1000);
    this.lastFrame = now;
    if (this.tel && this.props) { // props: 18,000 rpm shows as ~5 rev/s (stroboscopic scale 1/60)
      const rpm = this.tel.motors.rpm, sgn = this.hello.drone.yaw_sign;
      for (let i = 0; i < 4; i++) {
        this.spin[i] += -sgn[i] * (rpm[i] / 60) * 2 * Math.PI * dt / 60;
        this.props[i].rotation.z = this.spin[i];
        this.discs[i].material.opacity = Math.min(0.28, rpm[i] / 20000 * 0.28);
      }
    }
    const p = this.tel ? this.tel.state.pos : [0, 0, 0.5];
    let cam = this.persp;
    if (this.mode === 'side') {
      cam = this.ortho;
      const cx = this.follow ? p[0] : 0;
      const cz = this.follow ? Math.max(this.sideSpan / 2 - 0.05, p[2] - 0.12) : this.sideSpan / 2;
      const hh = this.sideSpan / 2, hw = hh * (this.aspect || 1.6);
      Object.assign(cam, { left: -hw, right: hw, top: hh, bottom: -hh });
      cam.position.set(cx, (this.follow ? p[1] : 0) - 10, cz);
      cam.up.set(0, 0, 1);
      cam.lookAt(cx, this.follow ? p[1] : 0, cz);
      cam.updateProjectionMatrix();
    } else {
      if (this.follow && this.tel) {
        const goal = new THREE.Vector3(p[0], p[1], p[2]);
        const delta = goal.sub(this.controls.target).multiplyScalar(Math.min(1, dt * 6));
        this.controls.target.add(delta);
        this.persp.position.add(delta);
      }
      this.controls.update();
    }
    this.renderer.render(this.scene, cam);
  }

  // ------------------------------------------------------------------ click on the floor
  _installPicking() {
    const el = this.renderer.domElement;
    let down = null;
    el.addEventListener('pointerdown', (e) => { if (e.button === 0) down = [e.clientX, e.clientY]; });
    el.addEventListener('pointerup', (e) => {
      if (!down || e.button !== 0) return;
      const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
      down = null;
      if (moved > 4) return; // that was an orbit drag
      const r = el.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.raycaster.setFromCamera(ndc, this.mode === 'side' ? this.ortho : this.persp);
      const hit = new THREE.Vector3();
      if (this.mode === 'side') { // side view: the click gives x and z (y kept)
        const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -(this.tel ? this.tel.state.pos[1] : 0));
        if (this.raycaster.ray.intersectPlane(plane, hit)) this.onFloorClick(hit.x, null, hit.z);
        return;
      }
      if (this.raycaster.ray.intersectPlane(this.floorPlane, hit)) this.onFloorClick(hit.x, hit.y, null);
    });
  }
}
