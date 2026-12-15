import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';

// Locally authored scene utilities: renderer, materials and native contact bookkeeping.
export function createKit(T, R, canvas, opt = {}) {
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(59, 30 / 17, 0.06, 240),
    renderer = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  scene.background = new T.Color(opt.sky || '#9aafb5');
  scene.fog = new T.Fog(scene.background, opt.fogNear || 35, opt.fogFar || 135);
  scene.add(new T.HemisphereLight(opt.ambient || '#cfdfdf', opt.bounce || '#454a40', 1.8));
  const sun = new T.DirectionalLight(opt.sun || '#ffdab5', 3.1);
  sun.position.set(-9, 17, 9);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1536, 1536);
  Object.assign(sun.shadow.camera, { left: -22, right: 22, top: 22, bottom: -22, far: 80 });
  sun.shadow.normalBias = 0.025;
  scene.add(sun);
  scene.add(camera);
  const world = new R.World({ x: 0, y: -9.81, z: 0 }),
    queue = new R.EventQueue(true),
    bindings = [],
    names = new Map(),
    contacts = new Set(),
    events = [];
  world.timestep = 1 / 120;
  let elapsed = 0;
  function mat(color, roughness = 0.7, metalness = 0) {
    return new T.MeshStandardMaterial({ color, roughness, metalness });
  }
  function mesh(g, m, p = [0, 0, 0], parent = scene) {
    const o = new T.Mesh(g, m);
    o.position.fromArray(p);
    o.castShadow = o.receiveShadow = true;
    parent.add(o);
    return o;
  }
  function box(p, s, m, parent = scene) {
    return mesh(
      new RoundedBoxGeometry(...s, 1, Math.min(0.025, ...s.map((x) => x * 0.08))),
      m,
      p,
      parent,
    );
  }
  function sphere(p, r, m, parent = scene) {
    return mesh(new T.SphereGeometry(r, 24, 16), m, p, parent);
  }
  function rod(a, b, r, m, parent = scene) {
    const A = new T.Vector3(...a),
      B = new T.Vector3(...b),
      d = B.clone().sub(A);
    const o = mesh(
      new T.CylinderGeometry(r, r, d.length(), 12),
      m,
      A.clone().add(B).multiplyScalar(0.5).toArray(),
      parent,
    );
    o.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d.normalize());
    return o;
  }
  function event(type, data = {}) {
    events.push({ type, time_s: elapsed, ...data });
  }
  function body(name, p, s, m, { mass = 0, kinematic = false, ball = 0, friction = 0.7 } = {}) {
    const d = (
      kinematic
        ? R.RigidBodyDesc.kinematicPositionBased()
        : mass
          ? R.RigidBodyDesc.dynamic()
          : R.RigidBodyDesc.fixed()
    ).setTranslation(...p);
    if (mass) d.setCcdEnabled(true).setLinearDamping(0.12).setAngularDamping(0.25);
    const b = world.createRigidBody(d),
      cd = (ball ? R.ColliderDesc.ball(ball) : R.ColliderDesc.cuboid(...s.map((x) => x / 2)))
        .setFriction(friction)
        .setRestitution(0.025)
        .setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
        .setActiveCollisionTypes(R.ActiveCollisionTypes.ALL);
    if (mass) cd.setMass(mass);
    const c = world.createCollider(cd, b),
      o = ball ? sphere(p, ball, m) : box(p, s, m),
      entry = { name, b, c, o, mass };
    bindings.push(entry);
    names.set(c.handle, name);
    return entry;
  }
  function syncBodies() {
    for (const { b, o } of bindings) {
      o.position.copy(b.translation());
      o.quaternion.copy(b.rotation());
    }
  }
  function stepPhysics(dt) {
    const n = Math.max(1, Math.round(dt * 120));
    for (let k = 0; k < n; k++) {
      elapsed += dt / n;
      world.timestep = dt / n;
      world.step(queue);
      queue.drainCollisionEvents((a, b, start) => {
        if (!start) return;
        const A = names.get(a),
          B = names.get(b);
        if (A && B) {
          const key = [A, B].sort().join('|');
          if (!contacts.has(key)) {
            contacts.add(key);
            event('native_contact', { objects: [A, B] });
          }
        }
      });
    }
    syncBodies();
  }
  function readBodies() {
    return bindings
      .filter((x) => !x.b.isFixed())
      .map(({ name, b, mass }) => ({
        name,
        mass_kg: mass,
        position: b.translation(),
        rotation: b.rotation(),
        velocity: b.linvel(),
      }));
  }
  function texture(color1, color2, scale = 5) {
    const c = document.createElement('canvas');
    c.width = c.height = 256;
    const g = c.getContext('2d');
    g.fillStyle = color1;
    g.fillRect(0, 0, 256, 256);
    let n = 891;
    for (let k = 0; k < 3000; k++) {
      n = (n * 1664525 + 1013904223) >>> 0;
      const x = n % 256;
      n = (n * 1664525 + 1013904223) >>> 0;
      const y = n % 256;
      g.fillStyle = k % 3 ? color2 : color1;
      g.globalAlpha = 0.12 + 0.14 * (k % 5);
      g.fillRect(x, y, 1 + (k % 4), 1 + (k % 3));
    }
    const t = new T.CanvasTexture(c);
    t.wrapS = t.wrapT = T.RepeatWrapping;
    t.repeat.set(scale, scale);
    t.colorSpace = T.SRGBColorSpace;
    return t;
  }
  function terrain(color = '#62665c', size = 90) {
    const m = mat(color, 0.95);
    m.map = texture(color, '#aaac99', 18);
    body('ground', [0, -0.18, 0], [size, 0.36, size], m);
    return m;
  }
  function rock(p, s = [1, 1, 1], color = '#676f6b') {
    const o = mesh(new T.IcosahedronGeometry(1, 2), mat(color, 0.93), p);
    o.scale.fromArray(s);
    o.rotation.set(p[0] * 0.31, p[2] * 0.67, p[0] * 0.1);
    return o;
  }
  function tree(x, z, h = 8, snow = false) {
    const bark = mat('#625348', 0.93),
      leaf = mat(snow ? '#96a6a2' : '#385645', 0.9);
    rod([x, 0, z], [x, h * 0.85, z], 0.16, bark);
    for (let k = 0; k < 5; k++)
      mesh(new T.ConeGeometry(h * (0.22 - k * 0.025), h * 0.33, 11), leaf, [
        x,
        h * (0.35 + k * 0.12),
        z,
      ]);
  }
  function pipe(a, b, r = 0.07, color = '#738085') {
    return rod(a, b, r, mat(color, 0.4, 0.72));
  }
  const tool = new T.Group();
  camera.add(tool);
  tool.position.set(0.44, -0.39, -0.52);
  const metal = mat('#53646a', 0.42, 0.73),
    joint = mat('#222b30', 0.58, 0.36);
  box([0.12, -0.22, 0.05], [0.42, 0.42, 0.28], joint, tool);
  rod([0.12, -0.4, 0.12], [0.09, -0.12, -0.08], 0.085, metal, tool);
  sphere([0.09, -0.12, -0.08], 0.1, metal, tool);
  rod([0.09, -0.12, -0.08], [-0.02, 0.02, -0.35], 0.065, metal, tool);
  box([-0.02, 0.02, -0.42], [0.15, 0.12, 0.22], metal, tool);
  for (const x of [-0.07, 0.07]) box([x, 0.02, -0.59], [0.035, 0.1, 0.22], joint, tool);
  return {
    T,
    R,
    scene,
    camera,
    renderer,
    world,
    mat,
    mesh,
    box,
    sphere,
    rod,
    body,
    syncBodies,
    stepPhysics,
    event,
    events,
    contacts,
    bindings,
    readBodies,
    terrain,
    tree,
    rock,
    pipe,
    tool,
    texture,
  };
}
