import * as T from 'three';
import R from '@dimforge/rapier3d-compat';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { clone } from 'three/examples/jsm/utils/SkeletonUtils.js';
import { createKit } from './kit.js';
import { randomness } from './scenery.js';
import { cargoLook } from './appearance.js';
import { stageGorge } from './gorge.js';
import { packStatic } from './scenery.js';

const FPS = 24;
const SIZE = [960, 544];
const DECK_LENGTH = 3.12;
const DECK_WIDTH = 1.62;
const INITIAL_ANGLE = 1.12;
const PIVOT = new T.Vector3(0, 0.44, 0.49);
const AXIS = new T.Vector3(1, 0, 0);
const smooth = T.MathUtils.smoothstep;
const vector = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z);

await R.init();
const K = createKit(T, R, document.querySelector('canvas'), {
  sky: '#a9c4c8',
  sun: '#fff1d8',
  ambient: '#e3ebeb',
  bounce: '#79826e',
  fogNear: 18,
  fogFar: 112,
});
const { scene, camera, renderer, world, box, body, mesh, rod, mat, sphere } = K;
K.tool.visible = false;
renderer.setSize(384, 218, false);
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;
const sun = scene.children.find((object) => object.isDirectionalLight);
sun.position.set(-7.1, 12.6, 5.4);
sun.intensity = 2.65;
sun.shadow.mapSize.set(512, 512);
Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 8, bottom: -8, far: 40 });
sun.shadow.bias = -0.0002;
sun.shadow.normalBias = 0.022;
scene.children.find((object) => object.isHemisphereLight).intensity = 2.05;
const skyFill = new T.DirectionalLight('#d5e4ed', 0.89);
skyFill.position.set(5, 8, -6);
scene.add(skyFill);
camera.fov = 57;
camera.updateProjectionMatrix();

const loader = new T.TextureLoader();
const [concrete, timber, rust] = await Promise.all(
  ['concrete', 'timber', 'rust'].map((name) => loader.loadAsync('./assets/' + name + '.jpg')),
);
function surface(map, color, repeats, roughness, bumpScale, metalness = 0, full = true) {
  const tex = map.clone();
  tex.wrapS = tex.wrapT = T.RepeatWrapping;
  tex.repeat.set(...repeats);
  tex.colorSpace = T.SRGBColorSpace;
  tex.needsUpdate = true;
  return new T.MeshStandardMaterial({
    color,
    map: full ? tex : null,
    bumpMap: tex,
    roughness,
    metalness,
    bumpScale,
  });
}
const stone = surface(concrete, '#a4a99b', [2.5, 1.8], 0.84, 0.04);
const gravel = surface(concrete, '#939a82', [14, 12], 0.92, 0.033);
const wood = surface(timber, '#a68d6f', [2.6, 0.62], 0.82, 0.026);
const iron = surface(rust, '#9a9c91', [1.2, 1.3], 0.62, 0.03, 0.42);
const paint = surface(rust, '#a84032', [1.25, 1], 0.61, 0.038, 0.26, false);
const rail = mat('#9ba7a6', 0.44, 0.48);
const black = mat('#323b39', 0.68, 0.31);
const white = mat('#d9cfb8', 0.69);
const caution = mat('#dfa72e', 0.66, 0.1);
const locator = new T.MeshStandardMaterial({
  color: '#e9ad44',
  emissive: '#e8a646',
  emissiveIntensity: 0.65,
});
const ready = new T.MeshStandardMaterial({
  color: '#8ec363',
  emissive: '#a4d974',
  emissiveIntensity: 0.71,
});
const environment = stageGorge(
  T,
  K,
  { stone, gravel, wood, iron, paint, rail, black, white, caution },
  randomness(9157),
);

packStatic(K);

// The deck and the stop form the only moving contact. The latch holds the angle until both players act.
const fixed = world.createRigidBody(R.RigidBodyDesc.fixed().setTranslation(...PIVOT.toArray()));
const opening = new T.Quaternion().setFromAxisAngle(AXIS, INITIAL_ANGLE);
const center = vector(0, 0, -DECK_LENGTH / 2)
  .applyQuaternion(opening)
  .add(PIVOT);
const deck = body('hinged bridge', center.toArray(), [DECK_WIDTH, 0.18, DECK_LENGTH], iron, {
  mass: 280,
  friction: 0.68,
});
deck.b.setRotation(opening, true);
deck.b.setBodyType(R.RigidBodyType.KinematicPositionBased, true);
deck.b.setAngularDamping(6.7);
deck.b.setAdditionalSolverIterations(6);
const joint = world.createImpulseJoint(
  R.JointData.revolute(vector(), vector(0, 0, DECK_LENGTH / 2), AXIS),
  fixed,
  deck.b,
  true,
);
joint.setContactsEnabled(false);
for (const x of [-0.51, 0.51])
  body('landing shoe ' + x, [x, 0.255, -2.5], [0.4, 0.24, 0.44], black);

for (const side of [-1, 1]) {
  const edge = side * 0.81;
  box([edge, -0.014, 0], [0.115, 0.26, DECK_LENGTH], paint, deck.o);
  box([edge * 0.99, 0.122, 0], [0.1, 0.025, DECK_LENGTH - 0.09], white, deck.o);
  box([edge * 0.96, -0.225, 0], [0.042, 0.025, DECK_LENGTH - 0.16], paint, deck.o);
  for (const z of [-1.38, -0.74, 0, 0.74, 1.38]) {
    box([edge, 0.42, z], [0.061, 0.68, 0.067], paint, deck.o);
    box([edge, -0.15, z], [0.12, 0.19, 0.08], paint, deck.o);
    sphere([edge + side * 0.067, -0.018, z], 0.034, rail, deck.o);
  }
  rod([edge, 0.73, -1.48], [edge, 0.73, 1.47], 0.034, paint, deck.o);
  rod([edge, 0.39, -1.44], [edge, 0.39, 1.41], 0.018, rail, deck.o);
  for (let i = 0; i < 4; i++) {
    const z = -1.38 + i * 0.69;
    rod([edge, -0.22, z], [edge, -0.084, z + 0.64], 0.02, paint, deck.o);
  }
  const axle = mesh(new T.CylinderGeometry(0.17, 0.17, 0.27, 18), iron, [
    side * 0.99,
    PIVOT.y,
    PIVOT.z,
  ]);
  axle.rotation.z = Math.PI / 2;
  box([side * 1.03, 0.34, 0.64], [0.27, 0.35, 0.53], paint);
  sphere([side * 1.132, PIVOT.y, PIVOT.z], 0.078, rail);
}
for (let i = 0; i < 14; i++) {
  const z = -1.47 + i * 0.224;
  box([0, 0.103, z], [1.5, 0.037, 0.206], i % 4 === 0 ? wood : iron, deck.o);
  box([0, -0.115, z], [1.59, 0.1, 0.07], black, deck.o);
}
for (const z of [-1.52, 1.52]) {
  box([0, 0.131, z], [1.47, 0.028, 0.09], caution, deck.o);
  for (const x of [-0.56, -0.28, 0, 0.28, 0.56]) {
    box([x, 0.149, z], [0.08, 0.009, 0.089], black, deck.o).rotation.y = 0.26;
  }
}

function station(side) {
  const x = side * 1.62;
  const z = side < 0 ? 1.61 : 1.47;
  box([x, 0.55, z], [0.23, 0.6, 0.24], iron);
  box([x, 0.88, z], [0.35, 0.18, 0.34], paint);
  box([x, 0.974, z], [0.315, 0.043, 0.31], black);
  const light = sphere([x + side * 0.1, 1.014, z - 0.085], 0.036, locator);
  const lever = new T.Group();
  lever.position.set(x, 0.991, z);
  scene.add(lever);
  rod([0, 0, 0], [0, 0.23, 0.076], 0.023, rail, lever);
  const grip = rod([-0.081, 0.233, 0.077], [0.081, 0.233, 0.077], 0.035, black, lever);
  return { x, z, lever, grip, light };
}

const rig = await new GLTFLoader().loadAsync('./assets/crew-reference.glb');
const idle = cargoLook.relaxedPose(T, rig.animations[0]);
const crew = [-1, 1].map((side, index) => {
  const actor = clone(rig.scene);
  actor.scale.setScalar(1.76 / 1.5065499544143677);
  actor.traverse((object) => {
    if (object.isMesh) cargoLook.uniform(T, object, index);
  });
  scene.add(actor);
  const mixer = new T.AnimationMixer(actor);
  const walk = mixer.clipAction(rig.animations[0]).play();
  walk.timeScale = 0.76;
  return {
    actor,
    station: station(side),
    side,
    idle: mixer.clipAction(idle).play(),
    walk,
    mixer,
    joints: [
      actor.getObjectByName('Skeleton_arm_joint_R__2_'),
      actor.getObjectByName('Skeleton_arm_joint_R'),
    ],
    hand: actor.getObjectByName('Skeleton_arm_joint_R__3_'),
    eye: vector(),
    look: vector(),
  };
});

function reach(worker, weight) {
  const { hand, joints } = worker;
  const target = worker.station.grip.getWorldPosition(vector());
  const rest = joints.map((joint) => joint.quaternion.clone());
  const origin = vector(),
    direction = vector(),
    desired = vector();
  const delta = new T.Quaternion(),
    parent = new T.Quaternion();
  for (let i = 0; i < 5; i++)
    for (const joint of joints) {
      joint.getWorldPosition(origin);
      hand.getWorldPosition(direction).sub(origin).normalize();
      desired.copy(target).sub(origin).normalize();
      joint.parent.getWorldQuaternion(parent);
      delta
        .setFromUnitVectors(direction, desired)
        .premultiply(parent.clone().invert())
        .multiply(parent);
      joint.quaternion.premultiply(delta);
      joint.updateMatrixWorld(true);
    }
  joints.forEach((joint, i) => joint.quaternion.slerp(rest[i], 1 - weight));
}

const commands = [-1, -1];
let frame = -1;
let releasedAt = -1;
function positionCrew(i) {
  const pose = Math.min(i, 91);
  crew.forEach((worker, index) => {
    const start = 2 + index * 4;
    const arrive = 23 + index * 4;
    const approach = smooth(i, start, arrive);
    const inspect = 0;
    const gait = 0.6 * smooth(i, start, start + 7) * (1 - smooth(i, arrive - 8, arrive));
    const { actor, side, station: control } = worker;
    const x = side * (Math.abs(control.x) + 0.23 + 0.18 * (1 - approach) - 0.54 * inspect);
    const z = control.z + 0.49 + 0.57 * (1 - approach) - 0.18 * inspect;
    actor.position.set(x, 0.5, z);
    const yaw = Math.atan2(control.x - x, control.z - z);
    const survey = Math.atan2(-x, -1.9 - z);
    const turn = smooth(pose, 55, 90);
    actor.rotation.y = yaw + turn * Math.atan2(Math.sin(survey - yaw), Math.cos(survey - yaw));
    worker.walk.setEffectiveWeight(gait);
    worker.idle.setEffectiveWeight(1 - gait);
    worker.mixer.update(1 / FPS);
    actor.updateMatrixWorld(true);
    const press = commands[index];
    const stroke = press < 0 ? 0 : smooth(i, press, press + 6);
    control.lever.rotation.x = 0.76 * stroke;
    control.light.material = stroke >= 0.95 ? ready : locator;
    const weight =
      press < 0 ? 0 : smooth(i, press, press + 5) * (1 - smooth(i, press + 8, press + 16));
    if (weight > 0) reach(worker, weight);
    worker.eye.set(x, 2.15 + 0.026 * gait * Math.sin(i * 0.4), z);
  });
  crew.forEach((worker, index) => {
    const peer = crew[1 - index].actor.position.clone().sub(worker.eye).setY(0);
    const fromHinge = vector(0, 0, -0.51 - 1.02 * smooth(pose, 45, 95))
      .sub(worker.eye)
      .setY(0);
    const peerWeight = 0.44 + 0.08 * smooth(pose, 44, 96);
    const direction = fromHinge.normalize().lerp(peer.normalize(), peerWeight).normalize();
    worker.look.copy(worker.eye).addScaledVector(direction, 4.15);
    worker.look.y = 1.91 - 0.6 * smooth(pose, 43, 95);
  });
}

function render(eye, look, seat) {
  crew.forEach(({ actor }, index) => {
    actor.visible = index !== seat;
  });
  camera.position.fromArray(eye);
  camera.lookAt(...look);
  renderer.shadowMap.needsUpdate = seat === 0 && (frame === 0 || frame % 6 === 0);
  renderer.render(scene, camera);
  return readView(renderer.domElement);
}

window.gorgeCrossing = {
  sample(index, inputs, capture) {
    if (index !== frame + 1) throw Error('Expected consecutive source frames');
    frame = index;
    for (const seat of inputs) {
      const player = seat === 'A' ? 0 : 1;
      if (commands[player] >= 0) continue;
      commands[player] = index;
      K.event(seat === 'A' ? 'Safety set' : 'Release lever pulled', { seat, frame: index });
    }
    if (releasedAt < 0 && commands.every((press) => press >= 0 && frame >= press + 6)) {
      releasedAt = frame;
      deck.b.setBodyType(R.RigidBodyType.Dynamic, true);
      deck.b.wakeUp();
      K.event('Bridge released', { frame });
    }
    K.stepPhysics(1 / FPS);
    environment.update(index / FPS);
    positionCrew(index);
    const pitch = new T.Euler().setFromQuaternion(deck.o.quaternion).x;
    const tip = vector(0, 0, -DECK_LENGTH / 2)
      .applyQuaternion(deck.o.quaternion)
      .add(deck.o.position);
    const landing = K.events.find(
      (event) =>
        event.type === 'native_contact' &&
        event.objects.includes('hinged bridge') &&
        event.objects.some((name) => name.startsWith('landing shoe')),
    );
    const cameras = crew.map(({ eye, look }) => ({ eye: eye.toArray(), look: look.toArray() }));
    return {
      state: {
        frame,
        commands: [...commands],
        releasedAt,
        pitch,
        tip: tip.toArray(),
        traversable: Boolean(landing) && Math.abs(pitch) < 0.06,
        speed: deck.b.angvel().x,
        landing: landing ?? null,
        actors: crew.map(({ actor }) => actor.position.toArray()),
        cameras,
        events: [...K.events],
      },
      images: capture ? cameras.map(({ eye, look }, seat) => render(eye, look, seat)) : [],
    };
  },
  overview: (eye, look) => render(eye, look, -1),
};

// This extension runs in the same browser module as the original Gorge Crossing scene.
const upsample = Object.assign(document.createElement('canvas'), { width: 960, height: 544 });
const pixels = upsample.getContext('2d');
function readView(source) {
  pixels.drawImage(source, 0, 0, 960, 544);
  return upsample.toDataURL('image/jpeg', 0.91).split(',')[1];
}

let confirmedAt = -1;
let crossAt = -1;
let completedAt = -1;
let start = null;
let end = null;
let blocked = false;
let previous = null;
let minimumSupport = Infinity;

function seekSupport(x, z) {
  const offsets = [0, 0.136, -0.136];
  const hits = offsets.flatMap((dz) => {
    const ray = new R.Ray({ x, y: 2.3, z: z + dz }, { x: 0, y: -1, z: 0 });
    const hit = world.castRay(ray, 1.96, true);
    return hit ? [2.3 - hit.timeOfImpact] : [];
  });
  return hits.length ? Math.max(...hits) : null;
}

function moveOperator(index) {
  if (crossAt < 0 || blocked) return;
  const { actor, idle, walk, mixer, eye, look } = crew[0];
  const elapsed = index - crossAt;
  const arrival = smooth(elapsed, 0, 31);
  const passage = smooth(elapsed, 25, 113);
  const x = T.MathUtils.lerp(start.x, 0, arrival);
  const z = T.MathUtils.lerp(start.z, 0.93, arrival) - 4.61 * passage;
  const support = completedAt < 0 ? seekSupport(x, z) : end[1];
  if (support === null) {
    K.event('Crossing interrupted by missing support', { frame: index, x, z });
    blocked = true;
    return;
  }
  minimumSupport = Math.min(minimumSupport, support);
  const move = smooth(elapsed, 0, 8) * (1 - smooth(elapsed, 100, 113));
  actor.position.set(x, support, z);
  if (previous && Math.hypot(x - previous.x, z - previous.z) > 0.005) {
    actor.rotation.y = Math.atan2(x - previous.x, z - previous.z);
  }
  previous = { x, z };
  walk.setEffectiveWeight(0.84 * move);
  idle.setEffectiveWeight(1 - 0.84 * move);
  mixer.update(0);
  eye.set(x, support + 1.65 + 0.02 * Math.sin(elapsed * 0.41) * move, z);
  look.set(0.22, support + 1.04, z - 4.35);
  const peer = crew[1];
  peer.look.lerp(vector(x, support + 0.99, z), 0.75 * smooth(elapsed, 5, 60));
  if (completedAt < 0 && z < -3.2) {
    completedAt = index;
    end = [x, support, z];
    K.event('Player A reached far landing', { frame: index, x, z });
  }
}

function traversableNow() {
  const angle = new T.Euler().setFromQuaternion(deck.o.quaternion).x;
  return (
    Math.abs(angle) < 0.06 &&
    K.events.some(
      (event) =>
        event.type === 'native_contact' &&
        event.objects.includes('hinged bridge') &&
        event.objects.some((name) => name.startsWith('landing shoe')),
    )
  );
}

window.liveGorge = function (index, input, capture) {
  const levers = [];
  for (const command of input) {
    if (command === 'arm') levers.push('A');
    else if (command === 'release' || command === 'retry') levers.push('B');
    else if (command === 'confirm' && confirmedAt < 0 && traversableNow()) {
      confirmedAt = index;
      K.event('Player B confirmed seated bridge', { frame: index });
    } else if (command === 'cross' && crossAt < 0) {
      if (confirmedAt >= 0 && traversableNow()) {
        crossAt = index;
        start = crew[0].actor.position.clone();
        K.event('Player A began crossing', { frame: index });
      } else K.event('Player A crossing denied', { frame: index });
    }
  }
  const { state } = window.gorgeCrossing.sample(index, levers, false);
  moveOperator(index);
  state.cameras = crew.map(({ eye, look }) => ({ eye: eye.toArray(), look: look.toArray() }));
  state.actors = crew.map(({ actor }) => actor.position.toArray());
  state.events = [...K.events];
  state.crossing = {
    confirmedAt,
    crossAt,
    completedAt,
    blocked,
    end,
    minimumSupport: Number.isFinite(minimumSupport) ? minimumSupport : null,
  };
  return {
    state,
    images: capture ? state.cameras.map(({ eye, look }, seat) => render(eye, look, seat)) : [],
  };
};

export function drawSeat(state, seat) {
  crew.forEach(({ actor }, index) => {
    actor.visible = index !== seat;
  });
  const view = state.cameras[seat];
  camera.position.fromArray(view.eye);
  camera.lookAt(...view.look);
  renderer.shadowMap.needsUpdate = state.frame % 6 === 0;
  renderer.render(scene, camera);
}
