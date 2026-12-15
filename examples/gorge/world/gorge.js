export function stageGorge(T, K, m, random) {
  const { scene, box, body, rod, mesh, mat } = K;
  const tau = 2 * Math.PI;
  const nearBank = 0.72;
  const farBank = -2.65;
  const waterY = -1.15;
  const mix = T.MathUtils.lerp;

  body('near stone approach', [0, -0.38, 3.43], [7.65, 1.76, 2 * (3.43 - nearBank)], m.stone);
  body('far stone approach', [0, -0.37, -4.48], [7.3, 1.74, 2 * (farBank + 4.48)], m.stone);
  box([0, 0.449, 0.609], [1.7, 0.101, 0.23], m.iron);
  for (const sign of [-1, 1]) {
    const low = 0.54;
    for (let step = 0; step < 5; step++) {
      const x = sign * (0.99 + 0.55 * step);
      for (const z of [nearBank, farBank]) {
        const slab = box([x, 0.49, z + (z > 0 ? 0.13 : -0.13)], [0.55, 0.092, 0.36], m.stone);
        slab.rotation.y = (random() - 0.5) * 0.052;
        box(
          [x, low, z + (z > 0 ? 0.26 : -0.26)],
          [0.36, 0.071, 0.1],
          step % 2 ? m.iron : m.caution,
        );
      }
    }
    for (const z of [3.6, -3.14, -4.29, -5.44]) {
      box([sign * 3.42, 0.559, z], [0.24, 0.12, 0.24], m.iron);
      rod([sign * 3.42, 0.57, z], [sign * 3.42, 1.44, z], 0.039, m.iron);
    }
    for (const y of [0.91, 1.4])
      rod([sign * 3.42, y, -3.14], [sign * 3.42, y, -5.44], 0.031, m.rail);
    for (const x of [1.18, 2.14, 3.29]) {
      box([sign * x, 0.552, -2.98], [0.16, 0.1, 0.2], m.iron);
      rod([sign * x, 0.58, -2.98], [sign * x, 1.39, -2.98], 0.036, m.iron);
    }
    for (const y of [0.91, 1.35])
      rod([sign * 1.18, y, -2.98], [sign * 3.29, y, -2.98], 0.027, m.rail);
  }
  for (let step = 0; step < 18; step++) {
    const zz = -3.01 - step * 0.2;
    box([0, 0.507, zz], [1.74, 0.035, 0.187], m.wood);
  }

  const terrain = new T.PlaneGeometry(83, 72, 135, 134);
  terrain.rotateX(-Math.PI / 2);
  const vertices = terrain.attributes.position;
  const colors = new Float32Array(vertices.count * 3);
  const brown = new T.Color('#69675b'),
    green = new T.Color('#6c7550'),
    grey = new T.Color('#828a89');
  const snow = new T.Color('#cbd9d5'),
    color = new T.Color();
  const hills = [
    [-24, -18, 15, 15],
    [23, -15, 11, 13],
    [-32, 2, 17, 15],
    [27, 1, 12, 14],
    [-28, 25, 20, 15],
    [31, 21, 18, 15],
    [-1, -28, 14, 11],
    [15, -32, 18, 14],
  ];
  const ripple = (x, z) => Math.sin(x * 1.3 + z * 0.82) * Math.cos(z * 1.02 - x * 0.36);
  function terrainHeight(x, z) {
    const bed = z <= nearBank && z >= farBank;
    if (bed) return -1.95 + 0.1 * ripple(x, z);
    const near = Math.max(Math.abs(x) - 3.7, z - 6.1, -z - 6.2);
    const out = T.MathUtils.smoothstep(near, 0, 4.2);
    let ridge = 0;
    for (const [px, pz, h, footprint] of hills) {
      const r = Math.hypot(x - px, z - pz);
      ridge = Math.max(ridge, h * Math.max(0, 1 - r / footprint) ** 1.17);
    }
    return 0.31 + out * (0.6 * ripple(x, z) + 0.12 * Math.sin(x * 4 - z * 3) + ridge);
  }
  for (let i = 0; i < vertices.count; i++) {
    const x = vertices.getX(i),
      z = vertices.getZ(i);
    const y = terrainHeight(x, z);
    vertices.setY(i, y);
    color
      .copy(brown)
      .lerp(green, 0.5 + 0.26 * ripple(x, z))
      .lerp(grey, 0.12 + 0.36 * T.MathUtils.smoothstep(y, 3, 12));
    if (y > 8.4 && Math.cos(x * 2.71 + z) > 0.1)
      color.lerp(snow, 0.52 * T.MathUtils.smoothstep(y, 8.4, 13.3));
    color.toArray(colors, i * 3);
  }
  terrain.setAttribute('color', new T.BufferAttribute(colors, 3));
  terrain.computeVertexNormals();
  const soil = m.gravel.clone();
  soil.color.set('#f2f1eb');
  soil.vertexColors = true;
  mesh(terrain, soil).castShadow = false;

  const rockShape = new T.IcosahedronGeometry(1, 2);
  const points = rockShape.attributes.position;
  for (let i = 0; i < points.count; i++) {
    const x = points.getX(i),
      y = points.getY(i),
      z = points.getZ(i);
    const r =
      1 + 0.13 * Math.sin(8.1 * z + 6.5 * x - 2.2 * y) + 0.076 * Math.cos(y * 10.0 + z * 6.8);
    points.setXYZ(i, r * x, r * y, r * z);
  }
  rockShape.computeVertexNormals();
  const rockMaterial = m.stone.clone();
  rockMaterial.color.set('#b8b4ab');
  const rocks = new T.InstancedMesh(rockShape, rockMaterial, 143);
  const matrix = new T.Object3D();
  for (let i = 0; i < rocks.count; i++) {
    const side = i % 2 ? 1 : -1;
    const x = side * (3.83 + random() ** 1.6 * 22.1);
    const z = i % 3 ? -8.65 + 17.8 * random() : (side > 0 ? 0.63 : -2.93) + (random() - 0.5) * 1.1;
    const bed = z < nearBank && z > farBank;
    const size = bed ? 0.29 + 0.67 * random() : 0.14 + random() ** 1.4 * 1.65;
    const y = terrainHeight(x, z) + (bed ? 0.42 : -0.05);
    matrix.position.set(x, y, z);
    matrix.rotation.set(random() * 0.8, random() * tau, (random() - 0.5) * 0.34);
    matrix.scale.set(size * (1 + random() * 0.8), size * (0.47 + random() * 0.7), size);
    matrix.updateMatrix();
    rocks.setMatrixAt(i, matrix.matrix);
    rocks.setColorAt(
      i,
      color
        .copy(grey)
        .lerp(green, 0.22 * random())
        .multiplyScalar(0.85 + 0.28 * random()),
    );
  }
  rocks.castShadow = rocks.receiveShadow = true;
  scene.add(rocks);

  const crowns = new T.InstancedMesh(new T.ConeGeometry(1, 1, 10), mat('#ffffff', 0.88), 5 * 47);
  const trunks = new T.InstancedMesh(new T.CylinderGeometry(0.047, 0.115, 1, 8), m.wood, 47);
  for (let i = 0; i < trunks.count; i++) {
    const x = (i % 2 ? 1 : -1) * (4.33 + random() * 23.7);
    const z = (i % 3 ? 1 : -1) * (3.02 + random() * 21.3);
    const y = terrainHeight(x, z);
    const height = 2.2 + 3.7 * random();
    matrix.position.set(x, y + 0.41 * height, z);
    matrix.rotation.set(0.02, random() * tau, -0.04);
    matrix.scale.set(1, height * 0.82, 1);
    matrix.updateMatrix();
    trunks.setMatrixAt(i, matrix.matrix);
    for (let tier = 0; tier < 5; tier++) {
      const radius = height * (0.204 - tier * 0.031) * (0.9 + random() * 0.16);
      matrix.position.set(x + (random() - 0.5) * 0.18, y + (0.36 + tier * 0.135) * height, z);
      matrix.scale.set(radius, height * (0.46 - 0.046 * tier), radius * (0.75 + 0.17 * random()));
      matrix.rotation.y += 2.4;
      matrix.updateMatrix();
      crowns.setMatrixAt(5 * i + tier, matrix.matrix);
      crowns.setColorAt(
        5 * i + tier,
        color
          .set('#43594b')
          .lerp(green, (tier + random()) * 0.1)
          .multiplyScalar(0.7 + 0.2 * random()),
      );
    }
  }
  for (const trees of [crowns, trunks]) {
    trees.castShadow = trees.receiveShadow = true;
    scene.add(trees);
  }

  // The river is an animated surface. The bridge contact uses the rigid-body solver.
  const time = { value: 0 };
  const river = mat('#4f8586', 0.3, 0.1);
  river.onBeforeCompile = (shader) => {
    shader.uniforms.riverTime = time;
    shader.vertexShader =
      'varying vec2 streamPosition;\n' +
      shader.vertexShader.replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\nstreamPosition = position.xy;',
      );
    shader.fragmentShader =
      'uniform float riverTime;\nvarying vec2 streamPosition;\n' +
      shader.fragmentShader.replace(
        '#include <color_fragment>',
        `
        #include <color_fragment>
        vec2 p = streamPosition;
        float meander = .47 * sin(p.x * .8 - riverTime * 1.38 + p.y * 2.6);
        float ripples = sin(p.y * 17.8 + p.x * 1.9 + meander - riverTime * 2.45);
        float deep = .50 + .50 * sin(p.x * 2.65 + p.y * 9.13 + meander - riverTime * 2.2);
        float light = .5 + .5 * cos(p.x * 4.1 - p.y * 11.5 - riverTime * 2.6);
        float foam = smoothstep(.87, .99, deep * (.67 + .33 * light)) * (.23 + .77 * smoothstep(.86, 1.69, abs(p.y)));
        diffuseColor.rgb *= .84 + .24 * deep + .095 * ripples;
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.41, .58, .58), foam * .82);
      `,
      );
  };
  const surface = mesh(new T.PlaneGeometry(65, nearBank - farBank), river, [
    0,
    waterY,
    (nearBank + farBank) / 2,
  ]);
  surface.rotation.x = -Math.PI / 2;
  surface.castShadow = false;

  // Utility shelter and stone path give the far landing a destination.
  const cabin = new T.Group();
  cabin.position.set(1.51, 0.4, -7.02);
  cabin.rotation.y = -0.22;
  scene.add(cabin);
  box([0, 0.19, 0], [3.11, 0.38, 2.14], m.stone, cabin);
  box([0, 1.29, 0], [2.95, 1.91, 2.0], m.wood, cabin);
  box([0.49, 1.13, 1.03], [0.75, 1.67, 0.09], m.iron, cabin);
  box([-0.71, 1.55, 1.036], [0.69, 0.61, 0.08], m.black, cabin);
  for (const side of [-1, 1]) {
    const roof = box([side * 0.77, 2.35, 0], [1.81, 0.14, 2.41], m.iron, cabin);
    roof.rotation.z = -0.36 * side;
    rod([side * 1.45, 0.38, 1.06], [side * 1.45, 2.06, 1.06], 0.061, m.paint, cabin);
  }
  box([-1.09, 2.67, -0.38], [0.23, 0.79, 0.24], m.stone, cabin);
  for (let i = 0; i < 14; i++) {
    const z = mix(-6.8, -5.52, i / 13);
    box([mix(1.29, 0, i / 13), 0.39, z], [1.35, 0.09, 0.079], m.wood);
  }
  return {
    update(seconds) {
      time.value = seconds;
    },
  };
}
