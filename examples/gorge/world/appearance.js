function uniform(T, mesh, seat) {
  // Recolor the separate copy of the mesh. The original logo texture is omitted.
  mesh.geometry = mesh.geometry.clone();
  const points = mesh.geometry.attributes.position;
  const rgb = new Float32Array(points.count * 3);
  const coat = new T.Color(seat === 0 ? '#247f9e' : '#d86732');
  const helmet = new T.Color(seat === 0 ? '#d9e1dc' : '#ead58e');
  const trim = new T.Color('#c3c6b0');
  const collar = new T.Color('#394b51');
  const trousers = new T.Color('#34434a');
  const rubber = new T.Color('#23282c');
  const face = new T.Color(seat === 0 ? '#a87963' : '#bb8a6f');
  const visor = new T.Color('#344c55');
  for (let i = 0; i < points.count; i++) {
    const front = points.getX(i);
    const side = Math.abs(points.getY(i));
    const height = points.getZ(i);
    let color = coat;
    if (height < 0.13 || side > 0.48) color = rubber;
    else if (height < 0.72) color = trousers;
    else if (height < 0.8 || (height > 1.2 && height < 1.28)) color = collar;
    else if (height > 1.36 || (height > 1.27 && front < 0.035)) color = helmet;
    else if (height > 1.3) color = height < 1.334 ? face : visor;
    else if (Math.abs(height - 1.007) < 0.024 || (side > 0.32 && side < 0.36)) color = trim;
    color.toArray(rgb, i * 3);
  }
  mesh.geometry.setAttribute('color', new T.BufferAttribute(rgb, 3));
  mesh.material = new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.73 });
  mesh.castShadow = mesh.receiveShadow = true;
}

function relaxedPose(T, walking) {
  const tracks = walking.tracks.map((track) => {
    const interpolate = track.createInterpolant();
    const mean = Array.from(interpolate.evaluate(0));
    const rotation = mean.length === 4;
    for (let sample = 1; sample < 8; sample++) {
      const value = interpolate.evaluate((walking.duration * sample) / 8);
      if (rotation) {
        const q = new T.Quaternion().fromArray(mean);
        q.slerp(new T.Quaternion().fromArray(value), 1 / (sample + 1)).toArray(mean);
      } else {
        for (let k = 0; k < mean.length; k++) mean[k] += (value[k] - mean[k]) / (sample + 1);
      }
    }
    return new track.constructor(track.name, [0], mean);
  });
  return new T.AnimationClip('Relaxed stance', 1, tracks);
}

export const cargoLook = { uniform, relaxedPose };
