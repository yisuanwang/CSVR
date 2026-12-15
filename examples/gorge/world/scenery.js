import * as T from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

export function randomness(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
}

export function packStatic({ scene, mesh }) {
  scene.updateMatrixWorld(true);
  const groups = new Map();
  scene.traverseVisible((part) => {
    if (!part.isMesh || part.material.transparent || !part.geometry.getAttribute('uv')) return;
    const key = `${part.material.uuid}/${part.receiveShadow}/${part.castShadow}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(part);
  });
  for (const group of groups.values()) {
    if (group.length < 2) continue;
    const source = group.map((item) =>
      (item.geometry.index ? item.geometry.toNonIndexed() : item.geometry.clone()).applyMatrix4(
        item.matrixWorld,
      ),
    );
    const geo = mergeGeometries(source);
    source.forEach((g) => g.dispose());
    if (!geo) continue;
    const merged = mesh(geo, group[0].material);
    merged.castShadow = group[0].castShadow;
    merged.receiveShadow = group[0].receiveShadow;
    group.forEach((item) => item.removeFromParent());
  }
}
