from __future__ import annotations

import re

TILT_DEGREES = 15
LOW = 0.5
THIN = 0.25
FILL = 0.999

WRAPPER = """
function __bounds404(THREE, root) {
  // World-space box of everything drawn. Meshes, lines and points: every vertex. InstancedMesh: the corners
  // of the geometry's own box under each instance matrix (never smaller than the true box). Box3.setFromObject
  // is not used: it can rely on cached or stale bounding boxes.
  root.updateMatrixWorld(true);
  const box = new THREE.Box3(), point = new THREE.Vector3(), matrix = new THREE.Matrix4();
  root.traverse((node) => {
    const geometry = node.geometry;
    const position = geometry && geometry.attributes ? geometry.attributes.position : undefined;
    if (!position || node.visible === false) return;
    if (node.isInstancedMesh) {
      geometry.computeBoundingBox();
      const g = geometry.boundingBox;
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, matrix);
        matrix.premultiply(node.matrixWorld);
        for (let c = 0; c < 8; c++) {
          point.set(c & 1 ? g.max.x : g.min.x, c & 2 ? g.max.y : g.min.y, c & 4 ? g.max.z : g.min.z).applyMatrix4(matrix);
          box.expandByPoint(point);
        }
      }
    } else {
      for (let k = 0; k < position.count; k++) {
        box.expandByPoint(point.fromBufferAttribute(position, k).applyMatrix4(node.matrixWorld));
      }
    }
  });
  return box;
}

function __flip404(geometry) {
  // A mirroring transform baked into the vertices reverses every triangle's winding; restore it so the
  // faces keep pointing outward.
  const index = geometry.index;
  if (index) {
    const a = index.array;
    for (let i = 0; i + 2 < a.length; i += 3) {
      const t = a[i + 1];
      a[i + 1] = a[i + 2];
      a[i + 2] = t;
    }
    index.needsUpdate = true;
    return;
  }
  for (const name in geometry.attributes) {
    const attribute = geometry.attributes[name];
    if (attribute.isInterleavedBufferAttribute) continue;
    const size = attribute.itemSize, a = attribute.array;
    for (let v = 0; v + 2 < attribute.count; v += 3) {
      for (let k = 0; k < size; k++) {
        const i = (v + 1) * size + k, j = (v + 2) * size + k;
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
      }
    }
    attribute.needsUpdate = true;
  }
}

function __finite404(geometry, isMesh) {
  // A position the model computed as NaN or Infinity makes every bounding box NaN, so nothing would be fitted.
  // Collapse each triangle that uses one onto a point of the object (it was never drawn anyway); in lines and
  // points, move the vertex onto a good one.
  const position = geometry.attributes.position;
  if (position.isInterleavedBufferAttribute) return;
  const a = position.array, size = position.itemSize, count = position.count;
  const bad = (v) => {
    for (let k = 0; k < size; k++) if (!Number.isFinite(a[v * size + k])) return true;
    return false;
  };
  let anchor = -1;
  for (let v = 0; v < count && anchor < 0; v++) if (!bad(v)) anchor = v;
  if (anchor < 0) return;
  const copy = (to, from) => {
    for (let k = 0; k < size; k++) a[to * size + k] = a[from * size + k];
  };
  let changed = false;
  if (isMesh && geometry.index) {
    const index = geometry.index.array;
    for (let i = 0; i + 2 < index.length; i += 3) {
      if (bad(index[i]) || bad(index[i + 1]) || bad(index[i + 2])) {
        index[i + 1] = index[i];
        index[i + 2] = index[i];
        geometry.index.needsUpdate = true;
      }
    }
  } else if (isMesh) {
    for (let v = 0; v + 2 < count; v += 3) {
      if (bad(v) || bad(v + 1) || bad(v + 2)) {
        const keep = !bad(v) ? v : !bad(v + 1) ? v + 1 : !bad(v + 2) ? v + 2 : anchor;
        copy(v, keep);
        copy(v + 1, keep);
        copy(v + 2, keep);
        changed = true;
      }
    }
  }
  for (let v = 0; v < count; v++) {
    if (bad(v)) {
      copy(v, anchor);
      changed = true;
    }
  }
  if (changed) position.needsUpdate = true;
}

function __bake404(THREE, root) {
  // Every drawn part, moved into one flat group with its world transform baked into its own geometry
  // (InstancedMesh: into its instance matrices), so no part below the group is rotated or scaled.
  root.updateMatrixWorld(true);
  const parts = [];
  root.traverse((node) => {
    const geometry = node.geometry;
    if (!(node.isMesh || node.isLine || node.isPoints) || !geometry || !geometry.attributes ||
        !geometry.attributes.position) return;
    let shown = true;
    for (let n = node; n; n = n.parent) if (n.visible === false) shown = false;
    parts.push([node, node.matrixWorld.clone(), shown]);
  });
  const flat = new THREE.Group();
  const matrix = new THREE.Matrix4();
  for (const [node, world, shown] of parts) {
    if (!world.elements.every(Number.isFinite)) {  // a part with a broken transform cannot be placed: drop it
      if (node.parent) node.parent.remove(node);
      continue;
    }
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, matrix);
        node.setMatrixAt(i, matrix.premultiply(world));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
    } else {
      const geometry = node.geometry.clone();
      geometry.applyMatrix4(world);
      if (node.isMesh && world.determinant() < 0) __flip404(geometry);
      node.geometry = geometry;
    }
    node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
    node.updateMatrix();
    node.visible = shown;
    flat.add(node);
  }
  return flat;
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__model(THREE));
  root.traverse((node) => {
    const geometry = node.geometry;
    if ((node.isMesh || node.isLine || node.isPoints) && geometry && geometry.attributes &&
        geometry.attributes.position) __finite404(geometry, node.isMesh);
  });
  const level = __bounds404(THREE, root).getSize(new THREE.Vector3());
  const long = Math.max(level.x, level.z), narrow = Math.min(level.x, level.z);
__POSE__  const flat = __bake404(THREE, root);
  // Fit with exactly the validator's measurement (render-service-js post-validate.js: non-precise
  // Box3.setFromObject). After the bake it is the true extent, except for rotated instances.
  flat.traverse((node) => {  // drop cached boxes so we and the validator both measure fresh ones
    if (node.geometry) node.geometry.boundingBox = null;
    if (node.isInstancedMesh) node.boundingBox = null;
  });
  const box = new THREE.Box3().setFromObject(flat);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = %(fill)s / extent;
    flat.scale.setScalar(scale);
    flat.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return flat;
}
""" % {"low": LOW, "thin": THIN, "tilt": TILT_DEGREES, "fill": FILL}

_EXPORT = re.compile(r"export\s+default\s+function\s+generate\s*\(")
_FENCE = re.compile(r"```(?:javascript|js)?\s*\n([\s\S]*?)\n```")


def extract(text: str) -> str | None:
    blocks = _FENCE.findall(text)
    source = (blocks[-1] if blocks else text).strip()
    return source if _EXPORT.search(source) else None


AUTO_POSE = """  if (level.y < %(low)s * long && narrow >= %(thin)s * long) {
    root.rotation.x = %(tilt)s * Math.PI / 180;
  }
""" % {"low": LOW, "thin": THIN, "tilt": TILT_DEGREES}


def pose_code(pose: tuple[int, int] | None) -> str:
    if pose is None:
        return AUTO_POSE
    tilt, yaw = (int(v) for v in pose)
    return f"  root.rotation.set({tilt} * Math.PI / 180, {yaw} * Math.PI / 180, 0);\n"


def wrap(source: str, pose: tuple[int, int] | None = None) -> str:
    if source.count("export default") != 1:
        raise ValueError("module must have exactly one default export")
    body = _EXPORT.sub("function __model(", source, count=1)
    return body.rstrip() + "\n" + WRAPPER.replace("__POSE__", pose_code(pose))


def unwrap(wrapped: str) -> str:
    body = wrapped.split("\nfunction __bounds404(THREE, root) {", 1)[0]
    return body.replace("function __model(", "export default function generate(", 1).rstrip() + "\n"


def fallback(color: str = "8a8a8a") -> str:
    return wrap(
        "export default function generate(THREE) {\n"
        f"  const material = new THREE.MeshStandardMaterial({{ color: 0x{color}, roughness: 0.6 }});\n"
        "  return new THREE.Mesh(new THREE.SphereGeometry(0.5, 48, 32), material);\n"
        "}\n"
    )
