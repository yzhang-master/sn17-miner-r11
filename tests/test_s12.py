from miner import gate
from miner.wrap import FILL, unwrap, wrap

MODULE = """export default function generate(THREE) {
  const root = new THREE.Group();
  const part = new THREE.Mesh(new THREE.BoxGeometry(2, 1, 1), new THREE.MeshStandardMaterial({ color: 0x884422 }));
  part.rotation.y = 0.6;
  root.add(part);
  return root;
}
"""


def test_keep_margin_is_point_four():
    assert gate.KEEP_MARGIN == 0.4


def test_tight_fit_bakes_and_fills_99_9_percent():
    wrapped = wrap(MODULE)
    assert FILL == 0.999
    assert "__flip404" in wrapped and "__finite404" in wrapped
    assert wrapped.count("export default") == 1
    assert unwrap(wrapped) == MODULE
