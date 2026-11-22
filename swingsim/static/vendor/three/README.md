# three.js (vendored)

Vendored so SwingSim works offline in the lab. The files are unmodified and were downloaded once on 2026-10-17.

| File | Version | Source URL | SHA-256 |
|---|---|---|---|
| `three.module.min.js` | three 0.170.0 (r170) | https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.min.js | `08fd7545d13d2c7fb65ab691530a802dafefd638596501854f267d0fb13c39e7` |
| `addons/controls/OrbitControls.js` | three 0.170.0 | https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/OrbitControls.js | `80efaadea4f8a636a65fb0bd08bfef62f3d93a0bb94e2e7500f23176c5c07f4e` |
| `LICENSE` | MIT, Copyright © 2010-2024 three.js authors | https://cdn.jsdelivr.net/npm/three@0.170.0/LICENSE | |

`index.html` maps the bare specifier `three` to `three.module.min.js`, and `three/addons/` to `addons/`, with an import map. OrbitControls imports `from 'three'`.

To check a copy, run `sha256sum three.module.min.js addons/controls/OrbitControls.js` and compare with the table.
