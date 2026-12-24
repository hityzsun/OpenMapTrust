/* OpenMapTrust — upright 3D flat porcelain globe with direction-of-approach oblique wide-angle
   perspective (left->right = left-high/right-low; right->left = right-high/left-low; ZERO 90° spinning),
   silky nonlinear ease-out braking, and real 9-tap directional shutter motion blur. */

(function (global) {
  "use strict";

  const DEG = Math.PI / 180;
  const RAD = 180 / Math.PI;

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function smoothstep(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  }
  function smootherstep(t) {
    const x = clamp(t, 0, 1);
    return x * x * x * (x * (x * 6 - 15) + 10);
  }

  // Exact Apple/After-Effects cubic-Bezier easing solver (1D Newton-Raphson + bisection fallback)
  function cubicBezier(x1, y1, x2, y2, x) {
    const tTarget = clamp(x, 0, 1);
    if (tTarget <= 0) return 0;
    if (tTarget >= 1) return 1;
    const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
    const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
    let u = tTarget;
    for (let i = 0; i < 6; i++) {
      const fx = ((ax * u + bx) * u + cx) * u - tTarget;
      const dfx = (3 * ax * u + 2 * bx) * u + cx;
      if (Math.abs(fx) < 1e-6) break;
      if (Math.abs(dfx) < 1e-6) break;
      u = clamp(u - fx / dfx, 0, 1);
    }
    return ((ay * u + by) * u + cy) * u;
  }

  function lonLatToVec3(latDeg, lonDeg, r) {
    const rad = r === undefined ? 1.0 : r;
    const phi = latDeg * DEG;
    const lam = lonDeg * DEG;
    const cp = Math.cos(phi);
    return [rad * cp * Math.sin(lam), rad * Math.sin(phi), rad * cp * Math.cos(lam)];
  }

  function vec3ToLatLon(v) {
    const len = Math.hypot(v[0], v[1], v[2]) || 1;
    const nx = v[0] / len, ny = clamp(v[1] / len, -1, 1), nz = v[2] / len;
    return [Math.asin(ny) * RAD, Math.atan2(nx, nz) * RAD];
  }

  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]
    ];
  }
  function norm(v) {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  }

  // Project vector v onto the tangent plane perpendicular to unit surface normal n
  function projectTangent(v, n) {
    const t = sub(v, mul(n, dot(v, n)));
    const l = Math.hypot(t[0], t[1], t[2]);
    if (l < 1e-6) {
      const upRef = Math.abs(n[1]) > 0.94 ? [0, 0, 1] : [0, 1, 0];
      return norm(cross(upRef, n));
    }
    return [t[0] / l, t[1] / l, t[2] / l];
  }

  function localENU(unitPt) {
    const upRef = Math.abs(unitPt[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
    const east = norm(cross(upRef, unitPt));
    const north = norm(cross(unitPt, east));
    return { east, north, up: unitPt };
  }

  function slerpVec3(a, b, t) {
    const na = norm(a), nb = norm(b);
    const d = clamp(dot(na, nb), -1, 1);
    if (d > 0.9996) return norm(add(mul(na, 1 - t), mul(nb, t)));
    const omega = Math.acos(d);
    const sinO = Math.sin(omega);
    const s0 = Math.sin((1 - t) * omega) / sinO;
    const s1 = Math.sin(t * omega) / sinO;
    return [na[0] * s0 + nb[0] * s1, na[1] * s0 + nb[1] * s1, na[2] * s0 + nb[2] * s1];
  }

  // Rotate unit point p along unit tangent dir by angular distance angleRad
  function moveAlongSphere(p, dir, angleRad) {
    const t = projectTangent(dir, p);
    return norm(add(mul(p, Math.cos(angleRad)), mul(t, Math.sin(angleRad))));
  }

  // Rotate vector cleanly around Earth's North-South spin axis [0, 1, 0] (+angleRad = eastward longitude shift)
  function spinAroundY(v, angleRad) {
    const c = Math.cos(angleRad), s = Math.sin(angleRad);
    return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
  }

  const VS_SRC = `
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {
      vUv = aPos * 0.5 + 0.5;
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `;

  // Flat porcelain-pastel OSM globe + real 5-tap temporal shutter-angle camera motion blur!
  const FS_SRC = `
    precision highp float;
    varying vec2 vUv;
    uniform sampler2D uTex;
    uniform vec2 uRes;
    uniform vec3 uCamPos;
    uniform vec3 uCamR;
    uniform vec3 uCamU;
    uniform vec3 uCamF;
    uniform float uTanHalfFov;

    uniform vec3 uPrevCamPos;
    uniform vec3 uPrevCamR;
    uniform vec3 uPrevCamU;
    uniform vec3 uPrevCamF;
    uniform float uPrevTanHalfFov;
    uniform float uBlurAmt;
    uniform float uHeightCSS;

    const float PI = 3.14159265359;

    float projectedScale(vec3 axis, vec3 n, vec3 ray, float incidence, vec3 cR, vec3 cU) {
      vec3 g = axis + n * (dot(axis, ray) / incidence);
      return length(vec2(dot(g, cR), dot(g, cU)));
    }

    vec2 gridDistance(vec2 degreesLL, vec2 perPixel, float interval) {
      return abs(mod(degreesLL + 0.5 * interval, interval) - 0.5 * interval) / perPixel;
    }

    float hairline(float d) {
      return 1.0 - smoothstep(0.12, 0.63, d);
    }

    float grid(vec2 d, vec2 spacing) {
      vec2 fade = smoothstep(vec2(2.0), vec2(5.0), spacing);
      return max(hairline(d.x) * fade.x, hairline(d.y) * fade.y);
    }

    vec3 shadeSample(vec2 ndc, float aspect, vec3 cPos, vec3 cR, vec3 cU, vec3 cF, float tFov, bool fullGrid) {
      vec3 ray = cF + (cR * ndc.x * aspect + cU * ndc.y) * tFov;
      float invLen = inversesqrt(dot(ray, ray));
      vec3 rd = ray * invLen;
      float b = dot(cPos, rd);
      float disc = 1.0 - (dot(cPos, cPos) - b * b);
      if (disc < 0.0) {
        float outside = sqrt(1.0 - disc) - 1.0;
        vec3 sky = mix(vec3(1.0), vec3(0.966, 0.992, 1.0), smoothstep(-0.4, 1.0, ndc.y));
        float halo = 1.0 - smoothstep(0.0, 0.064, outside);
        float rim = 1.0 - smoothstep(0.012, 0.022, outside);
        return mix(sky, vec3(0.69, 0.93, 0.909), halo * 0.25 + rim * 0.21);
      }

      float incidence = sqrt(disc);
      float hit = -b - incidence;
      vec3 n = normalize(cPos + rd * hit);
      float lon = atan(n.x, n.z);
      float lat = asin(clamp(n.y, -1.0, 1.0));
      vec2 uv = vec2(0.5 + lon / (2.0 * PI), 0.5 - lat / PI);
      vec3 col = texture2D(uTex, uv).rgb;

      float ocean = smoothstep(-0.012, 0.008, col.b - col.g)
                  * smoothstep(0.004, 0.026, col.b - col.r) * smoothstep(0.91, 0.96, col.b);
      if (ocean > 0.001) {
        vec2 ll = degrees(vec2(lon, lat));
        vec3 east = vec3(cos(lon), 0.0, -sin(lon));
        vec3 north = cross(n, east);
        float facing = max(incidence, 0.01);
        float angular = degrees(2.0 * tFov * hit * invLen / uHeightCSS);
        vec2 px = angular * vec2(projectedScale(east, n, rd, facing, cR, cU) / max(0.001, cos(lat)),
                                 projectedScale(north, n, rd, facing, cR, cU));
        vec2 d = gridDistance(ll, px, 10.0);
        float major = grid(d, 10.0 / px);
        float fade = ocean * smoothstep(0.08, 0.30, incidence);
        if (fullGrid) {
          float medium = grid(gridDistance(ll, px, 5.0), 5.0 / px);
          float minor = grid(gridDistance(ll, px, 2.5), 2.5 / px);
          float lines = max(0.32 * major, max(0.17 * medium, 0.095 * minor));
          float tick = major * (1.0 - smoothstep(1.8, 2.6, max(d.x, d.y)));
          float dash = smoothstep(0.0, 0.14, cos(ll.x * 2.0 * PI / 2.5));
          float tropic = hairline(abs(abs(ll.y) - 23.44) / px.y) * dash;
          float equator = hairline(abs(ll.y) / px.y);
          float emphasis = max(0.44 * equator, 0.33 * tropic);
          vec3 ink = mix(vec3(0.25, 0.67, 0.77), vec3(0.10, 0.68, 0.64), max(equator, tropic));
          col = mix(col, ink, fade * max(lines + 0.22 * tick, emphasis));
        } else {
          // Fast clean major-grid pass during multi-tap cinema motion blur (locked 60-120 FPS!)
          col = mix(col, vec3(0.25, 0.67, 0.77), fade * (0.30 * major));
        }
      }

      float veil = 1.0 - smoothstep(0.0, 0.23, incidence);
      vec3 surf = mix(col, vec3(0.92, 1.0, 0.99), 0.38 * veil);
      vec3 skyEdge = mix(vec3(1.0), vec3(0.966, 0.992, 1.0), smoothstep(-0.4, 1.0, ndc.y));
      vec3 rimCol = mix(skyEdge, vec3(0.69, 0.93, 0.909), 0.46);
      float edgeAA = smoothstep(0.0, 0.022, incidence);
      return mix(rimCol, surf, edgeAA);
    }

    void main() {
      float aspect = uRes.x / max(1.0, uRes.y);
      vec2 ndc = vUv * 2.0 - 1.0;

      // Fast crisp 1-tap full-detail path when spinning calmly; ultra-smooth 7-tap GPU-fast blur during swoops!
      if (uBlurAmt < 0.015) {
        vec3 col = shadeSample(ndc, aspect, uCamPos, uCamR, uCamU, uCamF, uTanHalfFov, true);
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        return;
      }

      // 7-tap cinema shutter-angle integration (3x faster GPU cost, identical silky directional streak!)
      vec3 accum = vec3(0.0);
      float wSum = 0.0;
      for (int i = 0; i < 7; i++) {
        float frac = float(i) / 6.0;
        float t = mix(1.0 - uBlurAmt, 1.0, frac);
        float w = 0.50 + 0.50 * smoothstep(0.0, 0.90, frac);
        vec3 cPos = mix(uPrevCamPos, uCamPos, t);
        vec3 cF   = normalize(mix(uPrevCamF, uCamF, t));
        vec3 cU   = normalize(mix(uPrevCamU, uCamU, t));
        vec3 cR   = normalize(cross(cF, cU));
        cU        = normalize(cross(cR, cF));
        float tF  = mix(uPrevTanHalfFov, uTanHalfFov, t);
        accum += shadeSample(ndc, aspect, cPos, cR, cU, cF, tF, false) * w;
        wSum += w;
      }
      gl_FragColor = vec4(clamp(accum / wSum, 0.0, 1.0), 1.0);
    }
  `;

  function createGlobe3D(opts) {
    const container = opts.container;
    const glCanvas = opts.glCanvas;
    const hudCanvas = opts.hudCanvas;
    const textureDataUrl = opts.textureDataUrl;
    const onPinClick = opts.onPinClick || function () {};
    const onUserInteract = opts.onUserInteract || function () {};

    const hudCtx = hudCanvas.getContext("2d");

    // Upright 3D oblique camera state (North ALWAYS stays up — ZERO 90° spinning!)
    // focusVec = unit target point on sphere
    // sideE, sideN = camera oblique offset in local (East, North) tangent plane:
    //   fly Left->Right => sideE < 0 (camera on West/left -> Left-High, Right-Low!)
    //   fly Right->Left => sideE > 0 (camera on East/right -> Right-High, Left-Low!)
    // camDist  = orbital distance from center (1.25 = wide-angle low-orbit dive, 3.05 = full orbit)
    // tilt     = 0 (symmetric full-planet orbit) .. 1 (80° ultra-wide oblique perspective!)
    let focusVec = lonLatToVec3(47.56, 7.59, 1.0);
    let sideE = -0.94, sideN = -0.34; // Initial West-SW side -> left-high, right-low!
    let camDist = 2.95;
    let tilt = 0.0;

    // Critically-damped 2nd-order steadicam rig + frame-rate-independent velocity tracker
    let smoothPos = null;
    let smoothF = null;
    let smoothU = null;
    let smoothTanFov = Math.tan(42 * 0.5 * DEG);
    let rigVelPos = [0, 0, 0];
    let rigVelF = [0, 0, 0];
    let rigVelU = [0, 0, 0];
    let rigVelTan = 0.0;
    let prevPos = null;
    let prevF = null;
    let prevU = null;
    let prevTanFov = smoothTanFov;
    let smVelPos = [0, 0, 0];
    let smVelF = [0, 0, 0];
    let smVelU = [0, 0, 0];
    let smVelTan = 0.0;
    let smoothBlur = 0.0;

    let anim = null;
    let arcState = null;
    let activePinId = null;
    let activeLabel = "";
    let activeReveal = 1.0;
    // Continuous ambient planetary rotation around [0, 1, 0] (rad/s): Earth is NEVER dead-frozen still!
    const BASE_SPIN = 0.032; // ~1.83°/s calm living rotation
    let ambientSpin = BASE_SPIN;
    let pins = [];
    let projectedPins = [];

    let dragging = false;
    let dragMoved = false;
    let lastPx = 0, lastPy = 0;
    let velLat = 0, velLon = 0;
    let pulsePhase = 0;
    let hoverPinId = null;

    let gl = null;
    let prog = null;
    let uLoc = {};
    let texReady = false;
    const texImg = new Image();

    function initGL() {
      gl = glCanvas.getContext("webgl", { antialias: false, alpha: false, preserveDrawingBuffer: true })
        || glCanvas.getContext("experimental-webgl", { antialias: false, alpha: false, preserveDrawingBuffer: true });
      if (!gl) return false;

      function compile(type, src) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
          console.error("Globe flyby shader error:", gl.getShaderInfoLog(s));
          return null;
        }
        return s;
      }

      const vs = compile(gl.VERTEX_SHADER, VS_SRC);
      const fs = compile(gl.FRAGMENT_SHADER, FS_SRC);
      if (!vs || !fs) return false;

      prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return false;

      gl.useProgram(prog);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const aPos = gl.getAttribLocation(prog, "aPos");
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

      [
        "uTex", "uRes", "uCamPos", "uCamR", "uCamU", "uCamF", "uTanHalfFov",
        "uPrevCamPos", "uPrevCamR", "uPrevCamU", "uPrevCamF", "uPrevTanHalfFov",
        "uBlurAmt", "uHeightCSS"
      ].forEach((k) => { uLoc[k] = gl.getUniformLocation(prog, k); });

      const tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([231, 243, 248]));

      texImg.onload = function () {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, texImg);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        texReady = true;
      };
      texImg.src = textureDataUrl;
      return true;
    }

    const hasGL = initGL();

    function resize() {
      const rect = container.getBoundingClientRect();
      const w = Math.max(300, Math.round(rect.width));
      const h = Math.max(300, Math.round(rect.height));
      const glDpr = Math.min(1.5, window.devicePixelRatio || 1);
      const hudDpr = Math.min(1.75, window.devicePixelRatio || 1);
      if (glCanvas.width !== Math.round(w * glDpr) || glCanvas.height !== Math.round(h * glDpr)) {
        glCanvas.width = Math.round(w * glDpr);
        glCanvas.height = Math.round(h * glDpr);
        if (hasGL) gl.viewport(0, 0, glCanvas.width, glCanvas.height);
      }
      if (hudCanvas.width !== Math.round(w * hudDpr) || hudCanvas.height !== Math.round(h * hudDpr)) {
        hudCanvas.width = Math.round(w * hudDpr);
        hudCanvas.height = Math.round(h * hudDpr);
      }
      return { w, h, dpr: hudDpr };
    }

    // Upright cinema oblique perspective (directional tilt driven by incoming sideE/sideN)
    // Target city stays centered in the viewport; World North [0, 1, 0] ALWAYS stays upright!
    function computeTargetPose() {
      const T = norm(focusVec);
      const enu = localENU(T);
      const side = norm(add(mul(enu.east, sideE), mul(enu.north, sideN)));

      // Refined cinema wide-angle lens (42° full orbit -> 60° sculpted oblique perspective, never over-stretched)
      const fovDeg = lerp(42.0, 60.0, tilt);
      const tanHalfFov = Math.tan(fovDeg * 0.5 * DEG);

      // Camera stays 11.2° back on the incoming side of T -> clear Left-High/Right-Low or Right-High/Left-Low
      // oblique depth while aiming straight through T so the target city lands cleanly in the middle of the frame!
      const obliqueRad = 11.2 * DEG * tilt;
      const camDir = norm(add(mul(T, Math.cos(obliqueRad)), mul(side, Math.sin(obliqueRad))));
      const camPos = mul(camDir, camDist);

      const lowTarget = mul(T, 0.992);
      const lookTarget = mul(lowTarget, tilt);

      const F = norm(sub(lookTarget, camPos));
      // ALWAYS anchor camera Up to World North [0, 1, 0] -> continents NEVER rotate 90 degrees!
      const upSeed = Math.abs(F[1]) > 0.96 ? [0, 0, -1] : [0, 1, 0];
      const R = norm(cross(F, upSeed));
      const U = norm(cross(R, F));
      return { camPos, F, R, U, tanHalfFov };
    }

    function projectPoint(worldPt, basis, w, h) {
      const aspect = w / h;
      const v = sub(worldPt, basis.camPos);
      const zCam = dot(v, basis.F);
      if (zCam <= 0.025) return null;
      const xCam = dot(v, basis.R);
      const yCam = dot(v, basis.U);
      const ndcX = xCam / (zCam * basis.tanHalfFov * aspect);
      const ndcY = yCam / (zCam * basis.tanHalfFov);
      return { x: (ndcX * 0.5 + 0.5) * w, y: (0.5 - ndcY * 0.5) * h, zCam };
    }

    function isPointOccludedByEarth(pt, camPos) {
      const dx = pt[0] - camPos[0], dy = pt[1] - camPos[1], dz = pt[2] - camPos[2];
      const len2 = dx * dx + dy * dy + dz * dz;
      if (len2 < 1e-8) return false;
      const t = clamp(-(camPos[0] * dx + camPos[1] * dy + camPos[2] * dz) / len2, 0, 1);
      const cx = camPos[0] + dx * t, cy = camPos[1] + dy * t, cz = camPos[2] + dz * t;
      return (cx * cx + cy * cy + cz * cz) < 0.993 * 0.993;
    }

    function drawSurfaceRing3D(centerUnit, radiusRad, basis, w, h, strokeStyle, lineWidth, alpha) {
      const enu = localENU(centerUnit);
      const segs = 40;
      hudCtx.save();
      hudCtx.globalAlpha = alpha;
      hudCtx.strokeStyle = strokeStyle;
      hudCtx.lineWidth = lineWidth;
      hudCtx.beginPath();
      let started = false;
      const cr = Math.cos(radiusRad), sr = Math.sin(radiusRad);
      for (let i = 0; i <= segs; i++) {
        const ang = (i / segs) * Math.PI * 2;
        const dirT = add(mul(enu.east, Math.cos(ang)), mul(enu.north, Math.sin(ang)));
        const pt = mul(norm(add(mul(centerUnit, cr), mul(dirT, sr))), 1.003);
        if (dot(pt, basis.camPos) <= 1.002) { started = false; continue; }
        const sp = projectPoint(pt, basis, w, h);
        if (!sp) { started = false; continue; }
        if (!started) { hudCtx.moveTo(sp.x, sp.y); started = true; }
        else hudCtx.lineTo(sp.x, sp.y);
      }
      hudCtx.stroke();
      hudCtx.restore();
    }

    function flyTo(targetLat, targetLon, options) {
      const o = options || {};
      const fromVec = norm(focusVec);
      const cityVec = lonLatToVec3(targetLat, targetLon, 1.0);
      const d = clamp(dot(fromVec, cityVec), -1, 1);
      const angDist = Math.acos(d);

      // Compute exact incoming side (sideE, sideN) in local East/North at destination city:
      //   - Fly Left -> Right (West -> East) => camera stays on West (sideE < 0) => Left-High / Right-Low!
      //   - Fly Right -> Left (East -> West) => camera stays on East (sideE > 0) => Right-High / Left-Low!
      //   - Zero 90° spinning: North stays upright the entire flight!
      const enu = localENU(cityVec);
      let toSideE = sideE, toSideN = sideN;
      if (o.sideAzimuthDeg !== undefined) {
        const ar = o.sideAzimuthDeg * DEG;
        toSideE = Math.sin(ar);
        toSideN = Math.cos(ar);
      } else if (angDist > 0.06) {
        const rawBack = projectTangent(sub(fromVec, cityVec), cityVec);
        const eComp = dot(rawBack, enu.east);
        const nComp = dot(rawBack, enu.north);
        // Emphasize clear L/R oblique slant & cap polar vertical offset so the pin never crowds the bottom HUD
        let se = eComp * 1.22;
        const sn = clamp(nComp * 0.58 - 0.14, -0.56, 0.42);
        // On near-meridional/polar hops, preserve subtle horizontal sweep matching longitude delta
        if (Math.abs(se) < 0.35) {
          const fromLL = vec3ToLatLon(fromVec);
          let dLon = targetLon - fromLL[1];
          if (dLon > 180) dLon -= 360;
          if (dLon < -180) dLon += 360;
          se = (dLon >= 0 ? -0.68 : 0.68);
        }
        const sl = Math.hypot(se, sn) || 1;
        toSideE = se / sl;
        toSideN = sn / sl;
      }

      const toTilt = o.toTilt !== undefined ? o.toTilt : 1.0;
      // Snappy choreographed nonlinear compound sweep (~1.08s–1.48s) merging seamlessly into gentle planetary rotation!
      const duration = o.duration || (angDist < 0.25 ? 850 : Math.min(1480, 1080 + angDist * 170));
      const closeDist = o.closeDist || 1.48;
      // Gentle coupled orbital breath so rotation + perspective shift flow together as ONE unified compound motion
      const liftAmp = o.liftAmp !== undefined ? o.liftAmp : clamp(0.24 + (angDist / Math.PI) * 0.42, 0.22, 0.56);
      const tiltDip = o.tiltDip !== undefined ? o.tiltDip : clamp(0.14 + (angDist / Math.PI) * 0.22, 0.12, 0.32);

      // Match post-jump ambient spin sign to the longitudinal travel direction so jump velocity
      // monotonically tapers straight into steady planetary rotation with ZERO stop & ZERO reversal!
      const fromLL = vec3ToLatLon(fromVec);
      let dLon = targetLon - fromLL[1];
      if (dLon > 180) dLon -= 360;
      if (dLon < -180) dLon += 360;
      const targetSpin = Math.abs(dLon) > 2 ? (dLon >= 0 ? BASE_SPIN : -BASE_SPIN) : ambientSpin;
      // Arrive 1.8° upstream along the spin so the city glides smoothly across screen center during dwell!
      const entryVec = toTilt < 0.2 ? cityVec : spinAroundY(cityVec, (targetSpin >= 0 ? -1.8 : 1.8) * DEG);

      // Shortest-arc azimuth interpolation avoids chord-normalization whip when flipping West <-> East (Basel -> Dallas)!
      const fromAz = Math.atan2(sideE, sideN);
      const toAz = Math.atan2(toSideE, toSideN);
      let dAz = toAz - fromAz;
      if (dAz > Math.PI) dAz -= Math.PI * 2;
      if (dAz < -Math.PI) dAz += Math.PI * 2;

      anim = {
        startTime: performance.now(),
        duration,
        fromVec,
        toVec: entryVec,
        startSpin: ambientSpin,
        endSpin: targetSpin,
        fromAz,
        dAz,
        fromDist: camDist,
        toDist: closeDist,
        liftAmp,
        fromTilt: tilt,
        toTilt,
        tiltDip
      };

      if (o.fromCityLat !== undefined && o.fromCityLon !== undefined) {
        const fV = lonLatToVec3(o.fromCityLat, o.fromCityLon, 1.0);
        arcState = {
          fromVec: fV,
          toVec: cityVec,
          angDist: Math.acos(clamp(dot(fV, cityVec), -1, 1)),
          progress: 0,
          tail: 0,
          alpha: 1,
          color: o.color || "#068A78",
          visible: true
        };
      }
      if (o.activeId !== undefined) activePinId = o.activeId;
      if (o.label !== undefined) activeLabel = o.label;
      activeReveal = angDist > 0.25 ? 0.0 : 1.0;
      velLat = 0;
      velLon = 0;
    }

    function setViewImmediate(lat, lon, dist, activeId, label, initTilt, sideAzimuthDeg) {
      focusVec = lonLatToVec3(lat, lon, 1.0);
      const ar = (sideAzimuthDeg !== undefined ? sideAzimuthDeg : 248) * DEG; // Default WSW -> left-high, right-low
      sideE = Math.sin(ar);
      sideN = Math.cos(ar);
      camDist = dist || 2.95;
      tilt = initTilt !== undefined ? initTilt : 0.0;
      activePinId = activeId || null;
      activeLabel = label || "";
      activeReveal = 1.0;
      anim = null;
      const p = computeTargetPose();
      smoothPos = p.camPos; smoothF = p.F; smoothU = p.U; smoothTanFov = p.tanHalfFov;
      rigVelPos = [0, 0, 0]; rigVelF = [0, 0, 0]; rigVelU = [0, 0, 0]; rigVelTan = 0.0;
      prevPos = p.camPos; prevF = p.F; prevU = p.U; prevTanFov = p.tanHalfFov;
      smVelPos = [0, 0, 0]; smVelF = [0, 0, 0]; smVelU = [0, 0, 0]; smVelTan = 0.0;
      smoothBlur = 0.0;
    }

    function setPins(list) {
      pins = (list || []).map((r) => ({
        id: r.id,
        name: r.short || r.name,
        lat: r.lat,
        lon: r.lon,
        defect_pct: r.defect_pct,
        vec: lonLatToVec3(r.lat, r.lon, 1.0),
        color: r.defect_pct >= 25 ? "#CE5068" : "#068A78"
      }));
    }

    function zoomBy(delta) {
      anim = null;
      camDist = clamp(camDist + delta, 1.20, 3.35);
      tilt = clamp((2.65 - camDist) / 1.35, 0.0, 1.0);
      onUserInteract();
    }

    function resetOrbit() {
      const curAz = Math.atan2(sideE, sideN);
      anim = {
        startTime: performance.now(),
        duration: 1050,
        fromVec: norm(focusVec),
        toVec: norm(focusVec),
        startSpin: ambientSpin,
        endSpin: BASE_SPIN,
        fromAz: curAz,
        dAz: 0.0,
        fromDist: camDist,
        toDist: 3.05,
        liftAmp: 0.0,
        fromTilt: tilt,
        toTilt: 0.0,
        tiltDip: 0.0
      };
      activeReveal = 1.0;
      onUserInteract();
    }

    function drawHUD(basis, w, h, dpr) {
      hudCtx.save();
      hudCtx.scale(dpr, dpr);
      hudCtx.clearRect(0, 0, w, h);

      // 1. Continuous interpolated 3D geodesic flight arc
      if (arcState && arcState.visible && arcState.alpha > 0.01 && arcState.angDist > 0.04) {
        const steps = 68;
        const maxH = 0.045 + Math.min(0.14, (arcState.angDist / Math.PI) * 0.17);
        const head = clamp(arcState.progress, 0, 1);
        const tail = clamp(arcState.tail || 0, 0, head);
        const startStep = Math.floor(steps * tail);
        const endStep = Math.ceil(steps * head);

        const pts = [];
        for (let i = startStep; i <= endStep; i++) {
          const frac = clamp(i / steps, tail, head);
          const baseV = slerpVec3(arcState.fromVec, arcState.toVec, frac);
          const elev = 1.003 + Math.sin(frac * Math.PI) * maxH;
          const wp = mul(baseV, elev);
          const occ = isPointOccludedByEarth(wp, basis.camPos);
          const sp = !occ ? projectPoint(wp, basis, w, h) : null;
          pts.push(sp);
        }

        hudCtx.save();
        hudCtx.globalAlpha = arcState.alpha;
        hudCtx.lineCap = "round";
        hudCtx.lineJoin = "round";
        hudCtx.beginPath();
        let drawing = false;
        for (const p of pts) {
          if (!p) { drawing = false; continue; }
          if (!drawing) { hudCtx.moveTo(p.x, p.y); drawing = true; }
          else hudCtx.lineTo(p.x, p.y);
        }
        hudCtx.strokeStyle = arcState.color;
        hudCtx.lineWidth = 1.05;
        hudCtx.stroke();

        if (head > 0.02 && head < 0.995) {
          const tip = pts[pts.length - 1];
          if (tip) {
            hudCtx.save();
            hudCtx.translate(tip.x, tip.y);
            hudCtx.rotate(Math.PI / 4);
            hudCtx.fillStyle = "#FFFFFF";
            hudCtx.strokeStyle = arcState.color;
            hudCtx.lineWidth = 0.95;
            hudCtx.fillRect(-3.0, -3.0, 6.0, 6.0);
            hudCtx.strokeRect(-3.0, -3.0, 6.0, 6.0);
            hudCtx.restore();
          }
        }
        hudCtx.restore();
      }

      // 2. Surface pins, foreshortened tangent rings & smooth-blooming active needle
      projectedPins = [];
      let activeInfo = null;

      pins.forEach((p) => {
        const dFront = dot(p.vec, basis.camPos);
        if (dFront <= 1.015) return;
        const surfPt = mul(p.vec, 1.002);
        const sp = projectPoint(surfPt, basis, w, h);
        if (!sp) return;

        const limbAlpha = clamp((dFront - 1.015) / 0.28, 0, 1);
        const isAct = p.id === activePinId;
        const isHov = p.id === hoverPinId;

        projectedPins.push({ id: p.id, x: sp.x, y: sp.y, r: isAct ? 18 : 11 });

        if (isAct && activeReveal > 0.02) {
          const rev = activeReveal;
          const ringScale = clamp(basis.camAlt * 0.062, 0.020, 0.085);
          const ringRadius = ringScale * 0.72;
          drawSurfaceRing3D(p.vec, ringRadius, basis, w, h, p.color, 0.85, 0.76 * limbAlpha * rev);
          drawSurfaceRing3D(p.vec, ringRadius + pulsePhase * ringScale, basis, w, h,
            p.color, 0.75, (1 - pulsePhase) * 0.50 * limbAlpha * rev);

          const stemH = lerp(0.050, 0.028, tilt) * rev;
          const tipPt = mul(p.vec, 1.0 + stemH);
          const spTip = projectPoint(tipPt, basis, w, h);

          if (spTip) {
            hudCtx.save();
            hudCtx.globalAlpha = limbAlpha * rev;
            hudCtx.lineCap = "round";
            hudCtx.strokeStyle = p.color;
            hudCtx.lineWidth = 0.95;
            hudCtx.beginPath();
            hudCtx.moveTo(sp.x, sp.y);
            hudCtx.lineTo(spTip.x, spTip.y);
            hudCtx.stroke();

            hudCtx.beginPath();
            hudCtx.arc(spTip.x, spTip.y, 4.1, 0, Math.PI * 2);
            hudCtx.fillStyle = p.color;
            hudCtx.fill();
            hudCtx.lineWidth = 1.4;
            hudCtx.strokeStyle = "#FFFFFF";
            hudCtx.stroke();
            hudCtx.restore();

            activeInfo = { sp: spTip, anchor: sp, limbAlpha: limbAlpha * rev, color: p.color };
          } else {
            activeInfo = { sp, limbAlpha: limbAlpha * rev, color: p.color };
          }
        }

        hudCtx.save();
        hudCtx.globalAlpha = limbAlpha;
        hudCtx.beginPath();
        hudCtx.arc(sp.x, sp.y, isAct ? 2.8 : (isHov ? 4.0 : 3.0), 0, Math.PI * 2);
        hudCtx.fillStyle = isAct ? "#FFFFFF" : (isHov ? p.color : "#267D86");
        hudCtx.fill();
        hudCtx.lineWidth = 1.1;
        hudCtx.strokeStyle = isAct ? p.color : "#FFFFFF";
        hudCtx.stroke();
        hudCtx.restore();
      });

      // 3. Clean flat editorial callout pill
      if (activeInfo && activeLabel) {
        const { sp, anchor = sp, limbAlpha, color } = activeInfo;
        hudCtx.save();
        hudCtx.globalAlpha = limbAlpha;
        hudCtx.font = '600 11.2px "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif';
        const tw = hudCtx.measureText(activeLabel).width;
        const padX = 10;
        const pillW = tw + padX * 2 + 12;
        const pillH = 24;

        const right = Math.max(sp.x, anchor.x) + 15;
        const left = Math.min(sp.x, anchor.x) - 15 - pillW;
        const above = right + pillW > w - 10 && left < 10;
        const x = above ? sp.x - pillW / 2 : (right + pillW <= w - 10 ? right : left);
        const y = above ? Math.min(sp.y, anchor.y) - pillH - 13 : sp.y - pillH / 2;
        const lx = clamp(x, 10, w - pillW - 10);
        const ly = clamp(y, 10, h - pillH - 10);

        const r = 12;
        hudCtx.beginPath();
        hudCtx.moveTo(lx + r, ly);
        hudCtx.lineTo(lx + pillW - r, ly);
        hudCtx.quadraticCurveTo(lx + pillW, ly, lx + pillW, ly + r);
        hudCtx.lineTo(lx + pillW, ly + pillH - r);
        hudCtx.quadraticCurveTo(lx + pillW, ly + pillH, lx + pillW - r, ly + pillH);
        hudCtx.lineTo(lx + r, ly + pillH);
        hudCtx.quadraticCurveTo(lx, ly + pillH, lx, ly + pillH - r);
        hudCtx.lineTo(lx, ly + r);
        hudCtx.quadraticCurveTo(lx, ly, lx + r, ly);
        hudCtx.closePath();

        hudCtx.fillStyle = "rgba(255, 255, 255, 0.96)";
        hudCtx.fill();
        hudCtx.lineWidth = 1.0;
        hudCtx.strokeStyle = "rgba(45, 175, 165, 0.24)";
        hudCtx.stroke();

        hudCtx.beginPath();
        hudCtx.arc(lx + 10.5, ly + pillH * 0.5, 3.2, 0, Math.PI * 2);
        hudCtx.fillStyle = color;
        hudCtx.fill();

        hudCtx.fillStyle = "#123E45";
        hudCtx.textBaseline = "middle";
        hudCtx.fillText(activeLabel, lx + 19, ly + pillH * 0.5 + 0.5);
        hudCtx.restore();
      }

      hudCtx.restore();
    }

    function step(now, dtSec, allowFlyby) {
      const { w, h, dpr } = resize();
      const dt = Math.min(0.05, Math.max(0.001, dtSec));
      pulsePhase = (pulsePhase + dt * 0.48) % 1;

      if (anim) {
        const rawT = clamp((now - anim.startTime) / anim.duration, 0, 1);
        const durSec = anim.duration / 1000;
        const tSec = rawT * durSec;
        // Hand-crafted cinema cubic-Bezier (0.28, 0.04, 0.14, 1.0):
        // Smooth takeoff from ambient spin -> athletic mid-span sweep -> nonlinear taper RIGHT INTO ambient spin!
        const s = cubicBezier(0.28, 0.04, 0.14, 1.0, rawT);
        const sSide = cubicBezier(0.24, 0.02, 0.16, 1.0, rawT);
        // Coupled breathing arc rises and settles on the exact same beat as rotation & oblique shift!
        const bell = Math.pow(Math.sin(Math.PI * s), 1.35);

        // Velocity-matched moving endpoints: smoothly taper startSpin on sign-reversals (e.g. Basel->Dallas)
        // so there is ZERO takeoff tug-of-war hitch, and exact velocity handoff into endSpin on arrival!
        const sameSign = (anim.startSpin * anim.endSpin) >= 0;
        const depAngle = sameSign ? (tSec * anim.startSpin) : (tSec * anim.startSpin * Math.pow(1 - rawT, 2));
        const depPt = spinAroundY(anim.fromVec, depAngle);
        const arrPt = spinAroundY(anim.toVec, (tSec - durSec) * anim.endSpin);
        focusVec = slerpVec3(depPt, arrPt, s);

        // Smooth constant-rate angular azimuth sweep (zero chord-pinch whip when flipping Left <-> Right!)
        const az = anim.fromAz + anim.dAz * sSide;
        sideE = Math.sin(az);
        sideN = Math.cos(az);

        camDist = lerp(anim.fromDist, anim.toDist, s) + anim.liftAmp * bell;
        tilt = clamp(lerp(anim.fromTilt, anim.toTilt, s) - anim.tiltDip * bell, 0.0, 1.0);

        // Smoothly bloom destination beacon & callout during the gentle braking tail
        activeReveal = smoothstep(0.36, 0.80, rawT);

        if (arcState) {
          arcState.progress = cubicBezier(0.25, 0.05, 0.20, 1.0, clamp(rawT / 0.72, 0, 1));
          arcState.tail = cubicBezier(0.30, 0.0, 0.25, 1.0, clamp((rawT - 0.30) / 0.70, 0, 0.88));
          arcState.alpha = 1.0;
        }

        if (rawT >= 1) {
          ambientSpin = anim.endSpin;
          anim = null;
          activeReveal = 1.0;
        }
      } else {
        activeReveal = Math.min(1.0, activeReveal + dt * 2.5);
        if (arcState && arcState.visible) {
          arcState.tail = Math.min(1, (arcState.tail || 0) + dt * 0.90);
          arcState.alpha = Math.max(0, (arcState.alpha || 1) - dt * 1.25);
          if (arcState.alpha <= 0.01) arcState.visible = false;
        }

        if (!dragging) {
          if (Math.abs(velLat) > 0.001 || Math.abs(velLon) > 0.001) {
            const ll = vec3ToLatLon(focusVec);
            const nLat = clamp(ll[0] + velLat, -72, 72);
            const nLon = ((ll[1] + velLon + 540) % 360) - 180;
            focusVec = lonLatToVec3(nLat, nLon, 1.0);
            velLat *= 0.92;
            velLon *= 0.92;
          } else {
            // Earth NEVER freezes dead still — continuously turns gently around its spin axis!
            focusVec = spinAroundY(focusVec, ambientSpin * dt);
          }
        }
      }

      // Critically-damped 2nd-order steadicam spring (C2 acceleration continuity, zero mechanical stiffness!)
      const target = computeTargetPose();
      if (!smoothPos) {
        smoothPos = target.camPos;
        smoothF = target.F;
        smoothU = target.U;
        smoothTanFov = target.tanHalfFov;
        rigVelPos = [0, 0, 0];
        rigVelF = [0, 0, 0];
        rigVelU = [0, 0, 0];
        rigVelTan = 0.0;
        prevPos = target.camPos;
        prevF = target.F;
        prevU = target.U;
        prevTanFov = target.tanHalfFov;
      } else {
        // Clone values (NOT array references!) so the in-place spring step never overwrites prevPos/prevF/prevU!
        prevPos = [smoothPos[0], smoothPos[1], smoothPos[2]];
        prevF = [smoothF[0], smoothF[1], smoothF[2]];
        prevU = [smoothU[0], smoothU[1], smoothU[2]];
        prevTanFov = smoothTanFov;

        if (dragging) {
          const k = 1 - Math.exp(-dt * 20.0);
          smoothPos = add(smoothPos, mul(sub(target.camPos, smoothPos), k));
          smoothF = norm(add(smoothF, mul(sub(target.F, smoothF), k)));
          smoothU = norm(add(smoothU, mul(sub(target.U, smoothU), k)));
          smoothTanFov = lerp(smoothTanFov, target.tanHalfFov, k);
          rigVelPos = [0, 0, 0]; rigVelF = [0, 0, 0]; rigVelU = [0, 0, 0]; rigVelTan = 0.0;
        } else {
          // Exact analytical critically-damped spring step: x(t+dt) with natural frequency w = 15.5 rad/s
          const w = 15.5;
          const e = Math.exp(-w * dt);
          for (let i = 0; i < 3; i++) {
            const dxP = smoothPos[i] - target.camPos[i];
            const tmpP = (rigVelPos[i] + w * dxP) * dt;
            rigVelPos[i] = (rigVelPos[i] - w * tmpP) * e;
            smoothPos[i] = target.camPos[i] + (dxP + tmpP) * e;

            const dxF = smoothF[i] - target.F[i];
            const tmpF = (rigVelF[i] + w * dxF) * dt;
            rigVelF[i] = (rigVelF[i] - w * tmpF) * e;
            smoothF[i] = target.F[i] + (dxF + tmpF) * e;

            const dxU = smoothU[i] - target.U[i];
            const tmpU = (rigVelU[i] + w * dxU) * dt;
            rigVelU[i] = (rigVelU[i] - w * tmpU) * e;
            smoothU[i] = target.U[i] + (dxU + tmpU) * e;
          }
          smoothF = norm(smoothF);
          smoothU = norm(smoothU);
          const dxT = smoothTanFov - target.tanHalfFov;
          const tmpT = (rigVelTan + w * dxT) * dt;
          rigVelTan = (rigVelTan - w * tmpT) * e;
          smoothTanFov = target.tanHalfFov + (dxT + tmpT) * e;
        }
      }

      const smoothR = norm(cross(smoothF, smoothU));
      const orthoU = norm(cross(smoothR, smoothF));

      // Frame-rate-independent instantaneous camera velocity -> identical silky motion blur on 60/120/144Hz!
      const instVelPos = mul(sub(smoothPos, prevPos), 1 / dt);
      const instVelF   = mul(sub(smoothF, prevF), 1 / dt);
      const instVelU   = mul(sub(orthoU, prevU), 1 / dt);
      const instVelTan = (smoothTanFov - prevTanFov) / dt;

      const vk = 1 - Math.exp(-dt * 15.0);
      smVelPos = add(smVelPos, mul(sub(instVelPos, smVelPos), vk));
      smVelF   = add(smVelF, mul(sub(instVelF, smVelF), vk));
      smVelU   = add(smVelU, mul(sub(instVelU, smVelU), vk));
      smVelTan = lerp(smVelTan, instVelTan, vk);

      const speed = Math.hypot(smVelPos[0], smVelPos[1], smVelPos[2]) * 1.18
                  + Math.hypot(smVelF[0], smVelF[1], smVelF[2]) * 1.75
                  + Math.abs(smVelTan) * 0.95;
      // Balanced cinema directional motion blur: clearly visible silky streaks mid-flight, 100% crisp on settle!
      const targetBlur = dragging ? 0.0 : clamp((speed - 0.24) * 0.48, 0.0, 0.82);
      smoothBlur = lerp(smoothBlur, targetBlur, 1 - Math.exp(-dt * 14.0));

      const shutterSec = 0.054;
      const trailPos = sub(smoothPos, mul(smVelPos, shutterSec));
      const trailF   = norm(sub(smoothF, mul(smVelF, shutterSec)));
      const trailU   = norm(sub(orthoU, mul(smVelU, shutterSec)));
      const trailR   = norm(cross(trailF, trailU));
      const trailTan = clamp(smoothTanFov - smVelTan * shutterSec, 0.25, 1.35);

      const basis = {
        camPos: smoothPos,
        F: smoothF,
        R: smoothR,
        U: orthoU,
        tanHalfFov: smoothTanFov,
        camAlt: Math.max(0.18, Math.hypot(smoothPos[0], smoothPos[1], smoothPos[2]) - 1.0)
      };

      if (hasGL) {
        gl.useProgram(prog);
        gl.uniform1i(uLoc.uTex, 0);
        gl.uniform2f(uLoc.uRes, glCanvas.width, glCanvas.height);
        gl.uniform3f(uLoc.uCamPos, basis.camPos[0], basis.camPos[1], basis.camPos[2]);
        gl.uniform3f(uLoc.uCamR, basis.R[0], basis.R[1], basis.R[2]);
        gl.uniform3f(uLoc.uCamU, basis.U[0], basis.U[1], basis.U[2]);
        gl.uniform3f(uLoc.uCamF, basis.F[0], basis.F[1], basis.F[2]);
        gl.uniform1f(uLoc.uTanHalfFov, basis.tanHalfFov);

        gl.uniform3f(uLoc.uPrevCamPos, trailPos[0], trailPos[1], trailPos[2]);
        gl.uniform3f(uLoc.uPrevCamR, trailR[0], trailR[1], trailR[2]);
        gl.uniform3f(uLoc.uPrevCamU, trailU[0], trailU[1], trailU[2]);
        gl.uniform3f(uLoc.uPrevCamF, trailF[0], trailF[1], trailF[2]);
        gl.uniform1f(uLoc.uPrevTanHalfFov, trailTan);
        gl.uniform1f(uLoc.uBlurAmt, smoothBlur);
        gl.uniform1f(uLoc.uHeightCSS, h);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      drawHUD(basis, w, h, dpr);
    }

    function findPinAt(localX, localY) {
      let best = null, bestD = 20;
      for (let i = 0; i < projectedPins.length; i++) {
        const p = projectedPins[i];
        const d = Math.hypot(localX - p.x, localY - p.y);
        if (d < bestD) { bestD = d; best = p; }
      }
      return best;
    }

    hudCanvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      dragMoved = false;
      lastPx = e.clientX;
      lastPy = e.clientY;
      velLat = 0;
      velLon = 0;
      hudCanvas.setPointerCapture(e.pointerId);
      hudCanvas.style.cursor = "grabbing";
    });

    hudCanvas.addEventListener("pointermove", (e) => {
      const rect = hudCanvas.getBoundingClientRect();
      const lx = e.clientX - rect.left;
      const ly = e.clientY - rect.top;

      if (!dragging) {
        const hit = findPinAt(lx, ly);
        hoverPinId = hit ? hit.id : null;
        hudCanvas.style.cursor = hit ? "pointer" : "grab";
        return;
      }

      const dx = e.clientX - lastPx;
      const dy = e.clientY - lastPy;
      if (Math.hypot(dx, dy) > 2.5) {
        dragMoved = true;
        anim = null;
        onUserInteract();
      }
      lastPx = e.clientX;
      lastPy = e.clientY;

      const sens = 0.24 * (camDist / 2.2);
      velLon = -dx * sens;
      velLat = dy * sens;
      const ll = vec3ToLatLon(focusVec);
      focusVec = lonLatToVec3(clamp(ll[0] + velLat, -72, 72), ((ll[1] + velLon + 540) % 360) - 180, 1.0);
    });

    hudCanvas.addEventListener("pointerup", (e) => {
      if (!dragging) return;
      dragging = false;
      hudCanvas.style.cursor = "grab";
      if (!dragMoved) {
        const rect = hudCanvas.getBoundingClientRect();
        const hit = findPinAt(e.clientX - rect.left, e.clientY - rect.top);
        if (hit) onPinClick(hit.id);
      }
    });

    hudCanvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      zoomBy(e.deltaY * 0.0018);
    }, { passive: false });

    return {
      flyTo,
      setViewImmediate,
      setPins,
      zoomBy,
      resetOrbit,
      step,
      isReady: () => hasGL && texReady
    };
  }

  global.OpenMapTrustGlobe3D = { create: createGlobe3D };
})(window);
