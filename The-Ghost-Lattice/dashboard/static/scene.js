/* GHOST-LATTICE // 3D deck
   One persistent WebGL stage: core lattice, round orbit, peer constellation,
   prediction cloud. GSAP drives the camera and every entrance. */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const G = window.gsap || {
  to: (o, p) => Object.assign(o, p),
  from: () => ({}),
  timeline: () => {
    const t = { to: () => t, from: () => t, add: () => t, set: () => t };
    return t;
  },
};

const COLORS = {
  acid: 0x39ffd0,
  violet: 0x9b7bff,
  blood: 0xff2d55,
  ember: 0xffb347,
  muted: 0x5a6b7e,
  cold: 0x2a6f7a,
};

function haloTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(57,255,208,0.55)');
  grad.addColorStop(0.35, 'rgba(57,255,208,0.14)');
  grad.addColorStop(1, 'rgba(57,255,208,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createDeck(container, hooks = {}) {
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x04050a, 0.016);

  const camera = new THREE.PerspectiveCamera(
    52, container.clientWidth / container.clientHeight, 0.1, 300);
  camera.position.set(0, 4.6, 16);

  const renderer = new THREE.WebGLRenderer({
    antialias: true, alpha: true, powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  container.appendChild(renderer.domElement);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(
    new THREE.Vector2(container.clientWidth, container.clientHeight), 0.5, 0.55, 0.3);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.055;
  controls.rotateSpeed = 0.42;
  controls.zoomSpeed = 0.7;
  controls.enablePan = false;
  controls.minDistance = 6;
  controls.maxDistance = 64;
  controls.target.set(0, 0, 0);
  // A panel-focus camera tween must not fight the user's drag.
  controls.addEventListener('start', () => {
    if (G.killTweensOf) {
      G.killTweensOf(camera.position);
      G.killTweensOf(controls.target);
    }
  });

  // ---------------------------------------------------------------- lights
  scene.add(new THREE.AmbientLight(0x2a3a52, 1.35));
  const key = new THREE.PointLight(COLORS.acid, 55, 40, 2);
  key.position.set(6, 7, 8);
  scene.add(key);
  const rim = new THREE.PointLight(COLORS.violet, 70, 50, 2);
  rim.position.set(-9, -4, -6);
  scene.add(rim);

  // ---------------------------------------------------------------- stars
  const starGeo = new THREE.BufferGeometry();
  const STAR_N = 3600;
  const starPos = new Float32Array(STAR_N * 3);
  const starCol = new Float32Array(STAR_N * 3);
  const cA = new THREE.Color(0x6f8ba8);
  const cB = new THREE.Color(0x9b7bff);
  const cC = new THREE.Color(0x39ffd0);
  for (let i = 0; i < STAR_N; i++) {
    const r = 26 + Math.random() * 74;
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    starPos[i * 3 + 1] = r * Math.cos(phi) * 0.75;
    starPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    const c = Math.random() < 0.12 ? cC : (Math.random() < 0.3 ? cB : cA);
    starCol[i * 3] = c.r; starCol[i * 3 + 1] = c.g; starCol[i * 3 + 2] = c.b;
  }
  starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
  starGeo.setAttribute('color', new THREE.BufferAttribute(starCol, 3));
  const starMat = new THREE.PointsMaterial({
    size: 0.16, vertexColors: true, transparent: true, opacity: 0.85,
    depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true,
  });
  const stars = new THREE.Points(starGeo, starMat);
  scene.add(stars);

  // distant lattice shell — cathedral ribs in orbit
  const shell = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(19, 1)),
    new THREE.LineBasicMaterial({
      color: 0x2b4a5a, transparent: true, opacity: 0.16,
    }));
  shell.rotation.set(0.4, 0.2, 0.1);
  scene.add(shell);

  const grid = new THREE.GridHelper(80, 40, 0x1a4a52, 0x0d2228);
  grid.position.y = -7.5;
  grid.material.transparent = true;
  grid.material.opacity = 0.35;
  scene.add(grid);

  // ---------------------------------------------------------------- core
  const core = new THREE.Group();
  scene.add(core);

  const coreGeo = new THREE.IcosahedronGeometry(2.55, 1);
  const coreShell = new THREE.Mesh(coreGeo, new THREE.MeshStandardMaterial({
    color: 0x0a1e24, emissive: 0x0a2c2a, emissiveIntensity: 0.55,
    roughness: 0.55, metalness: 0.6, transparent: true, opacity: 0.9,
    flatShading: true,
  }));
  core.add(coreShell);

  const coreWire = new THREE.LineSegments(
    new THREE.WireframeGeometry(coreGeo),
    new THREE.LineBasicMaterial({ color: COLORS.acid, transparent: true, opacity: 0.78 }));
  core.add(coreWire);

  // Inner gothic filigree: a coarser shell counter-rotating against the outer.
  const coreWire2 = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(2.15, 0)),
    new THREE.LineBasicMaterial({ color: COLORS.violet, transparent: true, opacity: 0.3 }));
  core.add(coreWire2);

  const inner = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1.12, 0),
    new THREE.MeshStandardMaterial({
      color: 0x120a2c, emissive: 0x7a4bff, emissiveIntensity: 1.5,
      roughness: 0.22, metalness: 0.75, flatShading: true,
    }));
  core.add(inner);

  const halo = new THREE.Sprite(new THREE.SpriteMaterial({
    map: haloTexture(), color: 0x39ffd0, transparent: true,
    opacity: 0.4, blending: THREE.AdditiveBlending, depthWrite: false,
  }));
  halo.scale.set(8, 8, 1);
  core.add(halo);

  // orbiting rings
  const ringGroup = new THREE.Group();
  core.add(ringGroup);
  const ringDefs = [
    { r: 3.45, tube: 0.006, color: COLORS.acid, rot: [Math.PI / 2.2, 0, 0.2], speed: 0.16 },
    { r: 4.15, tube: 0.005, color: COLORS.violet, rot: [Math.PI / 2.9, 0.6, 0], speed: -0.11 },
    { r: 5.05, tube: 0.004, color: COLORS.acid, rot: [Math.PI / 1.7, 0, -0.5], speed: 0.08 },
  ];
  const rings = ringDefs.map((d) => {
    const mesh = new THREE.Mesh(
      new THREE.TorusGeometry(d.r, d.tube, 6, 220),
      new THREE.MeshBasicMaterial({ color: d.color, transparent: true, opacity: 0.55 }));
    mesh.rotation.set(...d.rot);
    mesh.userData.speed = d.speed;
    ringGroup.add(mesh);
    return mesh;
  });

  // sparks trapped in the lattice
  const sparkGeo = new THREE.BufferGeometry();
  const SPARK_N = 420;
  const sparkPos = new Float32Array(SPARK_N * 3);
  for (let i = 0; i < SPARK_N; i++) {
    const r = 1.6 + Math.random() * 2.6;
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    sparkPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    sparkPos[i * 3 + 1] = r * Math.cos(phi);
    sparkPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
  }
  sparkGeo.setAttribute('position', new THREE.BufferAttribute(sparkPos, 3));
  const sparks = new THREE.Points(sparkGeo, new THREE.PointsMaterial({
    color: 0x8affe8, size: 0.035, transparent: true, opacity: 0.75,
    depthWrite: false, blending: THREE.AdditiveBlending,
  }));
  core.add(sparks);

  // ---------------------------------------------------------------- rounds
  const roundGroup = new THREE.Group();
  scene.add(roundGroup);
  let roundNodes = [];

  const orbitLine = new THREE.Mesh(
    new THREE.TorusGeometry(7.6, 0.003, 6, 260),
    new THREE.MeshBasicMaterial({ color: 0x2a6f7a, transparent: true, opacity: 0.4 }));
  orbitLine.rotation.x = Math.PI / 2;
  scene.add(orbitLine);

  function nodeColor(status) {
    if (status === 'open') return COLORS.acid;
    if (status === 'staking_closed') return COLORS.ember;
    if (status === 'scoring') return COLORS.violet;
    if (status === 'upcoming') return COLORS.cold;
    return COLORS.muted;
  }

  let roundSig = null;
  let selectedRound = null;

  function selectRound(number) {
    selectedRound = number;
    roundNodes.forEach((n) => {
      const on = n.round.number === number;
      n.mesh.material.emissiveIntensity = on ? 2.9 : (n.round.status === 'open' ? 2.2 : 1.1);
      G.to(n.mesh.scale, {
        x: on ? 1.8 : 1, y: on ? 1.8 : 1, z: on ? 1.8 : 1,
        duration: 0.45, ease: 'power2.out', overwrite: true,
      });
    });
  }

  function setRounds(rounds) {
    const nextSig = (rounds || []).slice(0, 14)
      .map((r) => `${r.number}:${r.status}`).join('|');
    if (nextSig === roundSig) return;
    roundSig = nextSig;
    for (const n of roundNodes) {
      roundGroup.remove(n.mesh);
      n.mesh.geometry.dispose();
      n.mesh.material.dispose();
    }
    roundNodes = [];
    const list = (rounds || []).slice(0, 14).reverse();
    const n = list.length;
    list.forEach((r, i) => {
      const t = n <= 1 ? 0.5 : i / (n - 1);
      const angle = -Math.PI * 0.86 + t * Math.PI * 1.72;
      const radius = 7.6;
      const mesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(r.status === 'open' ? 0.21 : 0.15, 0),
        new THREE.MeshStandardMaterial({
          color: nodeColor(r.status),
          emissive: nodeColor(r.status),
          emissiveIntensity: r.status === 'open' ? 2.2 : 1.1,
          roughness: 0.3, metalness: 0.4, flatShading: true,
        }));
      mesh.position.set(
        Math.cos(angle) * radius,
        Math.sin(i * 0.85) * 0.55,
        Math.sin(angle) * radius);
      mesh.userData = { kind: 'round', round: r };
      mesh.scale.setScalar(0.001);
      roundGroup.add(mesh);

      const glow = new THREE.Sprite(new THREE.SpriteMaterial({
        map: haloTexture(), color: nodeColor(r.status),
        transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending,
        depthWrite: false,
      }));
      glow.scale.setScalar(r.status === 'open' ? 1.35 : 0.9);
      mesh.add(glow);

      roundNodes.push({ mesh, round: r, phase: i });
      G.to(mesh.scale, {
        x: 1, y: 1, z: 1, duration: 0.9, delay: 0.04 * i, ease: 'expo.out',
      });
    });
    if (selectedRound != null) selectRound(selectedRound);
  }

  // ---------------------------------------------------------------- peers
  const peerGroup = new THREE.Group();
  peerGroup.visible = false;
  scene.add(peerGroup);
  let peerMesh = null;
  let peerLines = null;
  let peerData = [];

  function setPeers(peers) {
    if (peerMesh) {
      peerGroup.remove(peerMesh);
      peerMesh.geometry.dispose();
      peerMesh.material.dispose();
      peerMesh = null;
    }
    if (peerLines) {
      peerGroup.remove(peerLines);
      peerLines.geometry.dispose();
      peerLines.material.dispose();
      peerLines = null;
    }
    peerData = (peers || []).slice(0, 180);
    const n = peerData.length;
    if (!n) return;

    const geo = new THREE.SphereGeometry(0.08, 8, 8);
    const mat = new THREE.MeshBasicMaterial({
      transparent: true, opacity: 0.6, blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const mesh = new THREE.InstancedMesh(geo, mat, n);
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    const anchor = new Float32Array(n * 6);

    peerData.forEach((p, i) => {
      const rad = 12 + ((i * 37) % 100) / 100 * 5.5;
      const phi = i * 2.399963229728653;
      const theta = Math.acos(1 - 2 * ((i + 0.5) / n));
      const x = rad * Math.sin(theta) * Math.cos(phi);
      const y = rad * Math.cos(theta) * 0.72;
      const z = rad * Math.sin(theta) * Math.sin(phi);
      dummy.position.set(x, y, z);
      const stake = Math.max(0, Math.min(1, Math.log10((p.stake || 0) + 1) / 3));
      dummy.scale.setScalar(0.6 + stake * 1.5);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      const mmc = p.mmc ?? 0;
      if (mmc > 0.008) color.setHex(COLORS.acid);
      else if (mmc > 0.002) color.setHex(0x7fe3c8);
      else if (mmc > 0) color.setHex(COLORS.violet);
      else color.setHex(COLORS.blood);
      mesh.setColorAt(i, color);

      // Filaments from the core's event horizon out to each peer: the swarm
      // reads as a lattice instead of scattered confetti.
      const len = Math.hypot(x, y, z) || 1;
      anchor[i * 6] = (x / len) * 2.7;
      anchor[i * 6 + 1] = (y / len) * 2.7;
      anchor[i * 6 + 2] = (z / len) * 2.7;
      anchor[i * 6 + 3] = x;
      anchor[i * 6 + 4] = y;
      anchor[i * 6 + 5] = z;
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.userData = { kind: 'peers' };
    peerGroup.add(mesh);
    peerMesh = mesh;

    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position', new THREE.BufferAttribute(anchor, 3));
    peerLines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({
      color: 0x2f7f8a, transparent: true, opacity: 0.1,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    peerGroup.add(peerLines);

    peerGroup.scale.setScalar(0.01);
    G.to(peerGroup.scale, { x: 1, y: 1, z: 1, duration: 2.2, ease: 'expo.out' });
  }

  // ---------------------------------------------------------------- predictions
  const predGroup = new THREE.Group();
  predGroup.visible = false;
  scene.add(predGroup);
  let predPoints = null;
  let predFile = null;

  // A faint cage gives the signal cloud a readable volume instead of letting
  // 7k additive points dissolve into streaks.
  const predCage = new THREE.LineSegments(
    new THREE.WireframeGeometry(
      new THREE.CylinderGeometry(3.6, 3.6, 8.2, 24, 3, true)),
    new THREE.LineBasicMaterial({
      color: 0x2a6f7a, transparent: true, opacity: 0.09,
    }));
  predGroup.add(predCage);

  function clearPredictions() {
    if (predPoints) {
      predGroup.remove(predPoints);
      predPoints.geometry.dispose();
      predPoints.material.dispose();
      predPoints = null;
    }
  }

  function setPredictions(payload) {
    if (!payload || !payload.scatter) return;
    if (payload.file === predFile && predPoints) {
      predGroup.visible = true;
      return;
    }
    clearPredictions();
    predFile = payload.file || null;
    const sc = payload.scatter;
    const n = sc.x.length;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const low = new THREE.Color(0xff2d55);
    const mid = new THREE.Color(0x9b7bff);
    const high = new THREE.Color(0x39ffd0);
    const tmp = new THREE.Color();
    // Every ticker on a golden-angle ring, height equal to its signal. The
    // shell is dense and smooth; long names rise, shorts sink.
    const golden = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < n; i++) {
      const angle = i * golden;
      const radius = 3.3 + (i % 11) * 0.015;
      pos[i * 3] = Math.cos(angle) * radius;
      pos[i * 3 + 1] = (sc.signal[i] - 0.5) * 7.4;
      pos[i * 3 + 2] = Math.sin(angle) * radius;
      const s = sc.signal[i];
      if (s < 0.5) tmp.copy(low).lerp(mid, s / 0.5);
      else tmp.copy(mid).lerp(high, (s - 0.5) / 0.5);
      col[i * 3] = tmp.r; col[i * 3 + 1] = tmp.g; col[i * 3 + 2] = tmp.b;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));

    const mat = new THREE.PointsMaterial({
      size: 0.032, vertexColors: true, transparent: true, opacity: 0.26,
      depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true,
    });
    const points = new THREE.Points(geo, mat);
    points.userData = { kind: 'predictions', payload };
    predGroup.add(points);
    predPoints = points;
    predGroup.visible = true;

    predPoints.scale.setScalar(0.01);
    G.to(predPoints.scale, { x: 1, y: 1, z: 1, duration: 1.6, ease: 'expo.out' });
    G.to(predGroup.rotation, { y: predGroup.rotation.y + 0.5, duration: 2.6, ease: 'power2.out' });
  }

  // ---------------------------------------------------------------- focus
  const FOCUS = {
    core: { pos: [0, 4.6, 16], target: [0, 0, 0] },
    rounds: { pos: [0, 9.5, 21], target: [0, 0, 0] },
    predictions: { pos: [0, 4.6, 19.5], target: [0, 0.2, 0] },
    scores: { pos: [0, 5.5, 17], target: [0, 0.5, 0] },
    orthogonality: { pos: [0, 11, 27], target: [0, 0, 0] },
    account: { pos: [-1.5, 6, 18], target: [0, 0, 0] },
    uplink: { pos: [0, 3.5, 12], target: [0, 1, 0] },
  };

  function focus(section) {
    const f = FOCUS[section] || FOCUS.core;
    // Keep the deck legible: the peer shell belongs to orthogonality, the
    // 7k-point cloud belongs to the signal matrix, never to the core view.
    peerGroup.visible = section === 'orthogonality';
    if (predPoints) predGroup.visible = section === 'predictions';
    G.to(camera.position, {
      x: f.pos[0], y: f.pos[1], z: f.pos[2],
      duration: 1.5, ease: 'power3.inOut', overwrite: true,
      onUpdate: () => controls.update(),
    });
    G.to(controls.target, {
      x: f.target[0], y: f.target[1], z: f.target[2],
      duration: 1.5, ease: 'power3.inOut', overwrite: true,
    });
    if (section === 'predictions') {
      G.to(predGroup.rotation, { y: predGroup.rotation.y + 0.35, duration: 2, ease: 'power2.out' });
    }
  }

  // ---------------------------------------------------------------- raycasting
  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = 0.13;
  const pointer = new THREE.Vector2(-10, -10);
  let hovering = false;

  function pick(ev) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const targets = [...roundNodes.map((n) => n.mesh)];
    if (peerMesh) targets.push(peerMesh);
    if (predPoints) targets.push(predPoints);
    const hits = raycaster.intersectObjects(targets, false);
    return hits.length ? hits[0] : null;
  }

  function hitInfo(hit) {
    if (!hit) return null;
    const obj = hit.object;
    if (obj.userData.kind === 'round') {
      return { kind: 'round', data: obj.userData.round };
    }
    if (obj.userData.kind === 'peers' && hit.instanceId != null) {
      return { kind: 'peer', data: peerData[hit.instanceId], index: hit.instanceId };
    }
    if (obj.userData.kind === 'predictions' && hit.index != null) {
      const p = obj.userData.payload;
      return {
        kind: 'ticker',
        data: {
          ticker: p.tickers ? p.tickers[hit.index] : '?',
          signal: p.signal ? p.signal[hit.index] : null,
        },
        index: hit.index,
      };
    }
    return null;
  }

  renderer.domElement.addEventListener('pointermove', (ev) => {
    const info = hitInfo(pick(ev));
    if (info) {
      hovering = true;
      renderer.domElement.style.cursor = 'pointer';
      if (hooks.onHover) hooks.onHover(info, ev.clientX, ev.clientY);
    } else {
      if (hovering && hooks.onHover) hooks.onHover(null);
      hovering = false;
      renderer.domElement.style.cursor = 'grab';
    }
  });

  renderer.domElement.addEventListener('pointerleave', () => {
    hovering = false;
    if (hooks.onHover) hooks.onHover(null);
  });

  renderer.domElement.addEventListener('click', (ev) => {
    const info = hitInfo(pick(ev));
    if (!info) return;
    if (info.kind === 'round' && hooks.onRound) hooks.onRound(info.data);
    if (info.kind === 'peer' && hooks.onPeer) hooks.onPeer(info.data);
    if (info.kind === 'ticker' && hooks.onTicker) hooks.onTicker(info.data, info.index);
  });

  // ---------------------------------------------------------------- fx
  function shock(color = COLORS.acid) {
    const mesh = new THREE.Mesh(
      new THREE.RingGeometry(2.4, 2.55, 96),
      new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0.9,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
      }));
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = -3;
    scene.add(mesh);
    G.to(mesh.scale, { x: 7, y: 7, z: 7, duration: 1.7, ease: 'expo.out' });
    G.to(mesh.material, {
      opacity: 0, duration: 1.7, ease: 'power2.out',
      onComplete: () => { scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); },
    });
  }

  function flash(strength = 1.6) {
    G.to(bloom, {
      strength, duration: 0.18, yoyo: true, repeat: 1, ease: 'power2.in',
      onComplete: () => { bloom.strength = 0.5; },
    });
  }

  function setOrthogonality(value) {
    const v = Math.max(0, Math.min(1, value || 0));
    G.to(inner.material, {
      emissiveIntensity: 0.5 + v * 1.8, duration: 1.4, ease: 'power2.out',
    });
    G.to(coreWire.material, { opacity: 0.25 + v * 0.6, duration: 1.4 });
  }

  // ---------------------------------------------------------------- intro
  core.scale.setScalar(0.001);
  starMat.opacity = 0.001;
  ringGroup.scale.setScalar(0.01);
  const intro = G.timeline({ delay: 0.15 });
  intro
    .to(camera.position, { x: 0, y: 4.6, z: 16, duration: 2.6, ease: 'expo.inOut' })
    .to(core.scale, { x: 1, y: 1, z: 1, duration: 1.9, ease: 'elastic.out(1, 0.6)' }, '-=2.2')
    .to(starMat, { opacity: 0.85, duration: 2.2 }, '-=2.4')
    .to(ringGroup.scale, { x: 1, y: 1, z: 1, duration: 2, ease: 'expo.out' }, '-=1.8');

  // ---------------------------------------------------------------- loop
  const clock = new THREE.Clock();

  function tick() {
    const t = clock.getElapsedTime();
    core.rotation.y = t * 0.1;
    core.rotation.x = Math.sin(t * 0.24) * 0.08;
    inner.rotation.y = -t * 0.22;
    inner.rotation.z = t * 0.13;
    sparks.rotation.y = t * 0.16;
    stars.rotation.y = t * 0.008;
    shell.rotation.y = -t * 0.012;
    rings.forEach((r, i) => { r.rotation.z += 0.0009 * (i + 1); });

    roundNodes.forEach((n) => {
      n.mesh.rotation.y = t * 0.7 + n.phase;
      n.mesh.rotation.x = t * 0.4;
      const bob = Math.sin(t * 1.1 + n.phase * 0.6) * 0.07;
      n.mesh.position.y += bob * 0.02;
      if (n.round.status === 'open' && n.round.number !== selectedRound) {
        const s = 1 + Math.sin(t * 2.4) * 0.12;
        n.mesh.scale.setScalar(s);
      }
    });

    if (peerMesh) peerGroup.rotation.y = -t * 0.02;
    if (predPoints) predGroup.rotation.y = Math.sin(t * 0.1) * 0.18;

    coreWire2.rotation.y = -t * 0.16;
    coreWire2.rotation.z = -t * 0.09;
    const pulse = 1 + Math.sin(t * 1.7) * 0.05;
    halo.scale.set(8 * pulse, 8 * pulse, 1);

    controls.update();
    composer.render();
    requestAnimationFrame(tick);
  }
  tick();

  function resize() {
    const w = container.clientWidth;
    const h = container.clientHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    composer.setSize(w, h);
    bloom.setSize(w, h);
  }
  window.addEventListener('resize', resize);

  return {
    setRounds, setPeers, setPredictions, focus, flash, shock,
    setOrthogonality, resize, selectRound,
    clearPredictions,
    markSubmission(round) {
      const hit = roundNodes.find((n) => n.round.number === round);
      if (hit) {
        G.to(hit.mesh.scale, { x: 2, y: 2, z: 2, duration: 0.5, yoyo: true, repeat: 1 });
      }
      shock(COLORS.acid);
    },
  };
}
