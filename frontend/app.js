import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const $ = (id) => document.getElementById(id);
const stage = $("stage");

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
camera.position.set(0, 0.4, 2);
const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
stage.appendChild(renderer.domElement);
scene.add(new SparkRenderer({ renderer }));
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

new ResizeObserver(() => {
  const { clientWidth: w, clientHeight: h } = stage;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}).observe(stage);

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

let splat = null;
let flipped = false;

async function show(url) {
  const next = new SplatMesh({ url });
  await next.initialized;
  if (splat) {
    scene.remove(splat);
    splat.dispose();
  }
  splat = next;
  splat.rotation.x = flipped ? Math.PI : 0;
  scene.add(splat);
}

$("flip-btn").onclick = () => {
  flipped = !flipped;
  if (splat) splat.rotation.x = flipped ? Math.PI : 0;
};

function setDownloads(job) {
  for (const [id, url] of [["download-spz", job?.asset_url], ["download-ply", job?.ply_url]]) {
    $(id).hidden = !url;
    if (url) $(id).href = url;
  }
}

async function request(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  }
  return res.json();
}

function startJob(prompt, route, file) {
  if (file) {
    const data = new FormData();
    data.append("file", file);
    data.append("route", route);
    if (prompt) data.append("prompt", prompt);
    return request("/generate/image", { method: "POST", body: data });
  }
  return request("/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, route }),
  });
}

$("form").onsubmit = async (event) => {
  event.preventDefault();
  const prompt = $("prompt-input").value.trim();
  const file = $("image-input").files[0];
  if (!prompt && !file) {
    $("status").textContent = "Type a description or choose a photo first.";
    return;
  }
  $("generate-btn").disabled = true;
  $("progress").hidden = false;
  $("progress").value = 0;
  setDownloads(null);
  try {
    let job = await startJob(prompt, $("route-select").value, file);
    while (job.status === "queued" || job.status === "running") {
      $("status").textContent = job.stage ?? "Waiting in the queue…";
      $("progress").value = job.progress;
      await new Promise((resolve) => setTimeout(resolve, 700));
      job = await request(`/jobs/${job.job_id}`);
    }
    if (job.status === "failed") throw new Error(job.error);
    await show(job.asset_url);
    setDownloads(job);
    $("status").textContent = `Done in ${job.seconds} s (${(job.size_bytes / 1e6).toFixed(2)} MB)`;
  } catch (error) {
    $("status").textContent = `Could not generate. ${error.message}`;
  } finally {
    $("generate-btn").disabled = false;
    $("progress").hidden = true;
  }
};

// The gallery is static, so it also works on GitHub Pages without the backend.
async function loadGallery() {
  const items = await request("gallery/manifest.json");
  for (const item of items) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = item.title;
    button.onclick = () => show(`gallery/${item.file}`).then(() => ($("status").textContent = item.title));
    const li = document.createElement("li");
    li.append(button);
    $("gallery").append(li);
  }
  if (items.length) {
    await show(`gallery/${items[0].file}`);
    $("status").textContent = `Sample: ${items[0].title}`;
  }
}

loadGallery().catch((error) => ($("status").textContent = `Sample did not load. ${error.message}`));
