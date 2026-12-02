// Pneumonia classification with the customized CNN, running in the browser (TensorFlow.js).
// The architecture mirrors build_custom_cnn() in the notebook; weights come from export_web_model.py.
// Preprocessing reproduces the Python pipeline exactly:
//   PIL Image.convert("L")  ->  PIL resize((128,128), BILINEAR)  ->  / 255
const IMG_SIZE = 128;
const EXAMPLES = ["normal_test_1.jpeg", "normal_test_2.jpeg", "pneumonia_test_1.jpeg", "pneumonia_test_2.jpeg"];
const $ = id => document.getElementById(id);
const fileInput = $("file"), preview = $("preview"), placeholder = $("placeholder"), drop = $("drop");
const classifyBtn = $("classify"), clearBtn = $("clear"), statusEl = $("status");
let model = null, imageReady = false;

const setStatus = msg => { statusEl.textContent = msg; };
const updateButton = () => { classifyBtn.disabled = !(model && imageReady); };
window.addEventListener("error", e => setStatus(`Error: ${e.message}`));
window.addEventListener("unhandledrejection", e => setStatus(`Error: ${e.reason && e.reason.message || e.reason}`));

// ---------- model ----------
function buildModel() {
  const m = tf.sequential();
  [32, 64, 128].forEach((filters, i) => {
    const conv = { filters, kernelSize: 3, padding: "same", useBias: false };
    if (i === 0) conv.inputShape = [IMG_SIZE, IMG_SIZE, 1];
    m.add(tf.layers.conv2d(conv));
    m.add(tf.layers.batchNormalization({ epsilon: 0.001 }));
    m.add(tf.layers.activation({ activation: "relu" }));
    m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  });
  m.add(tf.layers.flatten());
  m.add(tf.layers.dropout({ rate: 0.5 }));
  m.add(tf.layers.dense({ units: 128, activation: "relu" }));
  m.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
  return m;
}

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} returned HTTP ${r.status}`);
  return r;
}

async function loadModel() {
  const manifest = await (await fetchOk("manifest.json")).json();
  const data = new Float32Array(await (await fetchOk("weights.bin")).arrayBuffer());
  const m = buildModel();
  const layers = m.layers.filter(l => l.weights.length > 0);
  if (layers.length !== manifest.length) throw new Error(`Layer mismatch: ${layers.length} vs ${manifest.length}`);
  layers.forEach((layer, i) => {
    layer.setWeights(manifest[i].weights.map(w => tf.tensor(data.slice(w.offset, w.offset + w.size), w.shape)));
  });
  tf.tidy(() => m.predict(tf.zeros([1, IMG_SIZE, IMG_SIZE, 1])));   // warm-up
  return m;
}

// ---------- preprocessing identical to PIL ----------
function toGrayPIL(img) {
  const c = document.createElement("canvas");
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  const ctx = c.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const rgba = ctx.getImageData(0, 0, c.width, c.height).data;
  const g = new Uint8Array(c.width * c.height);
  for (let i = 0, j = 0; j < g.length; i += 4, j++) {
    // PIL "L" conversion (ITU-R 601-2 luma, fixed point)
    g[j] = (rgba[i] * 19595 + rgba[i + 1] * 38470 + rgba[i + 2] * 7471 + 0x8000) >> 16;
  }
  return { g, w: c.width, h: c.height };
}

// PIL's BILINEAR resampling: triangle filter whose support grows with the downscale factor (antialiasing)
function coeffs(inSize, outSize) {
  const scale = inSize / outSize, filterscale = Math.max(scale, 1), support = filterscale;
  const out = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale, ss = 1 / filterscale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
    const k = []; let ww = 0;
    for (let x = xmin; x < xmax; x++) {
      const t = Math.abs((x - center + 0.5) * ss);
      const w = t < 1 ? 1 - t : 0;
      k.push(w); ww += w;
    }
    out.push({ xmin, k: k.map(v => (ww ? v / ww : 0)) });
  }
  return out;
}
const clip8 = v => Math.min(255, Math.max(0, Math.round(v)));

function resizePIL({ g, w, h }, size) {
  const cx = coeffs(w, size), cy = coeffs(h, size);
  const tmp = new Uint8Array(size * h);              // horizontal pass first (as PIL does)
  for (let y = 0; y < h; y++) for (let x = 0; x < size; x++) {
    const { xmin, k } = cx[x]; let s = 0;
    for (let i = 0; i < k.length; i++) s += g[y * w + xmin + i] * k[i];
    tmp[y * size + x] = clip8(s);
  }
  const out = new Float32Array(size * size);          // then vertical pass
  for (let y = 0; y < size; y++) {
    const { xmin, k } = cy[y];
    for (let x = 0; x < size; x++) {
      let s = 0;
      for (let i = 0; i < k.length; i++) s += tmp[(xmin + i) * size + x] * k[i];
      out[y * size + x] = clip8(s) / 255;              // normalize to [0, 1]
    }
  }
  return out;
}

function preprocess(img) {
  return tf.tensor4d(resizePIL(toGrayPIL(img), IMG_SIZE), [1, IMG_SIZE, IMG_SIZE, 1]);
}

// ---------- UI ----------
function showResult(p) {
  const pn = 1 - p, label = p >= 0.5 ? "Pneumonia" : "Normal";
  $("prediction").textContent = `Prediction: ${label}`;
  $("predSub").textContent = `Confidence ${(Math.max(p, pn) * 100).toFixed(1)}% · decision threshold 0.5`;
  $("barNormal").style.width = `${pn * 100}%`;
  $("barPneumonia").style.width = `${p * 100}%`;
  $("pNormal").textContent = `${(pn * 100).toFixed(1)}%`;
  $("pPneumonia").textContent = `${(p * 100).toFixed(1)}%`;
}

function resetResults() {
  $("prediction").textContent = "–";
  $("predSub").textContent = "";
  ["barNormal", "barPneumonia"].forEach(id => { $(id).style.width = "0"; });
  ["pNormal", "pPneumonia"].forEach(id => { $(id).textContent = "–"; });
}

function showImage(src, name) {
  preview.onload = () => {
    preview.hidden = false; placeholder.hidden = true; imageReady = true;
    resetResults(); updateButton();
    setStatus(model ? `Loaded: ${name}. Click Classify Image.` : `Loaded: ${name} (model still loading…)`);
  };
  preview.onerror = () => { imageReady = false; updateButton(); setStatus("The image could not be displayed."); };
  preview.src = src;
}

function handleFile(file) {
  const okType = /\.(jpe?g|png)$/i.test(file.name) && /^image\/(jpeg|png)$/.test(file.type || "image/jpeg");
  if (!okType) { setStatus("Unsupported file. Please upload a JPG, JPEG or PNG image."); return; }
  const reader = new FileReader();
  reader.onload = () => showImage(reader.result, file.name);
  reader.onerror = () => setStatus("The file could not be read.");
  reader.readAsDataURL(file);
}

fileInput.addEventListener("change", () => { if (fileInput.files[0]) handleFile(fileInput.files[0]); });
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => { if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });

EXAMPLES.forEach(name => {
  const t = document.createElement("img");
  t.src = `examples/${name}`; t.alt = name; t.title = name;
  // Hugging Face serves large files from a CDN on another origin; drawing such an <img> on a canvas
  // would "taint" it and block getImageData. Fetching the bytes and using a same-origin blob URL avoids that.
  t.addEventListener("click", async () => {
    fileInput.value = "";
    try {
      const blob = await (await fetchOk(`examples/${name}`)).blob();
      showImage(URL.createObjectURL(blob), name);
    } catch (err) { setStatus(`Example could not be loaded: ${err.message}`); }
  });
  $("examples").appendChild(t);
});

classifyBtn.addEventListener("click", async () => {
  if (!model || !imageReady) return;
  classifyBtn.disabled = true;
  setStatus("Classifying…");
  const t0 = performance.now();
  const x = preprocess(preview);
  const t1 = performance.now();
  const out = model.predict(x);
  const p = (await out.data())[0];
  const t2 = performance.now();
  x.dispose(); out.dispose();
  showResult(p);
  setStatus(`P(Pneumonia) = ${p.toFixed(4)} · preprocessing ${(t1 - t0).toFixed(0)} ms · inference ${(t2 - t1).toFixed(0)} ms (${tf.getBackend()} backend)`);
  updateButton();
});

clearBtn.addEventListener("click", () => {
  fileInput.value = "";
  preview.removeAttribute("src"); preview.hidden = true; placeholder.hidden = false;
  imageReady = false; resetResults(); updateButton();
  setStatus(model ? "Model ready. Upload an image." : "Loading model…");
});

if (typeof tf === "undefined") {
  setStatus("TensorFlow.js could not be loaded (tf.min.js is missing).");
} else {
  setStatus("Loading model (16 MB)…");
  loadModel()
    .then(m => { model = m; setStatus(imageReady ? "Model ready. Click Classify Image." : "Model ready. Upload an image."); updateButton(); })
    .catch(err => setStatus(`Model failed to load: ${err.message}`));
}
