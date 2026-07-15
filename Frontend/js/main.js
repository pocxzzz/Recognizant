let stream = null;
let lastImagePath = null;
let lastMatches = [];

async function checkSession() {
  const res = await fetch("/api/session");
  const data = await res.json();
  if (!data.username) {
    location.href = "/login.html";
    return;
  }
  document.getElementById("welcomeMsg").textContent = `Signed in as ${data.username}`;
}
checkSession();

async function logout() {
  await fetch("/api/logout", { method: "POST" });
  location.href = "/login.html";
}

function clearMessages() {
  document.getElementById("errorMsg").textContent = "";
}

// ---- File upload path ----
document.getElementById("fileInput").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  previewAndScan(file);
});

function previewAndScan(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById("previewImg").src = e.target.result;
    document.getElementById("previewImg").classList.remove("hidden");
  };
  reader.readAsDataURL(file);
  scanImage(file);
}

// ---- Camera path ----
async function toggleCamera() {
  const video = document.getElementById("video");
  const status = document.getElementById("cameraStatus");
  if (stream) {
    stopCamera(stream);
    stream = null;
    status.textContent = "Camera off";
    return;
  }
  try {
    stream = await startCamera(video);
    status.textContent = "Camera on";
  } catch (e) {
    status.textContent = "Could not access camera: " + e.message;
  }
}

function dataURLtoBlob(dataUrl) {
  const [header, b64] = dataUrl.split(",");
  const mime = header.match(/:(.*?);/)[1];
  const binary = atob(b64);
  const arr = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) arr[i] = binary.charCodeAt(i);
  return new Blob([arr], { type: mime });
}

async function captureFromCamera() {
  const video = document.getElementById("video");
  if (!stream) {
    document.getElementById("errorMsg").textContent = "Start the camera first.";
    return;
  }
  const dataUrl = captureFrame(video);
  document.getElementById("previewImg").src = dataUrl;
  document.getElementById("previewImg").classList.remove("hidden");
  const blob = dataURLtoBlob(dataUrl);
  scanImage(blob, "capture.jpg");
}

// ---- Scan + similarity search ----
async function scanImage(fileOrBlob, filename) {
  clearMessages();
  document.getElementById("resultsSection").classList.add("hidden");
  document.getElementById("proceedRow").classList.add("hidden");
  document.getElementById("scanStatus").textContent = "Scanning and searching for similar images...";

  const formData = new FormData();
  formData.append("image", fileOrBlob, filename || fileOrBlob.name);

  const res = await fetch("/api/scan", { method: "POST", body: formData });
  const data = await res.json();

  document.getElementById("scanStatus").textContent = "";

  if (!data.ok) {
    document.getElementById("errorMsg").textContent = data.error || "Scan failed.";
    return;
  }

  lastImagePath = data.image_path;
  lastMatches = data.matches;

  const grid = document.getElementById("matchGrid");
  grid.innerHTML = "";
  if (data.matches.length === 0) {
    grid.innerHTML = '<p style="color:var(--text-dim)">No sufficiently similar images found in the dataset.</p>';
  } else {
    for (const m of data.matches) {
      const card = document.createElement("div");
      card.className = "match-card";
      card.innerHTML = `
        <img src="${m.url}" alt="${m.category}" />
        <div class="meta"><b>${m.category}</b>similarity: ${(m.score * 100).toFixed(1)}%</div>
      `;
      grid.appendChild(card);
    }
  }

  document.getElementById("resultsSection").classList.remove("hidden");
  document.getElementById("proceedRow").classList.remove("hidden");
}

function proceedToInformation() {
  if (!lastImagePath) return;
  const payload = { image_path: lastImagePath, matches: lastMatches };
  sessionStorage.setItem("recognizant_scan", JSON.stringify(payload));
  location.href = "/information.html";
}
