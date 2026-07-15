/* Shared webcam helpers used by signup/login/main pages. */

async function startCamera(videoEl) {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 }, audio: false });
  videoEl.srcObject = stream;
  await videoEl.play();
  return stream;
}

function stopCamera(stream) {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
}

/* Captures a single frame from a <video> element as a base64 JPEG data URL. */
function captureFrame(videoEl) {
  const canvas = document.createElement("canvas");
  canvas.width = videoEl.videoWidth || 480;
  canvas.height = videoEl.videoHeight || 360;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.85);
}

/* Captures `count` frames spaced `intervalMs` apart, calling onProgress(i, count) along the way. */
function captureFrameSequence(videoEl, count, intervalMs, onProgress) {
  return new Promise((resolve) => {
    const frames = [];
    let i = 0;
    const timer = setInterval(() => {
      frames.push(captureFrame(videoEl));
      i += 1;
      if (onProgress) onProgress(i, count);
      if (i >= count) {
        clearInterval(timer);
        resolve(frames);
      }
    }, intervalMs);
  });
}
