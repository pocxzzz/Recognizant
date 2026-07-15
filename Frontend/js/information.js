async function checkSessionAndLoad() {
  const sessionRes = await fetch("/api/session");
  const sessionData = await sessionRes.json();
  if (!sessionData.username) {
    location.href = "/login.html";
    return;
  }

  const raw = sessionStorage.getItem("recognizant_scan");
  if (!raw) {
    document.getElementById("description").textContent =
      "No scan found. Go back to the Main interface and upload or capture a photo first.";
    return;
  }
  const { image_path, matches } = JSON.parse(raw);

  document.getElementById("infoImg").src = `/api/uploaded_image?path=${encodeURIComponent(image_path)}`;
  document.getElementById("description").textContent = "Analyzing image, please wait...";

  const res = await fetch("/api/describe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_path, matches }),
  });
  const data = await res.json();

  if (data.ok) {
    document.getElementById("description").textContent = data.description;
  } else {
    document.getElementById("description").textContent = data.error || "Could not generate description.";
  }
}
checkSessionAndLoad();

async function logout() {
  await fetch("/api/logout", { method: "POST" });
  location.href = "/login.html";
}

function backToMain() {
  location.href = "/main.html";
}
