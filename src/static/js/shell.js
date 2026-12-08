(() => {
  const cameraDot = document.getElementById("shell-camera-dot");
  const cameraStatus = document.getElementById("shell-camera-status");
  const fpsStatus = document.getElementById("shell-fps-status");

  async function refreshShellStatus() {
    try {
      const response = await fetch("/api/state", {cache: "no-store"});
      if (!response.ok) throw new Error("Could not read local session state.");
      const data = await response.json();
      const job = data.job || {};
      const cameraOpen = job.camera_status === "open";
      cameraStatus.textContent = cameraOpen ? "Camera open" : "Camera idle";
      cameraDot.className = `status-dot ${cameraOpen ? "good" : "idle"}`;
      fpsStatus.textContent = Number.isFinite(job.processing_fps)
        ? `${job.processing_fps.toFixed(1)} fps · local only`
        : "Local only";
    } catch (_error) {
      cameraStatus.textContent = "Camera idle";
      cameraDot.className = "status-dot idle";
      fpsStatus.textContent = "Local only";
    } finally {
      window.setTimeout(refreshShellStatus, 3000);
    }
  }

  refreshShellStatus();
})();
