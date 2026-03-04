const recordBtn = document.getElementById("recordBtn");
const recordState = document.getElementById("recordState");
const languageSelect = document.getElementById("language");
const transcriptEl = document.getElementById("transcript");
const responseEl = document.getElementById("response");
const detectedLangEl = document.getElementById("detectedLang");
const replyLangEl = document.getElementById("replyLang");
const replyAudioEl = document.getElementById("replyAudio");
const textInput = document.getElementById("textInput");
const sendTextBtn = document.getElementById("sendTextBtn");
const requestStatusEl = document.getElementById("requestStatus");
const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const fileInfoEl = document.getElementById("fileInfo");
const audioReplyToggle = document.getElementById("audioReplyToggle");

let mediaRecorder = null;
let chunks = [];
let streamRef = null;

function setStatus(status) {
  recordState.textContent = status;
  requestStatusEl.textContent = status;
}

function resetStatus() {
  requestStatusEl.textContent = "Ready";
  if (!recordBtn.classList.contains("record-active")) {
    recordState.textContent = "Idle";
  }
}

function renderResult(data) {
  transcriptEl.textContent = data.transcript || "-";
  responseEl.textContent = data.response_text || "-";
  detectedLangEl.textContent = data.detected_language || "-";
  replyLangEl.textContent = data.response_language || "-";

  let hasTtsError = false;
  if (data.audio_url) {
    replyAudioEl.src = data.audio_url;
    replyAudioEl.play().catch(() => {});
  } else {
    replyAudioEl.removeAttribute("src");
    if (data.tts_error) {
      hasTtsError = true;
      requestStatusEl.textContent = `TTS issue: ${data.tts_error}`;
    }
  }

  if (!hasTtsError) {
    resetStatus();
  }
}

function renderError(message) {
  responseEl.textContent = message;
  requestStatusEl.textContent = "Failed";
}

async function postAudio(fileBlob, fileName = "recording.webm") {
  const formData = new FormData();
  formData.append("audio", fileBlob, fileName);
  formData.append("language", languageSelect.value);
  formData.append("include_audio", audioReplyToggle.checked ? "1" : "0");

  const res = await fetch("/api/assistant", {
    method: "POST",
    body: formData,
  });

  const data = await res.json();

  if (!res.ok) {
    throw new Error(data.error || "Failed to process audio");
  }

  renderResult(data);
}

async function sendText() {
  const text = textInput.value.trim();
  if (!text) {
    return;
  }

  sendTextBtn.disabled = true;
  sendTextBtn.textContent = "Sending...";
  setStatus("Processing text...");

  try {
    const res = await fetch("/api/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        language: languageSelect.value,
        include_audio: audioReplyToggle.checked,
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Failed to process text");
    }

    renderResult(data);
  } catch (err) {
    renderError(err.message);
  } finally {
    sendTextBtn.disabled = false;
    sendTextBtn.textContent = "Send";
  }
}

async function sendUploadedFile() {
  const selectedFile = fileInput.files?.[0];
  if (!selectedFile) {
    renderError("Select an audio file before upload.");
    return;
  }

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Uploading...";
  setStatus("Uploading audio...");

  try {
    await postAudio(selectedFile, selectedFile.name);
  } catch (err) {
    renderError(err.message);
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload & Process";
  }
}

async function startRecording() {
  streamRef = await navigator.mediaDevices.getUserMedia({ audio: true });
  const preferredMime =
    MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "audio/webm";
  mediaRecorder = new MediaRecorder(streamRef, {
    mimeType: preferredMime,
    audioBitsPerSecond: 24000,
  });
  chunks = [];

  mediaRecorder.ondataavailable = (event) => {
    if (event.data.size > 0) {
      chunks.push(event.data);
    }
  };

  mediaRecorder.onstop = async () => {
    const audioBlob = new Blob(chunks, { type: mediaRecorder.mimeType || "audio/webm" });

    try {
      setStatus("Processing voice...");
      await postAudio(audioBlob, "recording.webm");
    } catch (err) {
      renderError(err.message);
      resetStatus();
    }

    if (streamRef) {
      streamRef.getTracks().forEach((track) => track.stop());
      streamRef = null;
    }
  };

  mediaRecorder.start(250);
  setStatus("Recording...");
  recordBtn.textContent = "Stop Recording";
  recordBtn.classList.add("record-active");
  recordState.classList.add("recording");
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }

  recordBtn.textContent = "Start Recording";
  recordBtn.classList.remove("record-active");
  recordState.classList.remove("recording");
}

recordBtn.addEventListener("click", async () => {
  try {
    if (!mediaRecorder || mediaRecorder.state === "inactive") {
      await startRecording();
    } else {
      stopRecording();
    }
  } catch (err) {
    renderError(`Microphone access failed: ${err.message}`);
    resetStatus();
  }
});

sendTextBtn.addEventListener("click", sendText);
textInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    sendText();
  }
});

fileInput.addEventListener("change", () => {
  const selectedFile = fileInput.files?.[0];
  if (!selectedFile) {
    fileInfoEl.textContent = "No file selected.";
    return;
  }
  const sizeMb = (selectedFile.size / (1024 * 1024)).toFixed(2);
  fileInfoEl.textContent = `${selectedFile.name} (${sizeMb} MB)`;
});

uploadBtn.addEventListener("click", sendUploadedFile);
