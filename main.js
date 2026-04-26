import { PoseLandmarker, FilesetResolver, DrawingUtils } from '@mediapipe/tasks-vision';

// --- State and Config ---
let poseLandmarker = undefined;
let webcamRunning = false;
let lastVideoTime = -1;
let currentPoseWorldLandmarks = null;
let currentPoseLandmarks = null; // For drawing

const STATE = {
  mode: 'record', // 'record' | 'train'
  recordMode: {
    moveName: '',
    gesturePose: null,
    gestureStatus: 'IDLE', // IDLE, COUNTING_START, WAITING_END_TRIGGER, COUNTING_END, READY_TO_SAVE
    startPose: null,
    endPose: null,
  },
  trainMode: {
    status: 'IDLE', // IDLE, WAITING_FOR_END
    activeMoves: [],
    timeoutId: null,
  },
  savedMoves: [], // { name, startPose, endPose }
  permanentMoves: []
};

function loadFromLocalStorage() {
  try {
    const data = localStorage.getItem('rumbleDojoPermanentMoves');
    if (data) {
      STATE.permanentMoves = JSON.parse(data);
    }
  } catch(e) {
    console.error("Failed to load from local storage", e);
  }
}
loadFromLocalStorage();

function saveToLocalStorage() {
  localStorage.setItem('rumbleDojoPermanentMoves', JSON.stringify(STATE.permanentMoves));
}

// --- DOM Elements ---
const video = document.getElementById('webcam');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const loadingOverlay = document.getElementById('loading-overlay');
const statusOverlay = document.getElementById('status-overlay');
const statusText = document.getElementById('status-text');

// Controls
const strictnessSlider = document.getElementById('strictness-slider');
const strictnessVal = document.getElementById('strictness-val');
let MATCH_THRESHOLD = parseFloat(strictnessSlider.value);

strictnessSlider.addEventListener('input', (e) => {
  MATCH_THRESHOLD = parseFloat(e.target.value);
  strictnessVal.innerText = MATCH_THRESHOLD.toFixed(2);
});

// Sidebar
const btnModeRecord = document.getElementById('btn-mode-record');
const btnModeTrain = document.getElementById('btn-mode-train');
const panelRecord = document.getElementById('panel-record');
const panelTrain = document.getElementById('panel-train');

const moveNameInput = document.getElementById('move-name');
const btnCaptureGesture = document.getElementById('btn-capture-gesture');
const btnCaptureStart = document.getElementById('btn-capture-start');
const btnCaptureEnd = document.getElementById('btn-capture-end');
const btnSaveMove = document.getElementById('btn-save-move');

const gesturePoseStatus = document.getElementById('gesture-pose-status');
const startPoseStatus = document.getElementById('start-pose-status');
const endPoseStatus = document.getElementById('end-pose-status');

const savedMovesList = document.getElementById('saved-moves-list');
const permanentMovesList = document.getElementById('permanent-moves-list');
const logList = document.getElementById('log-list');

// --- Initialization ---
async function initializePoseLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
  );
  
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "./pose_landmarker_lite.task", // Lite model
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.2,
    minPosePresenceConfidence: 0.2,
    minTrackingConfidence: 0.2
  });
  
  loadingOverlay.classList.remove('active');
  startWebcam();
}

function startWebcam() {
  const constraints = { video: true };
  navigator.mediaDevices.getUserMedia(constraints).then((stream) => {
    video.srcObject = stream;
    video.addEventListener("loadeddata", predictWebcam);
    
    // Enable record buttons
    btnCaptureGesture.disabled = false;
    btnCaptureStart.disabled = false;
    btnCaptureEnd.disabled = false;
  });
}

// --- Render Loop ---
function predictWebcam() {
  if (lastVideoTime !== video.currentTime) {
    lastVideoTime = video.currentTime;
    
    // Only update canvas dimensions if video size changes (updating dimensions clears the canvas)
    if (canvasElement.width !== video.videoWidth || canvasElement.height !== video.videoHeight) {
      canvasElement.width = video.videoWidth;
      canvasElement.height = video.videoHeight;
    }

    let startTimeMs = performance.now();
    const poseLandmarkerResult = poseLandmarker.detectForVideo(video, startTimeMs);
    
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    
    if (poseLandmarkerResult.landmarks.length > 0) {
      currentPoseLandmarks = poseLandmarkerResult.landmarks[0];
      currentPoseWorldLandmarks = extractNormalizedWorldVector(poseLandmarkerResult.worldLandmarks[0]);
    }
    
    if (currentPoseLandmarks) {
      const drawingUtils = new DrawingUtils(canvasCtx);
      drawingUtils.drawLandmarks(currentPoseLandmarks, { radius: 3, color: "#d35400" });
      drawingUtils.drawConnectors(currentPoseLandmarks, PoseLandmarker.POSE_CONNECTIONS, { color: "#27ae60", lineWidth: 3 });
      
      processRecordLogic();
      processTrainLogic();
    }
    canvasCtx.restore();
  }
  
  window.requestAnimationFrame(predictWebcam);
}

// --- Pose Math ---
function extractNormalizedWorldVector(worldLandmarks) {
  // Flatten 33 landmarks into 99D vector
  let vector = [];
  for (let lm of worldLandmarks) {
    vector.push(lm.x, lm.y, lm.z);
  }
  // L2 Normalize
  let sumSq = vector.reduce((sum, val) => sum + val * val, 0);
  let mag = Math.sqrt(sumSq);
  if (mag === 0) return vector;
  return vector.map(v => v / mag);
}

function calculateDistance(vec1, vec2) {
  if (!vec1 || !vec2) return Infinity;
  let sumSq = 0;
  for (let i = 0; i < vec1.length; i++) {
    let diff = vec1[i] - vec2[i];
    sumSq += diff * diff;
  }
  return Math.sqrt(sumSq);
}

// --- Core UI & Logic ---

function triggerCapture(btn, statusEl, poseKey, onComplete) {
  if (btn) btn.disabled = true;
  let countdown = 2;
  statusEl.innerText = `Capturing in ${countdown}...`;
  
  const timer = setInterval(() => {
    countdown--;
    if (countdown > 0) {
      statusEl.innerText = `Capturing in ${countdown}...`;
    } else {
      clearInterval(timer);
      if (!currentPoseWorldLandmarks) {
        alert("No pose detected! Please try again.");
        statusEl.innerText = "Failed";
        if (btn) btn.disabled = false;
        
        // Reset states if failed
        if (poseKey === 'startPose') STATE.recordMode.gestureStatus = 'IDLE';
        if (poseKey === 'endPose') STATE.recordMode.gestureStatus = 'WAITING_END_TRIGGER';
        if (poseKey === 'gesturePose') STATE.recordMode.gestureStatus = 'IDLE';
        return;
      }
      
      STATE.recordMode[poseKey] = currentPoseWorldLandmarks;
      statusEl.innerText = "Captured!";
      statusEl.classList.add('success');
      if (btn) btn.disabled = false;
      
      checkSaveReady();
      if (onComplete) onComplete();
    }
  }, 1000);
}

btnCaptureGesture.addEventListener('click', () => {
  STATE.recordMode.gestureStatus = 'COUNTING_GESTURE';
  triggerCapture(btnCaptureGesture, gesturePoseStatus, 'gesturePose', () => {
    STATE.recordMode.gestureStatus = 'IDLE'; // Ready to accept gesture triggers
  });
});

btnCaptureStart.addEventListener('click', () => {
  STATE.recordMode.gestureStatus = 'COUNTING_START';
  triggerCapture(btnCaptureStart, startPoseStatus, 'startPose', () => {
    STATE.recordMode.gestureStatus = 'WAITING_END_TRIGGER';
  });
});

btnCaptureEnd.addEventListener('click', () => {
  STATE.recordMode.gestureStatus = 'COUNTING_END';
  triggerCapture(btnCaptureEnd, endPoseStatus, 'endPose', () => {
    STATE.recordMode.gestureStatus = 'READY_TO_SAVE';
  });
});

btnModeRecord.addEventListener('click', () => {
  STATE.mode = 'record';
  btnModeRecord.classList.add('active');
  btnModeTrain.classList.remove('active');
  panelRecord.classList.add('active');
  panelTrain.classList.remove('active');
  hideBanner();
});

btnModeTrain.addEventListener('click', () => {
  STATE.mode = 'train';
  btnModeTrain.classList.add('active');
  btnModeRecord.classList.remove('active');
  panelTrain.classList.add('active');
  panelRecord.classList.remove('active');
  
  if (STATE.savedMoves.length === 0) {
    showBanner('No moves saved yet! Record some first.', 'info');
  } else {
    showBanner('Training Mode Active. Perform a move!', 'success');
  }
});

moveNameInput.addEventListener('input', checkSaveReady);

function checkSaveReady() {
  if (STATE.recordMode.startPose && STATE.recordMode.endPose && moveNameInput.value.trim() !== '') {
    btnSaveMove.disabled = false;
  } else {
    btnSaveMove.disabled = true;
  }
}

btnSaveMove.addEventListener('click', () => {
  const newMove = {
    name: moveNameInput.value.trim(),
    startPose: STATE.recordMode.startPose,
    endPose: STATE.recordMode.endPose
  };
  STATE.savedMoves.push(newMove);
  
  // Reset UI (Persist gesturePose)
  STATE.recordMode.startPose = null;
  STATE.recordMode.endPose = null;
  STATE.recordMode.gestureStatus = 'IDLE';
  
  moveNameInput.value = '';
  startPoseStatus.innerText = "Not captured";
  startPoseStatus.classList.remove('success');
  endPoseStatus.innerText = "Not captured";
  endPoseStatus.classList.remove('success');
  btnSaveMove.disabled = true;
  
  updateSavedMovesList();
  showBanner(`Move "${newMove.name}" saved!`, 'success');
  setTimeout(hideBanner, 3000);
});

function updateSavedMovesList() {
  savedMovesList.innerHTML = '';
  permanentMovesList.innerHTML = '';
  
  if (STATE.savedMoves.length === 0) {
    savedMovesList.innerHTML = '<li class="empty-list">No session moves yet.</li>';
  } else {
    STATE.savedMoves.forEach((move, idx) => {
      const li = document.createElement('li');
      li.innerHTML = `<span>${move.name}</span> 
                      <div>
                        <button class="action-btn promote-btn" data-idx="${idx}" style="padding: 0.2rem 0.5rem; background: #3498db; color: white; border: none; border-radius: 4px; cursor: pointer; margin-right: 4px;">Promote</button>
                        <button class="action-btn delete-session-btn" data-idx="${idx}" style="padding: 0.2rem 0.5rem; background: #e74c3c; color: white; border: none; border-radius: 4px; cursor: pointer;">Delete</button>
                      </div>`;
      savedMovesList.appendChild(li);
    });
  }

  if (STATE.permanentMoves.length === 0) {
    permanentMovesList.innerHTML = '<li class="empty-list">No permanent moves.</li>';
  } else {
    STATE.permanentMoves.forEach((move, idx) => {
      const li = document.createElement('li');
      li.innerHTML = `<span>${move.name}</span> 
                      <div>
                        <button class="action-btn demote-btn" data-idx="${idx}" style="padding: 0.2rem 0.5rem; background: #f39c12; color: white; border: none; border-radius: 4px; cursor: pointer; margin-right: 4px;">Demote</button>
                        <button class="action-btn delete-perm-btn" data-idx="${idx}" style="padding: 0.2rem 0.5rem; background: #e74c3c; color: white; border: none; border-radius: 4px; cursor: pointer;">Delete</button>
                      </div>`;
      permanentMovesList.appendChild(li);
    });
  }

  document.querySelectorAll('.promote-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const idx = parseInt(e.target.getAttribute('data-idx'));
      const move = STATE.savedMoves.splice(idx, 1)[0];
      STATE.permanentMoves.push(move);
      saveToLocalStorage();
      updateSavedMovesList();
    });
  });

  document.querySelectorAll('.demote-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const idx = parseInt(e.target.getAttribute('data-idx'));
      const move = STATE.permanentMoves.splice(idx, 1)[0];
      STATE.savedMoves.push(move);
      saveToLocalStorage();
      updateSavedMovesList();
    });
  });

  document.querySelectorAll('.delete-session-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const idx = parseInt(e.target.getAttribute('data-idx'));
      STATE.savedMoves.splice(idx, 1);
      updateSavedMovesList();
    });
  });

  document.querySelectorAll('.delete-perm-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const idx = parseInt(e.target.getAttribute('data-idx'));
      STATE.permanentMoves.splice(idx, 1);
      saveToLocalStorage();
      updateSavedMovesList();
    });
  });
}

function logExecution(moveName) {
  const li = document.createElement('li');
  const now = new Date();
  const timeStr = now.getHours().toString().padStart(2, '0') + ':' + now.getMinutes().toString().padStart(2, '0') + ':' + now.getSeconds().toString().padStart(2, '0');
  li.innerHTML = `<span class="time">[${timeStr}]</span> Executed <strong>${moveName}</strong> successfully!`;
  logList.prepend(li);
}

function showBanner(text, type='success') {
  statusText.innerText = text;
  statusOverlay.className = `overlay status-banner visible ${type}`;
}
function hideBanner() {
  statusOverlay.classList.remove('visible');
}

// --- Gesture Record Logic ---
function processRecordLogic() {
  if (STATE.mode !== 'record') return;
  if (!STATE.recordMode.gesturePose || !currentPoseWorldLandmarks) return;

  const dist = calculateDistance(currentPoseWorldLandmarks, STATE.recordMode.gesturePose);
  
  if (dist < MATCH_THRESHOLD) {
    if ((STATE.recordMode.gestureStatus === 'IDLE' && !STATE.recordMode.startPose) || STATE.recordMode.gestureStatus === 'READY_TO_SAVE') {
      
      // If triggered a 3rd time while ready to save, reset
      if (STATE.recordMode.gestureStatus === 'READY_TO_SAVE') {
        STATE.recordMode.startPose = null;
        STATE.recordMode.endPose = null;
        startPoseStatus.innerText = "Not captured";
        startPoseStatus.classList.remove('success');
        endPoseStatus.innerText = "Not captured";
        endPoseStatus.classList.remove('success');
        btnSaveMove.disabled = true;
      }

      STATE.recordMode.gestureStatus = 'COUNTING_START';
      showBanner(`Gesture Detected! Prepare Start Pose in 2s...`, 'info');
      triggerCapture(btnCaptureStart, startPoseStatus, 'startPose', () => {
        STATE.recordMode.gestureStatus = 'WAITING_END_TRIGGER';
        showBanner(`Start Pose Captured! Do gesture again for End Pose.`, 'success');
        setTimeout(() => { if (STATE.recordMode.gestureStatus === 'WAITING_END_TRIGGER') hideBanner(); }, 2000);
      });
    } else if (STATE.recordMode.gestureStatus === 'WAITING_END_TRIGGER' && !STATE.recordMode.endPose) {
      STATE.recordMode.gestureStatus = 'COUNTING_END';
      showBanner(`Gesture Detected! Prepare End Pose in 2s...`, 'info');
      triggerCapture(btnCaptureEnd, endPoseStatus, 'endPose', () => {
        STATE.recordMode.gestureStatus = 'READY_TO_SAVE';
        showBanner(`End Pose Captured! Name and save your move, or gesture again to restart.`, 'success');
        setTimeout(() => { if (STATE.recordMode.gestureStatus === 'READY_TO_SAVE') hideBanner(); }, 3000);
      });
    }
  }
}

// --- Training Logic ---
function processTrainLogic() {
  if (STATE.mode !== 'train') return;
  if (!currentPoseWorldLandmarks) return;
  
  const allMoves = [...STATE.permanentMoves, ...STATE.savedMoves];

  if (STATE.trainMode.status === 'IDLE') {
    // Check all moves for Start Pose match
    const matchedMoves = [];
    for (let i = 0; i < allMoves.length; i++) {
      const move = allMoves[i];
      const dist = calculateDistance(currentPoseWorldLandmarks, move.startPose);
      if (dist < MATCH_THRESHOLD) {
        matchedMoves.push(move);
      }
    }
    
    if (matchedMoves.length > 0) {
      STATE.trainMode.status = 'WAITING_FOR_END';
      STATE.trainMode.activeMoves = matchedMoves;
      
      const moveNames = matchedMoves.map(m => `"${m.name}"`).join(' or ');
      showBanner(`Start pose detected! Execute: ${moveNames}`, 'info');
      
      // Timeout if end pose not reached in 3 seconds
      STATE.trainMode.timeoutId = setTimeout(() => {
        if (STATE.trainMode.status === 'WAITING_FOR_END') {
          STATE.trainMode.status = 'IDLE';
          STATE.trainMode.activeMoves = [];
          showBanner(`Move failed (timeout). Try again!`, 'info');
          setTimeout(hideBanner, 2000);
        }
      }, 3000);
    }
  } else if (STATE.trainMode.status === 'WAITING_FOR_END') {
    for (let i = 0; i < STATE.trainMode.activeMoves.length; i++) {
      const activeMove = STATE.trainMode.activeMoves[i];
      const dist = calculateDistance(currentPoseWorldLandmarks, activeMove.endPose);
      
      if (dist < MATCH_THRESHOLD) {
        // Matched End Pose! Success!
        clearTimeout(STATE.trainMode.timeoutId);
        STATE.trainMode.status = 'IDLE';
        STATE.trainMode.activeMoves = [];
        
        logExecution(activeMove.name);
        showBanner(`Nailed it! Executed "${activeMove.name}"!`, 'success');
        setTimeout(hideBanner, 3000);
        break; // We successfully matched a move, stop checking
      }
    }
  }
}

// Ensure saved lists render on startup
updateSavedMovesList();

// Start app
initializePoseLandmarker();
