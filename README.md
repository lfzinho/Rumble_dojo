# 🥋 Rumble Dojo

**Rumble Dojo** is a hands-free, webcam-based pose training application built to help you master the movements of the VR game **Rumble**—even when you don't have your headset on!

Powered by **MediaPipe's Pose Landmarker**, the Dojo actively tracks your skeleton in real time right in the browser, matching your physical stances against your custom-recorded game moves.

![Rumble Dojo](https://img.shields.io/badge/Status-Active-brightgreen)
![Tech Stack](https://img.shields.io/badge/Tech-Vanilla_JS_|_Vite_|_MediaPipe-blue)

## ✨ Features

- 📸 **Real-Time Pose Tracking**: Uses the lightweight `pose_landmarker_lite` model for fast, local inference (no data is sent to the cloud!).
- 🦾 **Hands-Free Record Gestures**: Set a custom "Record Gesture" (like crossing your arms) to automatically trigger countdown timers for capturing your Start and End poses without ever touching the mouse.
- 🎯 **Adjustable Strictness Slider**: Fine-tune the pose-matching algorithm. Make it highly permissive for casual practice or extremely strict to perfect your competitive forms.
- 💾 **Session & Permanent Moves**: Easily test out new session moves, or promote your perfected moves to "Permanent Moves" which are saved locally to your browser and persist across reloads.
- 🤖 **Smart Overlap Detection**: Multiple moves share the same starting pose? No problem. The Dojo tracks all possible active moves and validates whichever ending pose you strike first.

## 🚀 Getting Started

To run the Dojo locally:

1. Clone the repository:
   ```bash
   git clone https://github.com/lfzinho/Rumble_dojo.git
   cd Rumble_dojo
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start the Vite development server:
   ```bash
   npm run dev
   ```
4. Open the localhost URL in your browser and allow webcam permissions to begin training!

## 🧠 How the Matching Works

The app calculates the relative angles and 3-dimensional Euclidean distances between key body joints. By using MediaPipe's normalized `worldLandmarks`, the application evaluates your pose relative to your center of gravity (the hips), ensuring your moves are recognized regardless of how close or far you stand from your webcam.

## 🛠️ Built With
- HTML/CSS (Light-mode Dojo Theme)
- Vanilla JavaScript
- [Vite](https://vitejs.dev/)
- [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/index)
