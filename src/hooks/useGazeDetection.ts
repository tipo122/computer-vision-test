import { useCallback } from 'react'
import * as faceapi from '@vladmandic/face-api'

export interface GazeResult {
  isLookingAtCamera: boolean
  confidence: number
  debug?: {
    irisDeviationX: number
    irisDeviationY: number
    headYaw: number
    headPitch: number
    hasIris: boolean
  }
}

// face-api.js 68-point landmark indices
// 左目: 36-41, 右目: 42-47
// 鼻先: 30, 鼻根: 27
// 顔輪郭: 0(右端) - 16(左端), 8(顎先)

function estimateGazeFromLandmarks(landmarks: faceapi.FaceLandmarks68): GazeResult {
  const pts = landmarks.positions

  // --- 頭の向き推定 ---
  const noseTip = pts[30]
  const leftFace = pts[0] // 顔の右端（画像上は左）
  const rightFace = pts[16] // 顔の左端（画像上は右）
  const chin = pts[8]
  const noseBridge = pts[27] // 鼻根

  const faceCenterX = (leftFace.x + rightFace.x) / 2
  const faceWidth = Math.abs(rightFace.x - leftFace.x)
  const headYaw = faceWidth > 0 ? (noseTip.x - faceCenterX) / faceWidth : 0

  const faceHeight = Math.abs(chin.y - noseBridge.y)
  const faceCenterY = (noseBridge.y + chin.y) / 2
  const headPitch = faceHeight > 0 ? (noseTip.y - faceCenterY) / faceHeight : 0

  const headYawAbs = Math.abs(headYaw)
  const headPitchAbs = Math.abs(headPitch)

  if (headYawAbs > 0.2 || headPitchAbs > 0.25) {
    return {
      isLookingAtCamera: false,
      confidence: Math.max(0, 1 - Math.max(headYawAbs, headPitchAbs) / 0.4),
      debug: {
        irisDeviationX: 0,
        irisDeviationY: 0,
        headYaw,
        headPitch,
        hasIris: false,
      },
    }
  }

  // --- 目の開き具合と瞳の位置推定 ---
  // 左目 (landmarks 36-41)
  const leftEyeOuter = pts[36]
  const leftEyeInner = pts[39]
  const leftEyeTop = pts[37].y < pts[38].y ? pts[37] : pts[38]
  const leftEyeBottom = pts[40].y > pts[41].y ? pts[40] : pts[41]

  // 右目 (landmarks 42-47)
  const rightEyeOuter = pts[45]
  const rightEyeInner = pts[42]
  const rightEyeTop = pts[43].y < pts[44].y ? pts[43] : pts[44]
  const rightEyeBottom = pts[46].y > pts[47].y ? pts[46] : pts[47]

  // 目の中心（瞳の近似位置）
  const leftEyeCenterX = (leftEyeOuter.x + leftEyeInner.x) / 2
  const leftEyeCenterY = (leftEyeTop.y + leftEyeBottom.y) / 2
  const leftEyeW = Math.abs(leftEyeInner.x - leftEyeOuter.x)
  const leftEyeH = Math.abs(leftEyeBottom.y - leftEyeTop.y)

  const rightEyeCenterX = (rightEyeOuter.x + rightEyeInner.x) / 2
  const rightEyeCenterY = (rightEyeTop.y + rightEyeBottom.y) / 2
  const rightEyeW = Math.abs(rightEyeInner.x - rightEyeOuter.x)
  const rightEyeH = Math.abs(rightEyeBottom.y - rightEyeTop.y)

  // 目のアスペクト比 (EAR) — 目が開いているか
  const leftEAR = leftEyeW > 0 ? leftEyeH / leftEyeW : 0
  const rightEAR = rightEyeW > 0 ? rightEyeH / rightEyeW : 0
  const avgEAR = (leftEAR + rightEAR) / 2

  // 目が閉じている場合は見ていない
  if (avgEAR < 0.15) {
    return {
      isLookingAtCamera: false,
      confidence: 0.1,
      debug: {
        irisDeviationX: 0,
        irisDeviationY: 0,
        headYaw,
        headPitch,
        hasIris: false,
      },
    }
  }

  // 6点の目のランドマークから瞳位置を推定
  // 左目の全6点の平均
  const leftPupilX =
    (pts[36].x + pts[37].x + pts[38].x + pts[39].x + pts[40].x + pts[41].x) / 6
  const leftPupilY =
    (pts[36].y + pts[37].y + pts[38].y + pts[39].y + pts[40].y + pts[41].y) / 6
  const rightPupilX =
    (pts[42].x + pts[43].x + pts[44].x + pts[45].x + pts[46].x + pts[47].x) / 6
  const rightPupilY =
    (pts[42].y + pts[43].y + pts[44].y + pts[45].y + pts[46].y + pts[47].y) / 6

  // 瞳が目の中心からどれだけずれているか
  const leftDeviationX = leftEyeW > 0 ? (leftPupilX - leftEyeCenterX) / leftEyeW : 0
  const leftDeviationY = leftEyeH > 0 ? (leftPupilY - leftEyeCenterY) / leftEyeH : 0
  const rightDeviationX =
    rightEyeW > 0 ? (rightPupilX - rightEyeCenterX) / rightEyeW : 0
  const rightDeviationY =
    rightEyeH > 0 ? (rightPupilY - rightEyeCenterY) / rightEyeH : 0

  const irisDeviationX = (Math.abs(leftDeviationX) + Math.abs(rightDeviationX)) / 2
  const irisDeviationY = (Math.abs(leftDeviationY) + Math.abs(rightDeviationY)) / 2

  // --- 総合判定 ---
  const headScore = 1 - Math.max(headYawAbs, headPitchAbs) / 0.25
  const eyeScore = 1 - Math.max(irisDeviationX, irisDeviationY) / 0.3

  const combinedScore = headScore * 0.6 + eyeScore * 0.4
  const confidence = Math.max(0, Math.min(1, combinedScore))
  const isLookingAtCamera = confidence > 0.5

  return {
    isLookingAtCamera,
    confidence,
    debug: {
      irisDeviationX,
      irisDeviationY,
      headYaw,
      headPitch,
      hasIris: false,
    },
  }
}

export interface FaceWithGaze {
  detection: faceapi.FaceDetection
  landmarks: faceapi.FaceLandmarks68
  gaze: GazeResult
}

export function useGazeDetection() {
  const detectGaze = useCallback(
    async (video: HTMLVideoElement): Promise<FaceWithGaze[]> => {
      if (video.readyState < 2) return []

      try {
        const options = new faceapi.TinyFaceDetectorOptions({
          inputSize: 320,
          scoreThreshold: 0.3,
        })
        const detections = await faceapi
          .detectAllFaces(video, options)
          .withFaceLandmarks()

        console.log(`[gaze-detection] face-api detected: ${detections.length} faces`)

        return detections.map((d) => ({
          detection: d.detection,
          landmarks: d.landmarks,
          gaze: estimateGazeFromLandmarks(d.landmarks),
        }))
      } catch (e) {
        console.error('[gaze-detection] error:', e)
        return []
      }
    },
    [],
  )

  // loading は不要（face-api のモデルは useFaceRecognition でロード済み）
  return { detectGaze, loading: false }
}
