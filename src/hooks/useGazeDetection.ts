import { useEffect, useRef, useState, useCallback } from 'react'
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision'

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

export interface FaceWithGaze {
  box: { x: number; y: number; width: number; height: number }
  gaze: GazeResult
}

// MediaPipe Face Mesh landmark indices (478 points + 10 iris)
const LEFT_IRIS_CENTER = 468
const RIGHT_IRIS_CENTER = 473

const LEFT_EYE_OUTER = 33
const LEFT_EYE_INNER = 133
const LEFT_EYE_TOP = 159
const LEFT_EYE_BOTTOM = 145
const RIGHT_EYE_OUTER = 263
const RIGHT_EYE_INNER = 362
const RIGHT_EYE_TOP = 386
const RIGHT_EYE_BOTTOM = 374

const NOSE_TIP = 1
const FOREHEAD = 10
const CHIN = 152
const LEFT_CHEEK = 234
const RIGHT_CHEEK = 454

interface Pt {
  x: number
  y: number
  z: number
}

function estimateGaze(keypoints: Pt[]): GazeResult {
  const hasIris = keypoints.length >= 478

  // --- 頭の向き推定 ---
  const noseTip = keypoints[NOSE_TIP]
  const leftCheek = keypoints[LEFT_CHEEK]
  const rightCheek = keypoints[RIGHT_CHEEK]
  const forehead = keypoints[FOREHEAD]
  const chin = keypoints[CHIN]

  const faceCenterX = (leftCheek.x + rightCheek.x) / 2
  const faceWidth = Math.abs(rightCheek.x - leftCheek.x)
  const headYaw = faceWidth > 0 ? (noseTip.x - faceCenterX) / faceWidth : 0

  const faceCenterY = (forehead.y + chin.y) / 2
  const faceHeight = Math.abs(chin.y - forehead.y)
  const headPitch = faceHeight > 0 ? (noseTip.y - faceCenterY) / faceHeight : 0

  const headYawAbs = Math.abs(headYaw)
  const headPitchAbs = Math.abs(headPitch)

  if (headYawAbs > 0.15 || headPitchAbs > 0.15) {
    return {
      isLookingAtCamera: false,
      confidence: Math.max(0, 1 - Math.max(headYawAbs, headPitchAbs) / 0.3),
      debug: {
        irisDeviationX: 0,
        irisDeviationY: 0,
        headYaw,
        headPitch,
        hasIris,
      },
    }
  }

  // --- 虹彩ベースの視線推定 ---
  let irisDeviationX = 0
  let irisDeviationY = 0

  if (hasIris) {
    const leftIris = keypoints[LEFT_IRIS_CENTER]
    const leftOuter = keypoints[LEFT_EYE_OUTER]
    const leftInner = keypoints[LEFT_EYE_INNER]
    const leftTop = keypoints[LEFT_EYE_TOP]
    const leftBottom = keypoints[LEFT_EYE_BOTTOM]

    const leftEyeW = Math.abs(leftInner.x - leftOuter.x)
    const leftEyeH = Math.abs(leftBottom.y - leftTop.y)
    const leftEyeCenterX = (leftOuter.x + leftInner.x) / 2
    const leftEyeCenterY = (leftTop.y + leftBottom.y) / 2
    const leftDeviationX =
      leftEyeW > 0 ? (leftIris.x - leftEyeCenterX) / leftEyeW : 0
    const leftDeviationY =
      leftEyeH > 0 ? (leftIris.y - leftEyeCenterY) / leftEyeH : 0

    const rightIris = keypoints[RIGHT_IRIS_CENTER]
    const rightOuter = keypoints[RIGHT_EYE_OUTER]
    const rightInner = keypoints[RIGHT_EYE_INNER]
    const rightTop = keypoints[RIGHT_EYE_TOP]
    const rightBottom = keypoints[RIGHT_EYE_BOTTOM]

    const rightEyeW = Math.abs(rightInner.x - rightOuter.x)
    const rightEyeH = Math.abs(rightBottom.y - rightTop.y)
    const rightEyeCenterX = (rightOuter.x + rightInner.x) / 2
    const rightEyeCenterY = (rightTop.y + rightBottom.y) / 2
    const rightDeviationX =
      rightEyeW > 0 ? (rightIris.x - rightEyeCenterX) / rightEyeW : 0
    const rightDeviationY =
      rightEyeH > 0 ? (rightIris.y - rightEyeCenterY) / rightEyeH : 0

    irisDeviationX = (Math.abs(leftDeviationX) + Math.abs(rightDeviationX)) / 2
    irisDeviationY = (Math.abs(leftDeviationY) + Math.abs(rightDeviationY)) / 2
  }

  // --- 総合判定 ---
  const headScore = 1 - Math.max(headYawAbs, headPitchAbs) / 0.2
  const irisScore = hasIris
    ? 1 - Math.max(irisDeviationX, irisDeviationY) / 0.3
    : headScore

  const combinedScore = hasIris
    ? headScore * 0.4 + irisScore * 0.6
    : headScore

  const confidence = Math.max(0, Math.min(1, combinedScore))
  const isLookingAtCamera = confidence > 0.6

  return {
    isLookingAtCamera,
    confidence,
    debug: {
      irisDeviationX,
      irisDeviationY,
      headYaw,
      headPitch,
      hasIris,
    },
  }
}

export function useGazeDetection() {
  const landmarkerRef = useRef<FaceLandmarker | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    async function init() {
      try {
        console.log('[gaze-detection] Loading MediaPipe Face Landmarker (WASM) ...')
        const vision = await FilesetResolver.forVisionTasks(
          '/wasm',
        )
        const landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/models/face_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numFaces: 3,
          outputFacialTransformationMatrixes: false,
          outputFaceBlendshapes: false,
        })
        landmarkerRef.current = landmarker
        setLoading(false)
        console.log('[gaze-detection] Face Landmarker loaded')
      } catch (e) {
        console.error('[gaze-detection] Load failed:', e)
        // GPU fallback to CPU
        try {
          console.log('[gaze-detection] Retrying with CPU delegate ...')
          const vision = await FilesetResolver.forVisionTasks(
            '/wasm',
          )
          const landmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/face_landmarker.task',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numFaces: 3,
          })
          landmarkerRef.current = landmarker
          setLoading(false)
          console.log('[gaze-detection] Face Landmarker loaded (CPU)')
        } catch (e2) {
          console.error('[gaze-detection] CPU fallback also failed:', e2)
        }
      }
    }
    init()
  }, [])

  const detectGaze = useCallback(
    (video: HTMLVideoElement): FaceWithGaze[] => {
      if (!landmarkerRef.current || video.readyState < 2) return []

      try {
        const result = landmarkerRef.current.detectForVideo(
          video,
          performance.now(),
        )

        if (!result.faceLandmarks || result.faceLandmarks.length === 0) return []

        console.log(
          `[gaze-detection] MediaPipe detected: ${result.faceLandmarks.length} faces, ` +
            `keypoints: ${result.faceLandmarks[0].length}`,
        )

        return result.faceLandmarks.map((landmarks) => {
          // ランドマークは正規化座標 (0-1) なので、ビデオ解像度に変換
          const w = video.videoWidth
          const h = video.videoHeight
          const keypoints = landmarks.map((lm) => ({
            x: lm.x * w,
            y: lm.y * h,
            z: lm.z * w,
          }))

          // バウンディングボックスを目・鼻・顎から推定
          const xs = keypoints.map((p) => p.x)
          const ys = keypoints.map((p) => p.y)
          const minX = Math.min(...xs)
          const maxX = Math.max(...xs)
          const minY = Math.min(...ys)
          const maxY = Math.max(...ys)

          return {
            box: { x: minX, y: minY, width: maxX - minX, height: maxY - minY },
            gaze: estimateGaze(keypoints),
          }
        })
      } catch (e) {
        console.error('[gaze-detection] detectForVideo error:', e)
        return []
      }
    },
    [],
  )

  return { detectGaze, loading }
}
