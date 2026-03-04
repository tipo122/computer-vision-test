import { useEffect, useRef, useState, useCallback } from 'react'
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection'
import '@tensorflow/tfjs'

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

// MediaPipe Face Mesh ランドマークインデックス
// 虹彩 (refineLandmarks: true の場合のみ)
const LEFT_IRIS_CENTER = 468
const RIGHT_IRIS_CENTER = 473

// 目の端
const LEFT_EYE_OUTER = 33
const LEFT_EYE_INNER = 133
const LEFT_EYE_TOP = 159
const LEFT_EYE_BOTTOM = 145
const RIGHT_EYE_OUTER = 263
const RIGHT_EYE_INNER = 362
const RIGHT_EYE_TOP = 386
const RIGHT_EYE_BOTTOM = 374

// 頭の向き推定用
const NOSE_TIP = 1
const FOREHEAD = 10
const CHIN = 152
const LEFT_CHEEK = 234
const RIGHT_CHEEK = 454

function estimateGaze(
  keypoints: faceLandmarksDetection.Keypoint[],
): GazeResult {
  const hasIris = keypoints.length >= 478

  // --- 頭の向き推定 ---
  const noseTip = keypoints[NOSE_TIP]
  const leftCheek = keypoints[LEFT_CHEEK]
  const rightCheek = keypoints[RIGHT_CHEEK]
  const forehead = keypoints[FOREHEAD]
  const chin = keypoints[CHIN]

  // 水平方向: 鼻が顔の左右の中心からどれだけずれているか
  const faceCenterX = (leftCheek.x + rightCheek.x) / 2
  const faceWidth = Math.abs(rightCheek.x - leftCheek.x)
  const headYaw = faceWidth > 0 ? (noseTip.x - faceCenterX) / faceWidth : 0

  // 垂直方向: 鼻が顔の上下の中心からどれだけずれているか
  const faceCenterY = (forehead.y + chin.y) / 2
  const faceHeight = Math.abs(chin.y - forehead.y)
  const headPitch = faceHeight > 0 ? (noseTip.y - faceCenterY) / faceHeight : 0

  // 頭が大きく横や上下を向いている場合は「見ていない」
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
    // 左目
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

    // 右目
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

    // 両目の平均偏差
    irisDeviationX = (Math.abs(leftDeviationX) + Math.abs(rightDeviationX)) / 2
    irisDeviationY = (Math.abs(leftDeviationY) + Math.abs(rightDeviationY)) / 2
  }

  // --- 総合判定 ---
  // 頭の向き + 虹彩の偏差を組み合わせてスコア算出
  const headScore = 1 - Math.max(headYawAbs, headPitchAbs) / 0.2
  const irisScore = hasIris
    ? 1 - Math.max(irisDeviationX, irisDeviationY) / 0.3
    : headScore // 虹彩なしの場合は頭の向きのみで判定

  // 虹彩がある場合は虹彩を重視、ない場合は頭の向きのみ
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
  const detectorRef =
    useRef<faceLandmarksDetection.FaceLandmarksDetector | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    faceLandmarksDetection
      .createDetector(
        faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
        {
          runtime: 'tfjs',
          refineLandmarks: true,
          maxFaces: 3,
        },
      )
      .then((detector) => {
        detectorRef.current = detector
        setLoading(false)
      })
  }, [])

  const detectGaze = useCallback(
    async (video: HTMLVideoElement): Promise<GazeResult[]> => {
      if (!detectorRef.current || video.readyState < 2) return []
      const faces = await detectorRef.current.estimateFaces(video)
      return faces.map((face) => estimateGaze(face.keypoints))
    },
    [],
  )

  return { detectGaze, loading }
}
