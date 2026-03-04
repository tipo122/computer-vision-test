import { useEffect, useRef, useState, useCallback } from 'react'
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection'
import '@tensorflow/tfjs'

export interface GazeResult {
  isLookingAtCamera: boolean
  confidence: number
}

// MediaPipe Face Mesh の虹彩ランドマークインデックス
const LEFT_IRIS = [468, 469, 470, 471, 472]
const RIGHT_IRIS = [473, 474, 475, 476, 477]
const LEFT_EYE_INNER = 133
const LEFT_EYE_OUTER = 33
const RIGHT_EYE_INNER = 362
const RIGHT_EYE_OUTER = 263

function estimateGaze(
  keypoints: faceLandmarksDetection.Keypoint[],
): GazeResult {
  if (keypoints.length < 478) {
    return { isLookingAtCamera: false, confidence: 0 }
  }

  // 左目の虹彩中心を計算
  const leftIrisCenter = {
    x: LEFT_IRIS.reduce((s, i) => s + keypoints[i].x, 0) / LEFT_IRIS.length,
    y: LEFT_IRIS.reduce((s, i) => s + keypoints[i].y, 0) / LEFT_IRIS.length,
  }

  // 右目の虹彩中心を計算
  const rightIrisCenter = {
    x: RIGHT_IRIS.reduce((s, i) => s + keypoints[i].x, 0) / RIGHT_IRIS.length,
    y: RIGHT_IRIS.reduce((s, i) => s + keypoints[i].y, 0) / RIGHT_IRIS.length,
  }

  // 各目における虹彩の相対位置を計算（0=外側, 1=内側）
  const leftEyeWidth = Math.abs(
    keypoints[LEFT_EYE_INNER].x - keypoints[LEFT_EYE_OUTER].x,
  )
  const leftIrisRatio =
    (leftIrisCenter.x - keypoints[LEFT_EYE_OUTER].x) / leftEyeWidth

  const rightEyeWidth = Math.abs(
    keypoints[RIGHT_EYE_INNER].x - keypoints[RIGHT_EYE_OUTER].x,
  )
  const rightIrisRatio =
    (rightIrisCenter.x - keypoints[RIGHT_EYE_OUTER].x) / rightEyeWidth

  // 両目の虹彩が中央付近にあればカメラを見ている
  const leftCentered = Math.abs(leftIrisRatio - 0.5)
  const rightCentered = Math.abs(rightIrisRatio - 0.5)
  const avgDeviation = (leftCentered + rightCentered) / 2

  // 偏差が 0.15 以下ならカメラ方向を見ていると判定
  const isLookingAtCamera = avgDeviation < 0.15
  const confidence = Math.max(0, 1 - avgDeviation / 0.3)

  return { isLookingAtCamera, confidence }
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
