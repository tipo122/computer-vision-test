import { useEffect, useRef, useState, useCallback } from 'react'
import * as faceapi from '@vladmandic/face-api'

export interface RegisteredFace {
  name: string
  descriptor: Float32Array
}

export interface RecognitionResult {
  name: string
  distance: number
  box: faceapi.Box
}

const MATCH_THRESHOLD = 0.6

export function useFaceRecognition() {
  const [loading, setLoading] = useState(true)
  const [registeredFaces, setRegisteredFaces] = useState<RegisteredFace[]>([])
  const matcherRef = useRef<faceapi.FaceMatcher | null>(null)

  useEffect(() => {
    async function loadModels() {
      await faceapi.nets.tinyFaceDetector.loadFromUri('/models')
      await faceapi.nets.faceLandmark68Net.loadFromUri('/models')
      await faceapi.nets.faceRecognitionNet.loadFromUri('/models')
      setLoading(false)
    }
    loadModels()
  }, [])

  // マッチャーを登録済み顔で更新
  const updateMatcher = useCallback((faces: RegisteredFace[]) => {
    if (faces.length === 0) {
      matcherRef.current = null
      return
    }
    const labeledDescriptors = faces.map(
      (f) =>
        new faceapi.LabeledFaceDescriptors(f.name, [f.descriptor]),
    )
    matcherRef.current = new faceapi.FaceMatcher(
      labeledDescriptors,
      MATCH_THRESHOLD,
    )
  }, [])

  // 顔を登録
  const registerFace = useCallback(
    async (
      video: HTMLVideoElement,
      name: string,
    ): Promise<boolean> => {
      const detection = await faceapi
        .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions())
        .withFaceLandmarks()
        .withFaceDescriptor()

      if (!detection) return false

      const newFace: RegisteredFace = {
        name,
        descriptor: detection.descriptor,
      }
      const updated = [...registeredFaces, newFace]
      setRegisteredFaces(updated)
      updateMatcher(updated)
      return true
    },
    [registeredFaces, updateMatcher],
  )

  // 登録データをロード
  const loadFaces = useCallback(
    (faces: RegisteredFace[]) => {
      const restored = faces.map((f) => ({
        ...f,
        descriptor: new Float32Array(Object.values(f.descriptor)),
      }))
      setRegisteredFaces(restored)
      updateMatcher(restored)
    },
    [updateMatcher],
  )

  // 顔を認識
  const recognize = useCallback(
    async (video: HTMLVideoElement): Promise<RecognitionResult[]> => {
      if (!matcherRef.current) return []

      const detections = await faceapi
        .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions())
        .withFaceLandmarks()
        .withFaceDescriptors()

      return detections.map((d) => {
        const match = matcherRef.current!.findBestMatch(d.descriptor)
        return {
          name: match.label === 'unknown' ? '不明' : match.label,
          distance: match.distance,
          box: d.detection.box,
        }
      })
    },
    [],
  )

  return {
    loading,
    registerFace,
    recognize,
    registeredFaces,
    loadFaces,
  }
}
