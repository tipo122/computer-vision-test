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
      try {
        console.log('[face-recognition] Loading models from /models ...')
        await faceapi.nets.tinyFaceDetector.loadFromUri('/models')
        console.log('[face-recognition] tinyFaceDetector loaded')
        await faceapi.nets.faceLandmark68Net.loadFromUri('/models')
        console.log('[face-recognition] faceLandmark68Net loaded')
        await faceapi.nets.faceRecognitionNet.loadFromUri('/models')
        console.log('[face-recognition] faceRecognitionNet loaded')
        setLoading(false)
      } catch (e) {
        console.error('[face-recognition] Model load failed:', e)
      }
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
      const options = new faceapi.TinyFaceDetectorOptions({
        inputSize: 320,
        scoreThreshold: 0.3,
      })
      const detection = await faceapi
        .detectSingleFace(video, options)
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

      const options = new faceapi.TinyFaceDetectorOptions({
        inputSize: 320,
        scoreThreshold: 0.3,
      })

      const detections = await faceapi
        .detectAllFaces(video, options)
        .withFaceLandmarks()
        .withFaceDescriptors()

      console.log(`[face-recognition] detectAllFaces: ${detections.length} faces found`)

      return detections.map((d) => {
        const match = matcherRef.current!.findBestMatch(d.descriptor)
        console.log(`[face-recognition] match: ${match.label} (distance: ${match.distance.toFixed(3)})`)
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
