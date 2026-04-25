import { useState, useCallback, useEffect, useRef } from 'react'
import { invoke } from '@tauri-apps/api/core'

export interface PersonDetection {
  bbox: [number, number, number, number]
  score: number
}

export interface GazeDebug {
  head_yaw: number
  head_pitch: number
  head_roll: number
  iris_offset_x: number
  iris_offset_y: number
  iris_available: boolean
}

export interface GazeResult {
  is_looking_at_camera: boolean
  confidence: number
  debug: GazeDebug
}

export interface FaceWithGaze {
  bbox: [number, number, number, number]
  gaze: GazeResult
}

export interface RecognitionResult {
  name: string
  distance: number
  bbox: [number, number, number, number]
}

export interface FrameResult {
  persons: PersonDetection[]
  faces: FaceWithGaze[]
  recognitions: RecognitionResult[]
}

export interface VisionStatus {
  person_detection: boolean
  face_detection: boolean
  iris_detection: boolean
  face_recognition: boolean
  models_dir: string
}

// Reusable offscreen canvas for frame capture
let offscreenCanvas: HTMLCanvasElement | null = null
let offscreenCtx: CanvasRenderingContext2D | null = null

function captureFrame(video: HTMLVideoElement): string {
  const w = video.videoWidth
  const h = video.videoHeight
  if (!offscreenCanvas) {
    offscreenCanvas = document.createElement('canvas')
  }
  offscreenCanvas.width = w
  offscreenCanvas.height = h
  if (!offscreenCtx || offscreenCanvas.width !== w || offscreenCanvas.height !== h) {
    offscreenCtx = offscreenCanvas.getContext('2d', { willReadFrequently: true })
  }
  offscreenCtx!.drawImage(video, 0, 0, w, h)
  return offscreenCanvas.toDataURL('image/jpeg', 0.8)
}

export function useRustVision() {
  const [loading, setLoading] = useState(true)
  const [status, setStatus] = useState<VisionStatus | null>(null)
  const processingRef = useRef(false)

  useEffect(() => {
    // Check vision pipeline status and load registered faces
    Promise.all([
      invoke<VisionStatus>('vision_status'),
      invoke<number>('load_faces_rust'),
    ])
      .then(([visionStatus, faceCount]) => {
        setStatus(visionStatus)
        console.log('[rust-vision] Status:', visionStatus)
        console.log('[rust-vision] Loaded', faceCount, 'registered faces')
        setLoading(false)
      })
      .catch((e) => {
        console.error('[rust-vision] Init failed:', e)
        setLoading(false)
      })
  }, [])

  const processFrame = useCallback(
    async (video: HTMLVideoElement): Promise<FrameResult | null> => {
      if (loading || processingRef.current || video.readyState < 2) return null

      processingRef.current = true
      try {
        const imageData = captureFrame(video)
        const result = await invoke<FrameResult>('process_frame', { imageData })
        return result
      } catch (e) {
        console.error('[rust-vision] process_frame error:', e)
        return null
      } finally {
        processingRef.current = false
      }
    },
    [loading],
  )

  const registerFace = useCallback(
    async (video: HTMLVideoElement, name: string): Promise<boolean> => {
      try {
        const imageData = captureFrame(video)
        const result = await invoke<boolean>('register_face_rust', {
          imageData,
          name,
        })
        return result
      } catch (e) {
        console.error('[rust-vision] register_face error:', e)
        return false
      }
    },
    [],
  )

  return {
    loading,
    status,
    processFrame,
    registerFace,
  }
}
