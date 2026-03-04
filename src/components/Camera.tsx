import { useEffect, useRef } from 'react'
import { Detection } from '../hooks/useObjectDetection'
import { FaceWithGaze } from '../hooks/useGazeDetection'
import { RecognitionResult } from '../hooks/useFaceRecognition'

interface CameraProps {
  onFrame: (video: HTMLVideoElement) => Promise<void>
  detections: Detection[]
  faceResults: FaceWithGaze[]
  recognitions: RecognitionResult[]
  interval?: number
}

export function Camera({
  onFrame,
  detections,
  faceResults,
  recognitions,
  interval = 500,
}: CameraProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const animFrameRef = useRef<number>(0)
  const lastDetectTime = useRef<number>(0)

  useEffect(() => {
    const video = videoRef.current
    if (!video) return

    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } })
      .then((stream) => {
        video.srcObject = stream
      })

    return () => {
      const stream = video.srcObject as MediaStream | null
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [])

  const onFrameRef = useRef(onFrame)
  useEffect(() => {
    onFrameRef.current = onFrame
  }, [onFrame])

  useEffect(() => {
    function loop() {
      const now = performance.now()
      if (now - lastDetectTime.current >= interval && videoRef.current) {
        lastDetectTime.current = now
        onFrameRef.current(videoRef.current)
      }
      animFrameRef.current = requestAnimationFrame(loop)
    }
    animFrameRef.current = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(animFrameRef.current)
  }, [interval])

  // バウンディングボックスの描画
  useEffect(() => {
    const canvas = canvasRef.current
    const video = videoRef.current
    if (!canvas || !video) return

    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.clearRect(0, 0, canvas.width, canvas.height)

    // COCO-SSD の人物検出ボックス
    detections.forEach((det) => {
      const [x, y, w, h] = det.bbox

      // face-api の顔検出結果とマッチング
      const faceMatch = faceResults.find((f) => {
        const fb = f.detection.box
        return (
          fb.x >= x - 50 &&
          fb.x <= x + w + 50 &&
          fb.y >= y - 50 &&
          fb.y <= y + h + 50
        )
      })
      const isLooking = faceMatch?.gaze.isLookingAtCamera

      // 認識結果とマッチング
      const recognition = recognitions.find((r) => {
        const rx = r.box.x
        const ry = r.box.y
        return (
          rx >= x - 50 && rx <= x + w + 50 && ry >= y - 50 && ry <= y + h + 50
        )
      })
      const personName = recognition?.name

      const color =
        personName && personName !== '不明'
          ? '#4488ff'
          : isLooking
            ? '#ff4444'
            : '#44ff44'

      ctx.strokeStyle = color
      ctx.lineWidth = 3
      ctx.strokeRect(x, y, w, h)

      let label = `人物 (${Math.round(det.score * 100)}%)`
      if (personName && personName !== '不明') {
        label = `${personName} (${Math.round(det.score * 100)}%)`
      }
      if (isLooking) {
        label += ' - こちらを見ている'
      }

      ctx.fillStyle = color
      ctx.font = '14px sans-serif'
      const textWidth = ctx.measureText(label).width
      ctx.fillRect(x, y - 20, textWidth + 8, 20)
      ctx.fillStyle = '#000'
      ctx.fillText(label, x + 4, y - 5)

      // デバッグ情報
      if (faceMatch?.gaze.debug) {
        const g = faceMatch.gaze
        const d = g.debug!
        const conf = Math.round(g.confidence * 100)
        const debugLines = [
          `gaze: ${conf}% ${g.isLookingAtCamera ? 'LOOKING' : ''}`,
          `yaw:${d.headYaw.toFixed(2)} pitch:${d.headPitch.toFixed(2)}`,
          `eye dx:${d.irisDeviationX.toFixed(2)} dy:${d.irisDeviationY.toFixed(2)}`,
        ]
        ctx.font = '11px monospace'
        ctx.fillStyle = 'rgba(0,0,0,0.6)'
        ctx.fillRect(x, y + h + 2, 240, debugLines.length * 14 + 4)
        ctx.fillStyle = '#0f0'
        debugLines.forEach((line, li) => {
          ctx.fillText(line, x + 4, y + h + 14 + li * 14)
        })
      }
    })
  }, [detections, faceResults, recognitions])

  return (
    <div className="camera-container">
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        onLoadedData={() => {
          const canvas = canvasRef.current
          const video = videoRef.current
          if (canvas && video) {
            canvas.width = video.videoWidth
            canvas.height = video.videoHeight
          }
        }}
      />
      <canvas ref={canvasRef} className="camera-overlay" />
    </div>
  )
}
