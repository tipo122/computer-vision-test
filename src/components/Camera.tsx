import { useEffect, useRef, useState } from 'react'
import {
  PersonDetection,
  FaceWithGaze,
  RecognitionResult,
} from '../hooks/useRustVision'

// 虹彩位置を小さな目のアイコンで視覚化する
function drawIrisIndicator(
  ctx: CanvasRenderingContext2D,
  ox: number,
  oy: number,
  offsetX: number,
  offsetY: number,
  available: boolean,
) {
  const W = 48
  const H = 32

  // 背景
  ctx.fillStyle = 'rgba(0,0,0,0.7)'
  ctx.fillRect(ox, oy, W, H)

  // 外枠（eye shape）
  ctx.strokeStyle = '#888'
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.ellipse(ox + W / 2, oy + H / 2, W / 2 - 2, H / 2 - 3, 0, 0, Math.PI * 2)
  ctx.stroke()

  if (available) {
    // 虹彩ドット（オフセットをクランプしてアイコン内に収める）
    const clamp = (v: number) => Math.max(-1, Math.min(1, v))
    const dotX = ox + W / 2 + clamp(offsetX) * (W / 2 - 8)
    const dotY = oy + H / 2 + clamp(offsetY) * (H / 2 - 5)

    // 白目
    ctx.fillStyle = 'rgba(255,255,255,0.6)'
    ctx.beginPath()
    ctx.ellipse(ox + W / 2, oy + H / 2, W / 2 - 3, H / 2 - 4, 0, 0, Math.PI * 2)
    ctx.fill()

    // 虹彩
    ctx.fillStyle = '#4466ff'
    ctx.beginPath()
    ctx.arc(dotX, dotY, 5, 0, Math.PI * 2)
    ctx.fill()

    // 瞳孔
    ctx.fillStyle = '#000'
    ctx.beginPath()
    ctx.arc(dotX, dotY, 2.5, 0, Math.PI * 2)
    ctx.fill()
  } else {
    // irisモデル未使用の場合はグレー表示
    ctx.fillStyle = '#555'
    ctx.beginPath()
    ctx.arc(ox + W / 2, oy + H / 2, 5, 0, Math.PI * 2)
    ctx.fill()
  }
}

interface CameraProps {
  onFrame: (video: HTMLVideoElement) => Promise<void>
  detections: PersonDetection[]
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
  const [cameraError, setCameraError] = useState<string | null>(null)

  useEffect(() => {
    const video = videoRef.current
    if (!video) return

    if (!navigator.mediaDevices?.getUserMedia) {
      console.error('Camera API not available (requires secure context)')
      setCameraError('カメラAPIが利用できません。セキュアコンテキスト(HTTPS)が必要です。')
      return
    }

    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } })
      .then((stream) => {
        video.srcObject = stream
      })
      .catch((err) => {
        console.error('Camera access failed:', err)
        setCameraError('カメラへのアクセスに失敗しました: ' + err.message)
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

    // 人物検出ボックス
    detections.forEach((det) => {
      const [x, y, w, h] = det.bbox

      // 顔検出結果とマッチング
      const faceMatch = faceResults.find((f) => {
        const [fx, fy] = f.bbox
        return (
          fx >= x - 50 &&
          fx <= x + w + 50 &&
          fy >= y - 50 &&
          fy <= y + h + 50
        )
      })
      const isLooking = faceMatch?.gaze.is_looking_at_camera

      // 認識結果とマッチング
      const recognition = recognitions.find((r) => {
        const [rx, ry] = r.bbox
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
        const d = g.debug
        const conf = Math.round(g.confidence * 100)
        const debugLines = [
          `gaze: ${conf}% ${g.is_looking_at_camera ? 'LOOKING' : ''}`,
          `yaw:${d.head_yaw.toFixed(2)} pitch:${d.head_pitch.toFixed(2)}`,
          `roll:${d.head_roll.toFixed(2)}`,
          d.iris_available
            ? `iris: x=${d.iris_offset_x.toFixed(2)} y=${d.iris_offset_y.toFixed(2)}`
            : `iris: --`,
        ]
        ctx.font = '11px monospace'
        ctx.fillStyle = 'rgba(0,0,0,0.6)'
        ctx.fillRect(x, y + h + 2, 240, debugLines.length * 14 + 4)
        ctx.fillStyle = '#0f0'
        debugLines.forEach((line, li) => {
          ctx.fillText(line, x + 4, y + h + 14 + li * 14)
        })

        // 虹彩位置インジケーター（目のアイコン）
        drawIrisIndicator(ctx, x + 244, y + h + 2, d.iris_offset_x, d.iris_offset_y, d.iris_available)
      }
    })
  }, [detections, faceResults, recognitions])

  return (
    <div className="camera-container">
      {cameraError && (
        <div style={{ color: '#ff4444', padding: '20px', textAlign: 'center' }}>
          <p>{cameraError}</p>
        </div>
      )}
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
