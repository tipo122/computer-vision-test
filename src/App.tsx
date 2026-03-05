import { useState, useCallback, useRef, useEffect } from 'react'
import { invoke } from '@tauri-apps/api/core'
import './App.css'
import { Camera } from './components/Camera'
import { DetectionLog, LogEntry } from './components/DetectionLog'
import { FaceRegistration } from './components/FaceRegistration'
import { useObjectDetection, Detection } from './hooks/useObjectDetection'
import { useGazeDetection, FaceWithGaze } from './hooks/useGazeDetection'
import {
  useFaceRecognition,
  RecognitionResult,
} from './hooks/useFaceRecognition'

function App() {
  const { detect, loading: objectLoading } = useObjectDetection()
  const { detectGaze, loading: gazeLoading } = useGazeDetection()
  const {
    recognize,
    registerFace,
    registeredFaces,
    loadFaces,
    loading: faceLoading,
  } = useFaceRecognition()
  const [detections, setDetections] = useState<Detection[]>([])
  const [faceResults, setFaceResults] = useState<FaceWithGaze[]>([])
  const [recognitions, setRecognitions] = useState<RecognitionResult[]>([])
  const [logEntries, setLogEntries] = useState<LogEntry[]>([])
  const logIdRef = useRef(0)
  const wasPersonPresent = useRef(false)
  const wasLookingRef = useRef(false)
  const lastRecognizedRef = useRef<Set<string>>(new Set())
  const videoRef = useRef<HTMLVideoElement | null>(null)

  // アプリ起動時に登録済み顔データをロード
  useEffect(() => {
    invoke<string>('load_faces').then((data) => {
      const faces = JSON.parse(data)
      if (faces.length > 0) loadFaces(faces)
    })
  }, [loadFaces])

  // 登録時に Rust 側にも保存
  const handleRegister = useCallback(
    async (name: string) => {
      if (!videoRef.current) return false
      const success = await registerFace(videoRef.current, name)
      if (success) {
        setTimeout(async () => {
          const data = JSON.stringify(registeredFaces)
          await invoke('save_faces', { data })
        }, 100)
      }
      return success
    },
    [registerFace, registeredFaces],
  )

  const addLog = useCallback(
    (type: LogEntry['type'], message: string) => {
      setLogEntries((prev) => [
        { id: ++logIdRef.current, timestamp: new Date(), type, message },
        ...prev.slice(0, 99),
      ])
    },
    [],
  )

  const handleFrame = useCallback(
    async (video: HTMLVideoElement) => {
      if (objectLoading || gazeLoading || faceLoading) {
        console.log(`[app] Waiting for models: obj=${objectLoading} gaze=${gazeLoading} face=${faceLoading}`)
        return
      }
      videoRef.current = video

      // COCO-SSD で人物検出
      const persons = await detect(video)
      setDetections(persons)

      // 人物の入室検出
      if (persons.length > 0 && !wasPersonPresent.current) {
        addLog('person_entered', `${persons.length}人を検出しました`)
      }
      wasPersonPresent.current = persons.length > 0

      // face-api.js で顔検出 + ランドマーク + 視線推定（一括）
      const faces = detectGaze(video)
      setFaceResults(faces)

      if (faces.length > 0) {
        const anyLooking = faces.some((f) => f.gaze.isLookingAtCamera)
        if (anyLooking && !wasLookingRef.current) {
          addLog('gaze_detected', 'こちらを見ています')
        }
        wasLookingRef.current = anyLooking
      } else {
        wasLookingRef.current = false
      }

      // 顔認識（登録済み顔がある場合のみ）
      if (persons.length > 0) {
        const results = await recognize(video)
        setRecognitions(results)
        const currentNames = new Set(
          results.filter((r) => r.name !== '不明').map((r) => r.name),
        )
        for (const name of currentNames) {
          if (!lastRecognizedRef.current.has(name)) {
            addLog('person_entered', `${name}さんが入室しました`)
          }
        }
        lastRecognizedRef.current = currentNames
      } else {
        setRecognitions([])
        lastRecognizedRef.current = new Set()
      }
    },
    [detect, detectGaze, recognize, objectLoading, gazeLoading, faceLoading, addLog],
  )

  const loading = objectLoading || gazeLoading || faceLoading

  return (
    <main className="app">
      <h1>カメラ監視</h1>
      {loading && <p className="loading">モデルを読み込み中...</p>}
      <div className="app-layout">
        <Camera
          onFrame={handleFrame}
          detections={detections}
          faceResults={faceResults}
          recognitions={recognitions}
        />
        <div className="side-panel">
          <FaceRegistration
            onRegister={handleRegister}
            registeredFaces={registeredFaces}
            disabled={loading}
          />
          <div className="gaze-debug-panel">
            <h3>視線デバッグ</h3>
            {faceResults.length === 0 ? (
              <p className="debug-empty">顔未検出</p>
            ) : (
              faceResults.map((f, i) => (
                <div key={i} className="gaze-debug-entry">
                  <div className="debug-label">
                    顔 {i + 1}:{' '}
                    <span className={f.gaze.isLookingAtCamera ? 'looking' : 'not-looking'}>
                      {f.gaze.isLookingAtCamera ? 'こちらを見ている' : '見ていない'}
                    </span>
                  </div>
                  <div className="debug-confidence">
                    信頼度: {Math.round(f.gaze.confidence * 100)}%
                    <div className="confidence-bar">
                      <div
                        className="confidence-fill"
                        style={{
                          width: `${f.gaze.confidence * 100}%`,
                          background: f.gaze.isLookingAtCamera ? '#ff4444' : '#44ff44',
                        }}
                      />
                    </div>
                  </div>
                  {f.gaze.debug && (
                    <div className="debug-details">
                      <div>頭 yaw: {f.gaze.debug.headYaw.toFixed(3)}</div>
                      <div>頭 pitch: {f.gaze.debug.headPitch.toFixed(3)}</div>
                      <div>目偏差 X: {f.gaze.debug.irisDeviationX.toFixed(3)}</div>
                      <div>目偏差 Y: {f.gaze.debug.irisDeviationY.toFixed(3)}</div>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
          <div className="gaze-debug-panel">
            <h3>顔認識デバッグ</h3>
            <div className="debug-details">
              <div>登録済み: {registeredFaces.length}人</div>
              <div>検出顔数: {recognitions.length}</div>
            </div>
            {recognitions.map((r, i) => (
              <div key={i} className="gaze-debug-entry">
                <div className="debug-label">
                  {r.name} (距離: {r.distance.toFixed(3)})
                </div>
              </div>
            ))}
          </div>
          <DetectionLog entries={logEntries} />
        </div>
      </div>
      <div className="status-bar">
        <span className={`status-dot ${!loading ? 'active' : ''}`} />
        <span>
          {loading ? '準備中' : `監視中 — 検出: ${detections.length}人`}
        </span>
      </div>
    </main>
  )
}

export default App
