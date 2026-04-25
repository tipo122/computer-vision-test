import { useState, useCallback, useRef } from 'react'
import './App.css'
import { Camera } from './components/Camera'
import { DetectionLog, LogEntry } from './components/DetectionLog'
import { FaceRegistration } from './components/FaceRegistration'
import {
  useRustVision,
  PersonDetection,
  FaceWithGaze,
  RecognitionResult,
} from './hooks/useRustVision'

function App() {
  const { loading, status, processFrame, registerFace } = useRustVision()
  const [detections, setDetections] = useState<PersonDetection[]>([])
  const [faceResults, setFaceResults] = useState<FaceWithGaze[]>([])
  const [recognitions, setRecognitions] = useState<RecognitionResult[]>([])
  const [logEntries, setLogEntries] = useState<LogEntry[]>([])
  const [registeredCount, setRegisteredCount] = useState(0)
  const logIdRef = useRef(0)
  const wasPersonPresent = useRef(false)
  const wasLookingRef = useRef(false)
  const lastRecognizedRef = useRef<Set<string>>(new Set())
  const videoRef = useRef<HTMLVideoElement | null>(null)

  const addLog = useCallback(
    (type: LogEntry['type'], message: string) => {
      setLogEntries((prev) => [
        { id: ++logIdRef.current, timestamp: new Date(), type, message },
        ...prev.slice(0, 99),
      ])
    },
    [],
  )

  const handleRegister = useCallback(
    async (name: string) => {
      if (!videoRef.current) return false
      const success = await registerFace(videoRef.current, name)
      if (success) {
        setRegisteredCount((c) => c + 1)
      }
      return success
    },
    [registerFace],
  )

  const handleFrame = useCallback(
    async (video: HTMLVideoElement) => {
      if (loading) return
      videoRef.current = video

      const result = await processFrame(video)
      if (!result) return

      setDetections(result.persons)
      setFaceResults(result.faces)
      setRecognitions(result.recognitions)

      // 人物の入室検出
      if (result.persons.length > 0 && !wasPersonPresent.current) {
        addLog('person_entered', `${result.persons.length}人を検出しました`)
      }
      wasPersonPresent.current = result.persons.length > 0

      // 視線検出
      if (result.faces.length > 0) {
        const anyLooking = result.faces.some((f) => f.gaze.is_looking_at_camera)
        if (anyLooking && !wasLookingRef.current) {
          addLog('gaze_detected', 'こちらを見ています')
        }
        wasLookingRef.current = anyLooking
      } else {
        wasLookingRef.current = false
      }

      // 顔認識
      if (result.recognitions.length > 0) {
        const currentNames = new Set(
          result.recognitions
            .filter((r) => r.name !== '不明')
            .map((r) => r.name),
        )
        for (const name of currentNames) {
          if (!lastRecognizedRef.current.has(name)) {
            addLog('person_entered', `${name}さんが入室しました`)
          }
        }
        lastRecognizedRef.current = currentNames
      } else {
        lastRecognizedRef.current = new Set()
      }
    },
    [processFrame, loading, addLog],
  )

  const modelsLoaded = status
    ? [
        status.person_detection && '人物検出',
        status.face_detection && '顔検出',
        status.face_recognition && '顔認識',
      ].filter(Boolean)
    : []

  return (
    <main className="app">
      <h1>カメラ監視 (Rust)</h1>
      {loading && <p className="loading">モデルを読み込み中...</p>}
      {status && modelsLoaded.length === 0 && !loading && (
        <p className="loading">
          ONNXモデルが見つかりません。
          <br />
          <code>scripts/download_models.sh</code> を実行してモデルをダウンロードしてください。
          <br />
          <small>モデルディレクトリ: {status.models_dir}</small>
        </p>
      )}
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
            registeredCount={registeredCount}
            disabled={loading || !status?.face_recognition}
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
                    <span
                      className={
                        f.gaze.is_looking_at_camera ? 'looking' : 'not-looking'
                      }
                    >
                      {f.gaze.is_looking_at_camera
                        ? 'こちらを見ている'
                        : '見ていない'}
                    </span>
                  </div>
                  <div className="debug-confidence">
                    信頼度: {Math.round(f.gaze.confidence * 100)}%
                    <div className="confidence-bar">
                      <div
                        className="confidence-fill"
                        style={{
                          width: `${f.gaze.confidence * 100}%`,
                          background: f.gaze.is_looking_at_camera
                            ? '#ff4444'
                            : '#44ff44',
                        }}
                      />
                    </div>
                  </div>
                  <div className="debug-details">
                    <div>頭 yaw: {f.gaze.debug.head_yaw.toFixed(3)}</div>
                    <div>頭 pitch: {f.gaze.debug.head_pitch.toFixed(3)}</div>
                    <div>頭 roll: {f.gaze.debug.head_roll.toFixed(3)}</div>
                    {f.gaze.debug.iris_available ? (
                      <>
                        <div>虹彩 X: {f.gaze.debug.iris_offset_x.toFixed(3)}</div>
                        <div>虹彩 Y: {f.gaze.debug.iris_offset_y.toFixed(3)}</div>
                      </>
                    ) : (
                      <div style={{ color: '#888' }}>虹彩: --</div>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
          <div className="gaze-debug-panel">
            <h3>顔認識デバッグ</h3>
            <div className="debug-details">
              <div>登録済み: {registeredCount}人</div>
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
          {status && (
            <div className="gaze-debug-panel">
              <h3>モデル状態</h3>
              <div className="debug-details">
                <div>
                  人物検出 (YOLOv8): {status.person_detection ? '✓' : '✗'}
                </div>
                <div>
                  顔検出 (SCRFD): {status.face_detection ? '✓' : '✗'}
                </div>
                <div>
                  虹彩 (MediaPipe): {status.iris_detection ? '✓' : '✗'}
                </div>
                <div>
                  顔認識 (ArcFace): {status.face_recognition ? '✓' : '✗'}
                </div>
              </div>
            </div>
          )}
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
