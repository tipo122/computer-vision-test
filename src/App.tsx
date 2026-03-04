import { useState, useCallback, useRef, useEffect } from 'react'
import { invoke } from '@tauri-apps/api/core'
import './App.css'
import { Camera } from './components/Camera'
import { DetectionLog, LogEntry } from './components/DetectionLog'
import { FaceRegistration } from './components/FaceRegistration'
import { useObjectDetection, Detection } from './hooks/useObjectDetection'
import { useGazeDetection, GazeResult } from './hooks/useGazeDetection'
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
  const [gazeResults, setGazeResults] = useState<GazeResult[]>([])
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
        // registeredFaces は次のレンダーで更新されるので少し待つ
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
      if (objectLoading || gazeLoading || faceLoading) return
      videoRef.current = video

      const persons = await detect(video)
      setDetections(persons)

      // 人物の入室検出
      if (persons.length > 0 && !wasPersonPresent.current) {
        addLog('person_entered', `${persons.length}人を検出しました`)
      }
      wasPersonPresent.current = persons.length > 0

      if (persons.length > 0) {
        // 視線検出
        const gaze = await detectGaze(video)
        setGazeResults(gaze)
        const anyLooking = gaze.some((g) => g.isLookingAtCamera)
        if (anyLooking && !wasLookingRef.current) {
          addLog('gaze_detected', 'こちらを見ています')
        }
        wasLookingRef.current = anyLooking

        // 顔認識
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
        setGazeResults([])
        setRecognitions([])
        wasLookingRef.current = false
        lastRecognizedRef.current = new Set()
      }
    },
    [
      detect,
      detectGaze,
      recognize,
      objectLoading,
      gazeLoading,
      faceLoading,
      addLog,
    ],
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
          gazeResults={gazeResults}
          recognitions={recognitions}
        />
        <div className="side-panel">
          <FaceRegistration
            onRegister={handleRegister}
            registeredFaces={registeredFaces}
            disabled={loading}
          />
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
