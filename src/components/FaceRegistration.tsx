import { useState } from 'react'
import { RegisteredFace } from '../hooks/useFaceRecognition'

interface FaceRegistrationProps {
  onRegister: (name: string) => Promise<boolean>
  registeredFaces: RegisteredFace[]
  disabled: boolean
}

export function FaceRegistration({
  onRegister,
  registeredFaces,
  disabled,
}: FaceRegistrationProps) {
  const [name, setName] = useState('')
  const [status, setStatus] = useState('')

  async function handleRegister(e: React.FormEvent) {
    e.preventDefault()
    if (!name.trim()) return

    setStatus('登録中...')
    const success = await onRegister(name.trim())
    if (success) {
      setStatus(`「${name.trim()}」を登録しました`)
      setName('')
    } else {
      setStatus('顔が検出できませんでした。カメラに顔を向けてください')
    }
    setTimeout(() => setStatus(''), 3000)
  }

  return (
    <div className="face-registration">
      <h3>顔登録</h3>
      <form onSubmit={handleRegister} className="register-form">
        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="名前を入力..."
          disabled={disabled}
        />
        <button type="submit" disabled={disabled || !name.trim()}>
          登録
        </button>
      </form>
      {status && <p className="register-status">{status}</p>}
      {registeredFaces.length > 0 && (
        <div className="registered-list">
          <h4>登録済み ({registeredFaces.length}人)</h4>
          <ul>
            {registeredFaces.map((f, i) => (
              <li key={i}>{f.name}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
