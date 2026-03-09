import { useState } from 'react'

interface FaceRegistrationProps {
  onRegister: (name: string) => Promise<boolean>
  registeredCount: number
  disabled: boolean
}

export function FaceRegistration({
  onRegister,
  registeredCount,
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
      {registeredCount > 0 && (
        <div className="registered-list">
          <h4>登録済み ({registeredCount}人)</h4>
        </div>
      )}
    </div>
  )
}
