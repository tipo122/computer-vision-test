export interface LogEntry {
  id: number
  timestamp: Date
  type: 'person_entered' | 'gaze_detected'
  message: string
}

interface DetectionLogProps {
  entries: LogEntry[]
}

function formatTime(date: Date): string {
  return date.toLocaleTimeString('ja-JP', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

export function DetectionLog({ entries }: DetectionLogProps) {
  return (
    <div className="detection-log">
      <h2>検出ログ</h2>
      {entries.length === 0 ? (
        <p className="log-empty">検出待機中...</p>
      ) : (
        <ul className="log-list">
          {entries.map((entry) => (
            <li
              key={entry.id}
              className={`log-entry ${entry.type === 'gaze_detected' ? 'log-gaze' : 'log-person'}`}
            >
              <span className="log-time">{formatTime(entry.timestamp)}</span>
              <span className="log-icon">
                {entry.type === 'gaze_detected' ? '👁' : '🚶'}
              </span>
              <span className="log-message">{entry.message}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
