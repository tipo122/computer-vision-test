import { useEffect, useRef, useState, useCallback } from 'react'
import * as cocoSsd from '@tensorflow-models/coco-ssd'
import '@tensorflow/tfjs'

export interface Detection {
  class: string
  score: number
  bbox: [number, number, number, number]
}

export function useObjectDetection() {
  const modelRef = useRef<cocoSsd.ObjectDetection | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    console.log('[object-detection] Loading COCO-SSD ...')
    cocoSsd
      .load({ base: 'lite_mobilenet_v2' })
      .then((model) => {
        modelRef.current = model
        setLoading(false)
        console.log('[object-detection] COCO-SSD loaded')
      })
      .catch((e) => console.error('[object-detection] Load failed:', e))
  }, [])

  const detect = useCallback(
    async (video: HTMLVideoElement): Promise<Detection[]> => {
      if (!modelRef.current || video.readyState < 2) return []
      const predictions = await modelRef.current.detect(video)
      return predictions
        .filter((p) => p.class === 'person' && p.score > 0.5)
        .map((p) => ({
          class: p.class,
          score: p.score,
          bbox: p.bbox as [number, number, number, number],
        }))
    },
    [],
  )

  return { detect, loading }
}
