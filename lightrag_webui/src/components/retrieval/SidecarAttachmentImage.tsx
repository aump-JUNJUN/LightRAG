import { useEffect, useState } from 'react'

import type { SidecarAttachment } from '@/api/lightrag'
import { buildSidecarAssetUrl, sidecarAssetAuthHeaders } from '@/lib/sidecarAssets'
import { cn } from '@/lib/utils'

type SidecarAttachmentImageProps = {
  attachment: SidecarAttachment
  className?: string
}

/** Load a sidecar drawing through the API with auth headers, then display it. */
export function SidecarAttachmentImage({ attachment, className }: SidecarAttachmentImageProps) {
  const [src, setSrc] = useState<string | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let objectUrl: string | null = null
    let cancelled = false

    const load = async () => {
      try {
        const response = await fetch(
          buildSidecarAssetUrl(attachment.doc_id, attachment.im_id),
          { headers: sidecarAssetAuthHeaders() }
        )
        if (!response.ok) {
          if (!cancelled) setFailed(true)
          return
        }
        const blob = await response.blob()
        objectUrl = URL.createObjectURL(blob)
        if (!cancelled) {
          setSrc(objectUrl)
          setFailed(false)
        }
      } catch {
        if (!cancelled) setFailed(true)
      }
    }

    setSrc(null)
    setFailed(false)
    void load()

    return () => {
      cancelled = true
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl)
      }
    }
  }, [attachment.doc_id, attachment.im_id])

  if (failed) {
    return (
      <div
        className={cn(
          'flex min-h-24 items-center justify-center rounded-md border border-dashed border-muted-foreground/40 bg-background/50 px-3 text-xs text-muted-foreground',
          className
        )}
      >
        {attachment.title || attachment.im_id}
      </div>
    )
  }

  if (!src) {
    return (
      <div
        className={cn(
          'min-h-24 animate-pulse rounded-md bg-muted/60',
          className
        )}
      />
    )
  }

  return (
    <img
      src={src}
      alt={attachment.title || attachment.im_id}
      className={cn(
        'max-h-96 w-full rounded-md border border-border/60 bg-background object-contain',
        className
      )}
      loading="lazy"
    />
  )
}
