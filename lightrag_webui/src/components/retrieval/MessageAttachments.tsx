import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ChevronDownIcon } from 'lucide-react'

import type { SidecarAttachment } from '@/api/lightrag'

import { SidecarAttachmentImage } from './SidecarAttachmentImage'

const DEFAULT_VISIBLE_FIGURES = 2

type MessageAttachmentsProps = {
  attachments: SidecarAttachment[]
}

function AttachmentFigure({ attachment }: { attachment: SidecarAttachment }) {
  return (
    <figure className="space-y-2">
      <SidecarAttachmentImage attachment={attachment} />
      <figcaption className="text-sm text-foreground/90">
        {attachment.title
          ? `${attachment.im_id} | ${attachment.title}`
          : attachment.im_id}
      </figcaption>
    </figure>
  )
}

export function MessageAttachments({ attachments }: MessageAttachmentsProps) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)

  if (!attachments.length) {
    return null
  }

  const hasMore = attachments.length > DEFAULT_VISIBLE_FIGURES
  const visible = expanded
    ? attachments
    : attachments.slice(0, DEFAULT_VISIBLE_FIGURES)
  const hiddenCount = attachments.length - DEFAULT_VISIBLE_FIGURES

  return (
    <div className="mt-4 border-t border-border/60 pt-3">
      <div className="mb-2 text-xs font-medium text-muted-foreground">
        {t('retrievePanel.chatMessage.relatedFigures', 'Related figures')}
      </div>
      <div className="flex flex-col gap-4">
        {visible.map((attachment) => (
          <AttachmentFigure key={attachment.im_id} attachment={attachment} />
        ))}
      </div>
      {hasMore && (
        <button
          type="button"
          className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
          onClick={() => setExpanded((v) => !v)}
        >
          <ChevronDownIcon
            className={`size-3.5 shrink-0 transition-transform ${expanded ? 'rotate-180' : ''}`}
          />
          {expanded
            ? t(
                'retrievePanel.chatMessage.showFewerFigures',
                'Show fewer figures'
              )
            : t(
                'retrievePanel.chatMessage.showMoreFigures',
                'Show {{count}} more figures',
                { count: hiddenCount }
              )}
        </button>
      )}
    </div>
  )
}
