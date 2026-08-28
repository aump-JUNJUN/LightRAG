import { useTranslation } from 'react-i18next'

import type { SidecarAttachment } from '@/api/lightrag'

import { SidecarAttachmentImage } from './SidecarAttachmentImage'

type MessageAttachmentsProps = {
  attachments: SidecarAttachment[]
}

export function MessageAttachments({ attachments }: MessageAttachmentsProps) {
  const { t } = useTranslation()

  if (!attachments.length) {
    return null
  }

  return (
    <div className="mt-4 border-t border-border/60 pt-3">
      <div className="mb-2 text-xs font-medium text-muted-foreground">
        {t('retrievePanel.chatMessage.relatedFigures', 'Related figures')}
      </div>
      <div className="flex flex-col gap-4">
        {attachments.map((attachment) => (
          <figure key={attachment.im_id} className="space-y-2">
            <SidecarAttachmentImage attachment={attachment} />
            {(attachment.title || attachment.heading) && (
              <figcaption className="space-y-0.5 text-sm text-foreground/90">
                {attachment.title && (
                  <div className="font-medium">{attachment.title}</div>
                )}
                {attachment.heading && (
                  <div className="text-xs text-muted-foreground">{attachment.heading}</div>
                )}
              </figcaption>
            )}
          </figure>
        ))}
      </div>
    </div>
  )
}
