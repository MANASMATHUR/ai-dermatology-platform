'use client'

import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { Upload, X, Image as ImageIcon, Camera } from 'lucide-react'
import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

interface Props {
  onFileSelect: (file: File) => void
  onCameraClick: () => void
  className?: string
}

export function UploadDropzone({ onFileSelect, onCameraClick, className }: Props) {
  const [preview, setPreview] = useState<string | null>(null)

  const onDrop = useCallback((acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      const file = acceptedFiles[0]
      onFileSelect(file)
      setPreview(URL.createObjectURL(file))
    }
  }, [onFileSelect])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': [] },
    multiple: false,
  })

  return (
    <div className={cn("space-y-4", className)}>
      {!preview ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div
            {...getRootProps()}
            className={cn(
              "upload-zone flex flex-col items-center justify-center min-h-[240px] transition-all",
              isDragActive && "drag-over"
            )}
          >
            <input {...getInputProps()} />
            <div className="w-12 h-12 rounded-full bg-brand-500/10 flex items-center justify-center mb-4">
              <Upload className="text-brand-400" size={24} />
            </div>
            <p className="text-sm font-600 text-white">Upload Skin Photo</p>
            <p className="text-xs mt-1" style={{ color: '#6b5a8a' }}>Drag & drop or click to browse</p>
          </div>

          <div
            onClick={onCameraClick}
            className="upload-zone flex flex-col items-center justify-center min-h-[240px] hover:border-glow-400/50 hover:bg-glow-500/5 transition-all"
          >
            <div className="w-12 h-12 rounded-full bg-glow-500/10 flex items-center justify-center mb-4">
              <Camera className="text-glow-400" size={24} />
            </div>
            <p className="text-sm font-600 text-white">Use Camera</p>
            <p className="text-xs mt-1" style={{ color: '#6b5a8a' }}>Capture a live photo</p>
          </div>
        </div>
      ) : (
        <div className="relative rounded-2xl overflow-hidden border border-surface-border">
          <img src={preview} alt="Preview" className="w-full h-auto max-h-[400px] object-contain bg-black/20" />
          <button
            onClick={() => setPreview(null)}
            className="absolute top-4 right-4 p-2 rounded-full glass hover:bg-red-500/20 transition-colors"
          >
            <X size={16} className="text-white" />
          </button>
          <div className="absolute bottom-0 inset-x-0 p-4 glass-light flex items-center justify-between">
            <div className="flex items-center gap-2">
               <ImageIcon size={16} className="text-brand-400" />
               <span className="text-xs font-500 text-white">Image ready for analysis</span>
            </div>
            <button
               onClick={() => setPreview(null)}
               className="text-xs font-600 text-brand-400 hover:underline"
            >
              Change photo
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
