import { convertFileSrc, invoke } from '@tauri-apps/api/core'
import { Play } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { m } from '~/paraglide/messages.js'
import { Button } from '~/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '~/components/ui/dialog'
import { formatTimestamp } from '~/lib/transcript'

/** Seconds of the recording to keep. */
export interface TrimRange {
	start: number
	end: number
}

const BINS = 400
/** The kept part never gets shorter than this, so the two marks cannot cross. */
const MIN_KEEP = 1
/** How much of the kept part "listen" plays before the end mark. */
const END_PREVIEW = 5

const clock = (seconds: number) => formatTimestamp(Math.max(0, seconds) * 100, false, '', false)

/**
 * Shown when a recording stops: play it, set where the kept part starts and ends, then cut — for
 * what a capture catches before a call starts or after it ends. Closing it keeps everything.
 */
export function TrimRecordingDialog({ path, onDone }: { path: string; onDone: (range: TrimRange | null) => void }) {
	const audioRef = useRef<HTMLAudioElement>(null)
	// Set by the end mark's "listen", so playback stops where the kept part will end.
	const stopAtRef = useRef<number | null>(null)
	const [duration, setDuration] = useState(0)
	const [range, setRange] = useState<TrimRange>({ start: 0, end: 0 })
	const [time, setTime] = useState(0)
	const [peaks, setPeaks] = useState<number[]>([])

	useEffect(() => {
		invoke<number[]>('wav_peaks', { path, bins: BINS }).then(setPeaks, (error) => console.warn('no waveform for the trim preview:', error))
	}, [path])

	const ready = duration > 0
	const trimmed = ready && (range.start > 0.05 || range.end < duration - 0.05)

	function playFrom(seconds: number, stopAt: number | null = null) {
		const audio = audioRef.current
		if (!audio) return
		audio.currentTime = Math.min(Math.max(0, seconds), duration)
		stopAtRef.current = stopAt
		void audio.play()
	}

	function finish(result: TrimRange | null) {
		// Windows keeps the file locked while the player holds it, and the cut rewrites it.
		const audio = audioRef.current
		if (audio) {
			audio.pause()
			audio.removeAttribute('src')
			audio.load()
		}
		onDone(result)
	}

	function onWaveClick(event: React.MouseEvent<HTMLDivElement>) {
		if (!ready) return
		const box = event.currentTarget.getBoundingClientRect()
		playFrom(((event.clientX - box.left) / box.width) * duration)
	}

	const at = (seconds: number) => (ready ? (seconds / duration) * 100 : 0)

	return (
		<Dialog open onOpenChange={(open) => !open && finish(null)}>
			<DialogContent className="max-w-2xl rounded-2xl border-border/60 bg-card/95 p-6 shadow-xl">
				<DialogHeader>
					<DialogTitle className="text-lg font-semibold">{m.trimRecordingTitle()}</DialogTitle>
					<DialogDescription>{m.trimRecordingInfo()}</DialogDescription>
				</DialogHeader>
				<div className="space-y-4 pt-2">
					<div className="relative h-20 cursor-pointer overflow-hidden rounded-lg bg-muted/50" onClick={onWaveClick}>
						{peaks.length > 0 && (
							<svg viewBox={`0 0 ${peaks.length} 100`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full text-foreground/60">
								{peaks.map((peak, i) => {
									const height = Math.max(1, peak * 96)
									return <rect key={i} x={i} y={50 - height / 2} width={0.7} height={height} fill="currentColor" />
								})}
							</svg>
						)}
						{/* The parts that will be cut are dimmed. */}
						<div className="absolute inset-y-0 start-0 bg-background/75" style={{ width: `${at(range.start)}%` }} />
						<div className="absolute inset-y-0 end-0 bg-background/75" style={{ width: `${100 - at(range.end)}%` }} />
						<div className="absolute inset-y-0 w-0.5 bg-primary" style={{ left: `${at(range.start)}%` }} />
						<div className="absolute inset-y-0 w-0.5 -translate-x-full bg-primary" style={{ left: `${at(range.end)}%` }} />
						<div className="pointer-events-none absolute inset-y-0 w-px bg-foreground" style={{ left: `${at(time)}%` }} />
					</div>

					<audio
						ref={audioRef}
						controls
						preload="metadata"
						src={convertFileSrc(path)}
						className="w-full"
						onLoadedMetadata={(event) => {
							const length = event.currentTarget.duration
							if (!Number.isFinite(length) || length <= 0) return
							setDuration(length)
							setRange({ start: 0, end: length })
						}}
						onTimeUpdate={(event) => {
							const audio = event.currentTarget
							setTime(audio.currentTime)
							if (stopAtRef.current !== null && audio.currentTime >= stopAtRef.current) {
								stopAtRef.current = null
								audio.pause()
							}
						}}
						onPause={() => (stopAtRef.current = null)}
					/>

					<TrimMark
						label={m.trimStart()}
						value={range.start}
						duration={duration}
						onChange={(start) => setRange((current) => ({ ...current, start: Math.min(start, current.end - MIN_KEEP) }))}
						onHere={() => setRange((current) => ({ ...current, start: Math.min(time, current.end - MIN_KEEP) }))}
						onListen={() => playFrom(range.start)}
					/>
					<TrimMark
						label={m.trimEnd()}
						value={range.end}
						duration={duration}
						onChange={(end) => setRange((current) => ({ ...current, end: Math.max(end, current.start + MIN_KEEP) }))}
						onHere={() => setRange((current) => ({ ...current, end: Math.max(time, current.start + MIN_KEEP) }))}
						onListen={() => playFrom(Math.max(range.start, range.end - END_PREVIEW), range.end)}
					/>

					{ready && <p className="text-sm text-muted-foreground">{m.trimKeeps({ kept: clock(range.end - range.start), total: clock(duration) })}</p>}

					<div className="flex gap-2">
						<Button variant="outline" className="flex-1" onClick={() => finish(null)}>
							{m.trimKeepAll()}
						</Button>
						<Button className="flex-1" disabled={!trimmed} onClick={() => finish(range)}>
							{m.trimCut()}
						</Button>
					</div>
				</div>
			</DialogContent>
		</Dialog>
	)
}

function TrimMark({
	label,
	value,
	duration,
	onChange,
	onHere,
	onListen,
}: {
	label: string
	value: number
	duration: number
	onChange: (seconds: number) => void
	onHere: () => void
	onListen: () => void
}) {
	return (
		<div className="flex items-center gap-3">
			<span className="w-12 shrink-0 text-sm font-medium">{label}</span>
			<input
				type="range"
				aria-label={label}
				min={0}
				max={duration || 1}
				step={0.1}
				value={value}
				disabled={!duration}
				onChange={(event) => onChange(Number(event.target.value))}
				className="min-w-0 flex-1 accent-primary"
			/>
			<span className="w-16 shrink-0 text-end font-mono text-xs tabular-nums text-muted-foreground">{clock(value)}</span>
			<Button variant="outline" size="sm" disabled={!duration} onClick={onHere} title={m.trimHereInfo()}>
				{m.trimHere()}
			</Button>
			<Button variant="ghost" size="sm" disabled={!duration} onClick={onListen} aria-label={m.trimListen()} title={m.trimListen()}>
				<Play className="h-3.5 w-3.5 fill-current" />
			</Button>
		</div>
	)
}
