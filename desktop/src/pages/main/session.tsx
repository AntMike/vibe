import { invoke } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'
import { webviewWindow } from '@tauri-apps/api'
import * as dialog from '@tauri-apps/plugin-dialog'
import * as fs from '@tauri-apps/plugin-fs'
import { dirname, join } from '@tauri-apps/api/path'
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { toast } from 'sonner'
import { m } from '~/paraglide/messages.js'
import * as config from '~/lib/config'
import { CONFIG_KEYS } from '~/lib/config-keys'
import { readConfig } from '~/lib/config-store'
import { pathToNamedPath } from '~/lib/fs'
import { cleanupPartialDownloads, listInstalledModels, type InstalledModel } from '~/lib/model'
import { trimTurns, type CallSpeakerTurn } from '~/lib/call-speakers'
import { autoProjectName } from '~/lib/project-name'
import { notifyTranscriptsChanged, saveTranscript, TRANSCRIPT_VERSION, type TranscriptRecord } from '~/lib/transcripts-store'
import type { NamedPath, ProjectSource } from '~/lib/types'
import { useConfirmExit } from '~/lib/use-confirm-exit'
import { hotkeyRecordingActive } from '~/providers/hotkey'
import { useRecordingShortcut } from '~/providers/recording-shortcut'
import { ErrorModalContext } from '~/providers/error-modal'
import { usePreferenceProvider, type Preference } from '~/providers/preference'
import { useAudioDownload } from '~/pages/home/hooks/use-audio-download'
import { useRecording } from '~/pages/home/hooks/use-recording'
import { useDropTarget } from './hooks/use-drop-target'
import { useSummaries, type Summaries } from './hooks/use-summaries'
import { useSlackHuddle, type SlackHuddle } from './hooks/use-slack-huddle'
import { useTranscribeQueue, type TranscribeQueue } from './hooks/use-transcribe-queue'
import { TrimRecordingDialog, type TrimRange } from './components/trim-recording-dialog'

export type SessionMode = 'idle' | 'working' | 'done'
export type IdlePanel = 'none' | 'record' | 'link'

type Recording = ReturnType<typeof useRecording>
type AudioDownload = ReturnType<typeof useAudioDownload>

export interface Session {
	mode: SessionMode
	queue: TranscribeQueue
	/** AI summaries of finished transcripts (settings → Summarize). */
	summaries: Summaries
	/** Sending a recorded Slack huddle to its thread. */
	slack: SlackHuddle
	preference: Preference
	dragging: boolean
	panel: IdlePanel
	setPanel: (panel: IdlePanel) => void
	recording: Recording
	recordElapsed: number
	/** The live recorder is on screen over a session that is not idle. */
	recorderInFront: boolean
	/** Bring the live recorder up without dropping the session behind it. */
	showRecorder: () => void
	/** Back to the session, on the file being transcribed. */
	showTranscription: () => void
	link: AudioDownload
	collectingFolder: boolean
	browse: () => Promise<void>
	startNew: () => void
}

const SessionContext = createContext<Session | null>(null)

export function useSession() {
	const session = useContext(SessionContext)
	if (!session) throw new Error('useSession must be used inside <SessionProvider>')
	return session
}

const mediaExtensions = [...config.audioExtensions, ...config.videoExtensions]

/** What Rust sends when a recording stops; `speakers` is who the call app showed talking. */
interface RecordFinish {
	path: string
	name: string
	warning?: string
	speakers?: CallSpeakerTurn[]
	/** `slack` or `teams` when only that app's sound was recorded. */
	callApp?: string | null
	/** Unix seconds the recording started. */
	startedAt?: number
	/** The channel or DM Slack's huddle bar named during the call. */
	callChannel?: string | null
	/** The separate mic and call FLAC tracks kept beside the mix, when the recording made them. */
	tracks?: { mic?: string | null; call?: string | null }
}

export function SessionProvider({ children }: { children: ReactNode }) {
	const navigate = useNavigate()
	const preference = usePreferenceProvider()
	const recordingShortcut = useRecordingShortcut()
	const { setState: setErrorModal } = useContext(ErrorModalContext)
	const queue = useTranscribeQueue()
	const summaries = useSummaries(queue)
	const slackHuddle = useSlackHuddle(queue, summaries)
	const [panel, setPanel] = useState<IdlePanel>('none')
	const [collectingFolder, setCollectingFolder] = useState(false)
	const [recordElapsed, setRecordElapsed] = useState(0)
	const [recorderOpen, setRecorderOpen] = useState(false)
	// A stopped recording waits here until the user trims it or keeps it whole.
	const [trimAsk, setTrimAsk] = useState<{ path: string; resolve: (range: TrimRange | null) => void } | null>(null)

	const enqueueRef = useRef(queue.enqueue)
	useEffect(() => {
		enqueueRef.current = queue.enqueue
	}, [queue.enqueue])
	const recordingCompletionRef = useRef({
		hydrate: queue.hydrate,
		transcribeJob: queue.transcribeJob,
		trackSlackHuddle: slackHuddle.track,
		preference,
	})
	useEffect(() => {
		recordingCompletionRef.current = { hydrate: queue.hydrate, transcribeJob: queue.transcribeJob, trackSlackHuddle: slackHuddle.track, preference }
	}, [preference, queue.hydrate, queue.transcribeJob, slackHuddle.track])

	const enqueuePaths = useCallback(
		async (paths: string[], source: ProjectSource) => {
			const files: NamedPath[] = []
			for (const item of paths) {
				// A picked or dropped path may be a folder — detect and expand to its media files.
				const isMediaFile = mediaExtensions.some((ext) => item.toLowerCase().endsWith(`.${ext.toLowerCase()}`))
				if (isMediaFile) {
					files.push({ ...(await pathToNamedPath(item)), source })
					continue
				}
				setCollectingFolder(true)
				try {
					const expanded = await invoke<string[]>('glob_files', {
						folder: item,
						patterns: mediaExtensions,
						recursive: preference.advancedTranscribeOptions.includeSubFolders,
					})
					for (const path of expanded) files.push({ ...(await pathToNamedPath(path)), source })
				} catch {
					files.push({ ...(await pathToNamedPath(item)), source })
				} finally {
					setCollectingFolder(false)
				}
			}
			if (files.length) enqueueRef.current(files)
		},
		[preference.advancedTranscribeOptions.includeSubFolders],
	)

	const dragging = useDropTarget(
		useCallback(
			(paths: string[]) => {
				setPanel('none')
				void enqueuePaths(paths, 'file')
			},
			[enqueuePaths],
		),
	)

	/** Downloaded files remain explicitly URL-sourced after they land on disk. */
	const transcribeDownloads = useCallback(
		async (paths: string[]) => {
			await enqueuePaths(paths, 'url')
		},
		[enqueuePaths],
	)

	const manualRecording = useRecording(() => setPanel('record'))
	const recording = useMemo(
		() => ({ ...manualRecording, isRecording: manualRecording.isRecording || recordingShortcut.isShortcutRecording }),
		[manualRecording, recordingShortcut.isShortcutRecording],
	)
	const link = useAudioDownload(transcribeDownloads)
	const recorderInFront = recorderOpen && recording.isRecording && panel === 'record'

	// Opening another project, or the recording ending, hands the screen back to the session.
	useEffect(() => setRecorderOpen(false), [queue.selectedId, recording.isRecording])

	const showRecorder = useCallback(() => {
		setPanel('record')
		setRecorderOpen(true)
	}, [])

	const showTranscription = useCallback(() => {
		setRecorderOpen(false)
		if (queue.activeId) queue.selectJob(queue.activeId)
	}, [queue])

	useEffect(() => {
		recordingShortcut.setNormalRecordingActive(recording.isRecording)
		return () => recordingShortcut.setNormalRecordingActive(false)
	}, [recording.isRecording, recordingShortcut.setNormalRecordingActive])

	// A recording started from the prompt, a notification or the shortcut is only visible on the
	// idle screen, so leave a finished transcript for it. A running transcription keeps the screen:
	// reset would cancel it, and the recording joins the session when it ends.
	useEffect(() => {
		if (!recordingShortcut.isShortcutRecording) return
		if (!queue.running) queue.reset()
		setPanel('record')
	}, [recordingShortcut.isShortcutRecording])

	useEffect(() => {
		if (!recording.isRecording) {
			setRecordElapsed(0)
			return
		}
		setRecordElapsed(0)
		const startedAt = Date.now()
		const timer = window.setInterval(() => setRecordElapsed(Math.floor((Date.now() - startedAt) / 1000)), 500)
		return () => window.clearInterval(timer)
	}, [recording.isRecording])

	// A recording becomes a durable project first. Transcription is an optional second step which
	// updates that same project, so a failed/disabled transcription never costs the user the audio.
	useEffect(() => {
		const unlisten: Promise<UnlistenFn> = listen<RecordFinish>('record_finish', async ({ payload }) => {
			if (hotkeyRecordingActive) return
			recording.setIsRecording(false)
			setPanel('none')
			if (payload.warning) toast.warning(m.recordingRecoveredWarning(), { description: payload.warning, position: 'bottom-center' })

			// A recording from the prompt or the shortcut can end with the window hidden; the trim waits on it.
			const currentWindow = webviewWindow.getCurrentWebviewWindow()
			void currentWindow
				.show()
				.then(() => currentWindow.unminimize())
				.then(() => currentWindow.setFocus())
				.catch((error) => console.warn('failed to show the window for the trim:', error))
			const range = await new Promise<TrimRange | null>((resolve) => setTrimAsk({ path: payload.path, resolve }))
			setTrimAsk(null)
			let speakers = payload.speakers
			if (range) {
				try {
					// The mix goes last, so a failed track leaves it and its speaker timings as they were.
					const paths = [payload.tracks?.mic, payload.tracks?.call, payload.path].filter((path): path is string => Boolean(path))
					await invoke('trim_recording', { paths, start: range.start, end: range.end })
					speakers = trimTurns(speakers, range)
				} catch (error) {
					console.error('failed to trim the recording:', error)
					toast.error(m.trimFailed(), { description: String(error), position: 'bottom-center' })
				}
			}

			const { preference: current, hydrate, transcribeJob, trackSlackHuddle } = recordingCompletionRef.current
			const name = autoProjectName(payload.name, 'record')
			const slackCall =
				payload.callApp === 'slack' && payload.startedAt ? { startedAt: payload.startedAt, ...(payload.callChannel ? { channel: payload.callChannel } : {}) } : undefined
			const createdAt = new Date()
			const saved = await saveTranscript({
				name,
				sourcePath: payload.path,
				projectsPath: current.projectsPath,
				moveSourceMedia: true,
				segments: [],
				language: current.modelOptions.lang,
				modelPath: current.modelPath,
				createdAt,
				callSpeakers: speakers,
				slackCall,
			})
			if (!saved) {
				const message = `Failed to save recording project; the recording remains at ${payload.path}`
				console.error(message)
				toast.error(m.error(), { description: message, position: 'bottom-center' })
				return
			}

			// Beside the media, so the project owns them; they must never block the transcription.
			for (const [side, from] of Object.entries(payload.tracks ?? {})) {
				if (!from) continue
				try {
					await fs.rename(from, await join(await dirname(saved.mediaPath), `${side}.flac`))
				} catch (error) {
					console.error(`failed to move the ${side} track into the project:`, error)
				}
			}

			const record: TranscriptRecord = {
				version: TRANSCRIPT_VERSION,
				name,
				sourcePath: saved.mediaPath,
				createdAt: createdAt.toISOString(),
				language: current.modelOptions.lang,
				modelPath: current.modelPath,
				segments: [],
				callSpeakers: speakers?.length ? speakers : undefined,
				slackCall,
			}
			const jobId = hydrate(record, saved.recordPath, saved.mediaPath, 'record')
			notifyTranscriptsChanged()
			if (jobId && slackCall) trackSlackHuddle(jobId)
			if (current.autoTranscribeAfterRecording && jobId) transcribeJob(jobId)
		})
		return () => {
			unlisten.then((fn) => fn())
		}
	}, [recording.setIsRecording])

	useEffect(() => {
		const unlisten: Promise<UnlistenFn> = listen<string | { message?: string }>('record_error', ({ payload }) => {
			if (hotkeyRecordingActive) return
			const message = typeof payload === 'string' ? payload : payload?.message || m.error()
			recording.setIsRecording(false)
			setPanel('none')
			toast.error(m.error(), { description: message, position: 'bottom-center' })
			setErrorModal?.({ log: message, open: true })
		})
		return () => {
			unlisten.then((fn) => fn())
		}
	}, [recording.setIsRecording, setErrorModal])

	const browse = useCallback(async () => {
		/**
		 * One picker for both: macOS' open panel takes files and folders together, so the native
		 * command handles it there. Everywhere else it returns null and the plugin dialog (files
		 * only) stands in — folders still arrive by drag and drop.
		 */
		let picked: string[] | null = null
		try {
			picked = await invoke<string[] | null>('pick_media_paths', { extensions: mediaExtensions })
		} catch (error) {
			console.warn('native picker unavailable:', error)
		}
		if (!picked) {
			const selected = await dialog.open({ multiple: true, filters: [{ name: 'Audio or Video files', extensions: mediaExtensions }] })
			if (!selected) return
			picked = Array.isArray(selected) ? selected : [selected]
		}
		if (!picked.length) return
		setPanel('none')
		await enqueuePaths(picked, 'file')
	}, [enqueuePaths])

	const startNew = useCallback(() => {
		queue.reset()
		setPanel('none')
	}, [queue])

	// Same guards the old home page ran on mount.
	useEffect(() => {
		async function checkIfCrashedRecently() {
			try {
				if (await invoke<boolean>('is_crashed_recently')) {
					dialog.message(m.crashedRecently())
					await invoke('rename_crash_file')
				}
			} catch (error) {
				console.error(error)
			}
		}

		/** A truncated or corrupt file is not a model, so say so instead of letting server fail on it. */
		function reportCorruptModels(corrupt: InstalledModel[]) {
			for (const model of corrupt) {
				console.error(`corrupt model file ${model.path}: ${model.reason}`)
				toast.error(m.modelFileCorrupt(), {
					description: m.modelFileCorruptDescription({ name: model.name }),
					action: {
						label: m.reDownload(),
						// Re-downloading writes over the broken file rather than beside it.
						onClick: () => navigate('/setup', { state: { replacePath: model.path } }),
					},
				})
			}
		}

		async function checkModelExists() {
			try {
				const modelsFolder = await invoke<string>('get_models_folder')
				// Partial downloads cannot be resumed, so a leftover `.part` is only wasted space.
				await cleanupPartialDownloads(modelsFolder)
				const installed = await listInstalledModels(modelsFolder)
				const models = installed.filter((model) => model.valid)
				reportCorruptModels(installed.filter((model) => !model.valid))
				if (models.length === 0) {
					preference.setModelPath(null)
					if (!preference.skippedSetup) navigate('/setup')
					return
				}
				if (!preference.modelPath || !models.some((model) => model.path === preference.modelPath)) {
					preference.setModelPath(models[0].path)
				}
			} catch (error) {
				console.error(error)
				navigate('/setup')
			}
		}

		async function showWindow() {
			const currentWindow = webviewWindow.getCurrentWebviewWindow()
			await currentWindow.show()
			if (import.meta.env.PROD) await currentWindow.setFocus()
		}

		void checkIfCrashedRecently()
		void checkModelExists()
		void showWindow()
	}, [])

	// Shrink old kept tracks at start and daily; the setting is read each time so a change applies.
	const { projectsPath } = preference
	useEffect(() => {
		async function shrink() {
			const days = readConfig(CONFIG_KEYS.keepTracksDays, 7)
			if (days <= 0) return
			try {
				await invoke<number>('shrink_recordings', { projectsPath, days })
			} catch (error) {
				console.error('failed to shrink old recording tracks:', error)
			}
		}
		void shrink()
		const timer = window.setInterval(shrink, 24 * 60 * 60 * 1000)
		return () => window.clearInterval(timer)
	}, [projectsPath])

	// Results persist the moment they exist, so closing only warns when something would
	// actually be lost: a run in flight, or finished results that never reached disk
	// (saving disabled or failed).
	const hasUnsavedResults = queue.jobs.some((job) => job.status === 'done' && !job.hydrated && !job.savedPath)
	useConfirmExit(preference.closeToTray, queue.running || hasUnsavedResults)

	const mode: SessionMode = queue.jobs.length === 0 ? 'idle' : queue.running || queue.jobs.some((job) => job.status === 'queued') ? 'working' : 'done'

	const value = useMemo<Session>(
		() => ({
			mode,
			queue,
			summaries,
			slack: slackHuddle,
			preference,
			dragging,
			panel,
			setPanel,
			recording,
			recordElapsed,
			recorderInFront,
			showRecorder,
			showTranscription,
			link,
			collectingFolder,
			browse,
			startNew,
		}),
		[mode, queue, summaries, slackHuddle, preference, dragging, panel, recording, recordElapsed, recorderInFront, showRecorder, showTranscription, link, collectingFolder, browse, startNew],
	)

	return (
		<SessionContext.Provider value={value}>
			{children}
			{trimAsk && <TrimRecordingDialog key={trimAsk.path} path={trimAsk.path} onDone={trimAsk.resolve} />}
		</SessionContext.Provider>
	)
}
