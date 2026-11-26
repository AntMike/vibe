import { invoke } from '@tauri-apps/api/core'
import { emit, listen, type UnlistenFn } from '@tauri-apps/api/event'
import * as webview from '@tauri-apps/api/webviewWindow'
import * as fsExt from '@tauri-apps/plugin-fs'
import { useCallback, useContext, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import successSound from '~/assets/success.mp3'
import { m } from '~/paraglide/messages.js'
import * as config from '~/lib/config'
import { KEEP_AWAKE, startKeepAwake, stopKeepAwake } from '~/lib/keep-awake'
import { validPath } from '~/lib/media'
import { exportTranscript, sharedFolder, summarizeResults, tauriExportIo, type AutoExportResult } from '~/lib/auto-export'
import { openPath } from '~/lib/app'
import { notify } from '~/lib/notify'
import { autoProjectName } from '~/lib/project-name'
import { gpuOutOfMemoryBefore, rememberGpuOutOfMemory } from '~/lib/gpu-memory'
import { fatalRunError, isGpuOutOfMemory, isUserError } from '~/lib/server-errors'
import type { SlackCall } from '~/lib/slack'
import { carrySpeakerNames, speakersFromCall, typedSpeakerNames, type CallSpeakerTurn } from '~/lib/call-speakers'
import { mergeRuns } from '~/lib/vote'
import { canConfuse, decodeSpeaker, languageDoubts, speakersToRedo, withSpeakerLines, type LanguageCheck } from '~/lib/speaker-language'
import { correctTerms, postEditLines } from '~/lib/hints'
import { applyReplacements, fixSpelling, guardedEdits, type Replacement } from '~/lib/spelling'
import { callNames, extraPasses, hintOptions, spokenLanguages, TURN_LOUDNESS_DBFS, type Hints } from './transcribe-hints'
import { vocabularyPath } from '~/lib/vocabulary'
import type { Segment, SpeakerNames, Transcript } from '~/lib/transcript'
import {
	notifyTranscriptsChanged,
	readTranscript,
	renameTranscript,
	saveTranscript,
	updateTranscriptSegments,
	updateTranscriptSpeakerNames,
	updateTranscriptSummary,
	updateTranscriptThread,
	type AiThreadEntry,
	type TranscriptRecord,
	type SaveTranscriptResult,
	type TranscriptEntry,
} from '~/lib/transcripts-store'
import type { NamedPath, ProjectSource } from '~/lib/types'
import { ErrorModalContext } from '~/providers/error-modal'
import { withoutUnsupportedOptions } from '~/lib/model'
import { type Preference, usePreferenceProvider } from '~/providers/preference'

export type JobStatus = 'queued' | 'running' | 'done' | 'error' | 'cancelled'

/** One transcription input. `projectName` re-runs an existing project under the title it already has. */
export interface EnqueueItem extends NamedPath {
	/** Title of the project this input came from; used verbatim, without a source prefix. */
	projectName?: string
	/** The transcript being redone: its speaker names and call speakers carry over to the new one. */
	previous?: PreviousTranscript
	/** Record of the project being redone: the result overwrites it in place instead of saving a new project. */
	savedPath?: string
}

export type PreviousTranscript = Pick<TranscriptRecord, 'segments' | 'speakerNames' | 'callSpeakers'>

export interface Job {
	id: string
	name: string
	path: string
	/** Origin of this newly created project. */
	source?: ProjectSource
	status: JobStatus
	/** 0..100, only meaningful while running */
	progress: number
	segments: Segment[]
	error?: string
	/** wall clock seconds the transcription took */
	seconds?: number
	/** path of the .vibe.json this job was saved to / loaded from, when persisted */
	savedPath?: string
	/** true when the job was loaded from the store rather than transcribed in this session */
	hydrated?: boolean
	/** Last AI summary of this transcript, when one was made. */
	summary?: string
	/** Questions asked about this transcript and their answers, oldest first. */
	thread?: AiThreadEntry[]
	/** Names the user gave the diarized speakers, by zero-based speaker index. */
	speakerNames?: SpeakerNames
	/** Who the call app showed talking during the recording; names speakers after transcription. */
	callSpeakers?: CallSpeakerTurn[]
	/** The Slack huddle this was recorded from: what the Send to Slack menu posts to. */
	slackCall?: SlackCall
	/** The transcript this job redoes, whose speaker names move onto the new speakers when it finishes. */
	previous?: PreviousTranscript
	/** What auto-export did with this transcript, when it ran. */
	exported?: AutoExportResult
}

/** A run of two or more files: what batch users watch instead of the transcripts. */
export interface BatchProgress {
	total: number
	done: number
	startedAt: number
	/** Seconds per finished file so far, for the time estimate; null until one finished. */
	secondsPerFile: number | null
}

export interface BatchSummary {
	total: number
	seconds: number
	exported: number
	skipped: number
	fallback: number
	failed: number
	/** The one folder everything went to, when there is one. */
	folder: string | null
	/** Jobs whose export did not go as planned, for "Show details". */
	exceptions: { name: string; detail: string }[]
}

/** People whose language the detector was unsure of, waiting for the user to pick one each. */
export interface LanguageQuestion extends LanguageCheck {
	jobName: string
	/** The languages to pick from. */
	languages: string[]
}

export interface TranscribeQueue {
	jobs: Job[]
	activeId: string | null
	selectedId: string | null
	selectedJob: Job | null
	running: boolean
	isAborting: boolean
	hasResults: boolean
	selectJob: (id: string) => void
	/** The open job a job's late work shows on: itself, or its project opened again under a new id. */
	liveJobId: (jobId: string) => string | undefined
	enqueue: (files: EnqueueItem[]) => void
	/** Transcribe the media already attached to a hydrated project with no transcript. */
	transcribeJob: (jobId: string) => void
	/**
	 * Replace the session with a transcript loaded from the store, shown as a finished job.
	 * `audioPath` is the media copy kept in the project folder, when it still has one; it becomes the
	 * job's path so the player keeps working after the original file moved away.
	 */
	hydrate: (record: TranscriptRecord, savedPath: string, audioPath?: string | null, source?: ProjectSource) => string | null
	/** Inline edit of one segment's text. Persists to the job's saved file when it has one. */
	updateSegmentText: (jobId: string, segmentIndex: number, text: string) => void
	/** Drop `count` segments from `segmentIndex` on (one by default, as clearing a line does). Persists like the text edits. */
	removeSegment: (jobId: string, segmentIndex: number, count?: number) => void
	/** Respell misheard words and phrases in every line, as the summary's fixes say. Persists like the edits. */
	fixSegments: (jobId: string, fixes: Replacement[]) => void
	/**
	 * Rename the visible project and its persisted record, when one exists. With `from`, only while
	 * the title is still that, so a rename the user made meanwhile wins.
	 */
	renameJob: (jobId: string, name: string, from?: string) => Promise<boolean>
	/** Update the visible title while the inline rename editor is open. */
	previewJobName: (jobId: string, name: string) => void
	/** Attach an AI summary to a job. Persists to the job's saved file when it has one. */
	setJobSummary: (jobId: string, summary: string) => void
	/** Replace the question-and-answer thread of a job. Persists like the summary. */
	setJobThread: (jobId: string, thread: AiThreadEntry[]) => void
	/** Name one diarized speaker; an empty name restores "Speaker N". Persists like the segment edits. */
	setSpeakerName: (jobId: string, speaker: number, name: string) => void
	/** Attribute one line to a speaker: a line diarization missed, or one it got wrong. */
	setSegmentSpeaker: (jobId: string, segmentIndex: number, speaker: number) => void
	/** Decode one speaker's lines again in `language`, and remember it for their name. Persists like the edits. */
	setSpeakerLanguage: (jobId: string, speaker: number, language: string) => Promise<void>
	/** The running file waits on this: whom to decode in which language. */
	languageQuestion: LanguageQuestion | null
	/** The language picked for each name; null goes on with the recording's language for all. */
	answerLanguageQuestion: (answer: Record<string, string> | null) => void
	cancelCurrent: () => void
	cancelAll: () => void
	reset: () => void
	/** Progress across a run of several files, null for a single file or when idle. */
	batch: BatchProgress | null
	/** The finished card's content, until dismissed. */
	batchSummary: BatchSummary | null
	dismissBatchSummary: () => void
	/** Finished jobs auto-export has not written yet: the count behind "Export all". */
	unexportedCount: number
	/** Export every finished job that has nothing written yet, with the current settings. */
	exportFinished: () => Promise<void>
}

let jobCounter = 0
function nextJobId() {
	jobCounter += 1
	return `job-${jobCounter}`
}

/** Options shared by every file of a run (diarize / vad model paths). */
async function buildSharedOptions(preference: Preference): Promise<Record<string, unknown>> {
	const requiresVad = preference.modelMetadata?.capabilities.requires_vad ?? false
	const modelsFolder = await invoke<string>('get_models_folder')
	const vadModel = `${modelsFolder}/${config.vadModelFilename}`
	// Whisper decodes only what the VAD hears as speech once the file is there (it comes with
	// Parakeet or stable timestamps), so silence never becomes an invented line.
	const useVad = preference.stableTimestampsEnabled || requiresVad || (await fsExt.exists(vadModel).catch(() => false))
	return {
		turn_loudness: TURN_LOUDNESS_DBFS,
		...(preference.diarizeEnabled ? { diarize_model: `${modelsFolder}/${config.diarizeModelFilename}` } : {}),
		...(useVad ? { vad_model: vadModel } : {}),
		...(preference.stableTimestampsEnabled ? { stable_timestamps: true } : {}),
	}
}

/** Reload the current model on the CPU. False when even that failed, so the original error stands. */
async function reloadOnCpu(preference: Preference): Promise<boolean> {
	try {
		await invoke('load_model', {
			modelPath: preference.modelPath,
			gpuDevice: preference.gpuDevice,
			noGpu: true,
			unloadTimeoutMinutes: preference.unloadTimeoutMinutes,
		})
		return true
	} catch (error) {
		console.error('reloading on the CPU after the GPU ran out of memory failed', error)
		return false
	}
}

function errorParts(error: unknown) {
	const object = typeof error === 'object' && error !== null ? (error as { code?: string; message?: string }) : null
	return { code: object?.code, message: object?.message || String(error) }
}

/** Re-read the live title after every rename so slow disk I/O can never restore a stale draft. */
export async function reconcileProjectName(
	initialName: string,
	saved: SaveTranscriptResult,
	latestName: () => string | undefined,
	rename: (path: string, name: string) => Promise<TranscriptEntry | null> = renameTranscript,
	onRenamed?: (saved: SaveTranscriptResult) => void,
) {
	let current = saved
	let appliedName = initialName
	for (;;) {
		const desiredName = latestName()
		if (!desiredName || desiredName === appliedName) return current
		const renamed = await rename(current.recordPath, desiredName)
		if (!renamed) return current
		current = { recordPath: renamed.path, mediaPath: renamed.mediaPath ?? current.mediaPath }
		appliedName = desiredName
		onRenamed?.(current)
	}
}

/**
 * One sequential transcription queue: the model is loaded once, then every queued file runs
 * in order. Segments of the currently running file stream in live through `new_segment`.
 */
/**
 * Where late work for a job goes — an AI reply that lands after the user moved on: the job itself
 * while it is open, else the open job showing the same project file (closed and opened again),
 * else only that file on disk.
 */
export function findJobTarget(jobs: Job[], savedPaths: Map<string, string>, jobId: string): { job?: Job; savedPath?: string } {
	const job = jobs.find((candidate) => candidate.id === jobId)
	if (job) return { job, savedPath: job.savedPath }
	const savedPath = savedPaths.get(jobId)
	return { job: savedPath ? jobs.find((candidate) => candidate.savedPath === savedPath) : undefined, savedPath }
}

export function useTranscribeQueue(): TranscribeQueue {
	const preference = usePreferenceProvider()
	const preferenceRef = useRef(preference)
	const { setState: setErrorModal } = useContext(ErrorModalContext)

	const [jobs, setJobs] = useState<Job[]>([])
	const jobsRef = useRef<Job[]>([])
	/** Last project file of every job this session, kept past a reset for `findJobTarget`. */
	const savedPathsRef = useRef(new Map<string, string>())
	const [activeId, setActiveId] = useState<string | null>(null)
	const activeIdRef = useRef<string | null>(null)
	const [selectedId, setSelectedId] = useState<string | null>(null)
	const selectedIdRef = useRef<string | null>(null)
	const pinnedRef = useRef(false)
	const [running, setRunning] = useState(false)
	const runningRef = useRef(false)
	const [isAborting, setIsAborting] = useState(false)
	const abortCurrentRef = useRef(false)
	const abortAllRef = useRef(false)
	/** True while a draft pass runs for recognition hints; its lines are not the job's transcript. */
	const draftingRef = useRef(false)
	const projectOperationsRef = useRef(new Map<string, Promise<unknown>>())
	/** A speaker being decoded again outside a run; a run waits for it, the server takes one file at a time. */
	const redecodeRef = useRef<Promise<unknown>>(Promise.resolve())

	useEffect(() => {
		preferenceRef.current = preference
	}, [preference])

	const commit = useCallback((next: Job[]) => {
		jobsRef.current = next
		for (const job of next) if (job.savedPath) savedPathsRef.current.set(job.id, job.savedPath)
		setJobs(next)
	}, [])

	const patch = useCallback(
		(id: string, changes: Partial<Job>) => {
			commit(jobsRef.current.map((job) => (job.id === id ? { ...job, ...changes } : job)))
		},
		[commit],
	)

	const select = useCallback((id: string | null) => {
		selectedIdRef.current = id
		setSelectedId(id)
	}, [])

	const selectJob = useCallback(
		(id: string) => {
			pinnedRef.current = true
			select(id)
		},
		[select],
	)

	const serializeProjectOperation = useCallback(<T>(jobId: string, operation: () => Promise<T>): Promise<T> => {
		const previous = projectOperationsRef.current.get(jobId) ?? Promise.resolve()
		const current = previous.catch(() => undefined).then(operation)
		projectOperationsRef.current.set(jobId, current)
		void current.finally(() => {
			if (projectOperationsRef.current.get(jobId) === current) projectOperationsRef.current.delete(jobId)
		})
		return current
	}, [])

	const target = useCallback((jobId: string) => findJobTarget(jobsRef.current, savedPathsRef.current, jobId), [])
	const liveJobId = useCallback((jobId: string) => target(jobId).job?.id, [target])

	/** A closed project's file, one write at a time and at the path it has by the time the write runs. */
	const writeClosed = useCallback(
		(jobId: string, write: (savedPath: string) => Promise<unknown>) =>
			serializeProjectOperation(jobId, async () => {
				const savedPath = savedPathsRef.current.get(jobId)
				if (savedPath) await write(savedPath)
			}),
		[serializeProjectOperation],
	)

	useEffect(() => {
		const unlisteners: Promise<UnlistenFn>[] = []

		unlisteners.push(
			listen<number>('transcribe_progress', ({ payload }) => {
				const id = activeIdRef.current
				if (id && payload >= 0 && payload <= 100) patch(id, { progress: payload })
			}),
		)
		unlisteners.push(
			listen<Segment>('new_segment', ({ payload }) => {
				const id = activeIdRef.current
				if (!id || draftingRef.current) return
				commit(jobsRef.current.map((job) => (job.id === id ? { ...job, segments: [...job.segments, payload] } : job)))
			}),
		)

		return () => {
			unlisteners.forEach((promise) => promise.then((unlisten) => unlisten()))
		}
	}, [commit, patch])

	const failPending = useCallback(
		(message: string) => {
			commit(jobsRef.current.map((job) => (job.status === 'queued' || job.status === 'running' ? { ...job, status: 'error', error: message } : job)))
		},
		[commit],
	)

	const [batch, setBatch] = useState<BatchProgress | null>(null)
	const [batchSummary, setBatchSummary] = useState<BatchSummary | null>(null)
	const [languageQuestion, setLanguageQuestion] = useState<LanguageQuestion | null>(null)
	const answerRef = useRef<((answer: Record<string, string> | null) => void) | null>(null)
	const answerLanguageQuestion = useCallback((answer: Record<string, string> | null) => {
		answerRef.current?.(answer)
		answerRef.current = null
		setLanguageQuestion(null)
	}, [])
	const runResultsRef = useRef<Map<string, AutoExportResult>>(new Map())

	/**
	 * Write a finished transcript in the auto-export formats. Never throws and never touches
	 * the job's status: the transcription succeeded whatever happens to the files.
	 */
	const autoExportJob = useCallback(
		async (job: Job, segments: Segment[]): Promise<AutoExportResult | null> => {
			const current = preferenceRef.current
			if (!current.autoExport.enabled || segments.length === 0) return null
			const result = await exportTranscript(
				{ name: job.name, path: job.path, segments, summary: job.summary, speakerNames: job.speakerNames },
				current.autoExport,
				{
					direction: current.textAreaDirection,
					theme: current.exportOptions.theme,
					showTimestamps: current.exportOptions.showTimestamps,
					showSpeakers: current.exportOptions.showSpeakers,
					speakerLabel: m.speakerPrefix(),
					labels: { transcript: m.exportTranscript(), summary: m.exportSummary() },
				},
				tauriExportIo(current.projectsPath),
				{ skipped: (names) => m.autoExportSkipped({ names }), fallback: m.autoExportFallback() },
			)
			patch(job.id, { exported: result })
			runResultsRef.current.set(job.id, result)
			return result
		},
		[patch],
	)

	/**
	 * Auto-save a finished job into the transcripts store. Fire-and-forget on purpose: persistence
	 * must never delay or break the queue, so failures only surface in the console.
	 */
	const persist = useCallback(
		(job: Job, segments: Segment[]) => {
			const current = preferenceRef.current
			if (!current.saveTranscripts || segments.length === 0) return
			void saveTranscript({
				name: job.name,
				sourcePath: job.path,
				projectsPath: current.projectsPath,
				moveSourceMedia: job.source === 'record' || job.source === 'url',
				segments,
				language: current.modelOptions.lang,
				modelPath: current.modelPath,
				speakerNames: job.speakerNames,
				callSpeakers: job.callSpeakers,
			}).then((saved) => {
				if (!saved) return
				// Vibe-owned staging media may be gone now; switch playback to the durable project copy
				// immediately, before any slower title reconciliation.
				patch(job.id, { savedPath: saved.recordPath, path: saved.mediaPath })
				void serializeProjectOperation(job.id, async () => {
					const final = await reconcileProjectName(
						job.name,
						saved,
						() => jobsRef.current.find((candidate) => candidate.id === job.id)?.name,
						renameTranscript,
						(step) => patch(job.id, { savedPath: step.recordPath, path: step.mediaPath }),
					)

					patch(job.id, { savedPath: final.recordPath, path: final.mediaPath })
					notifyTranscriptsChanged()
				})
			})
		},
		[patch, serializeProjectOperation],
	)

	const runLoop = useCallback(async () => {
		if (runningRef.current) return
		runningRef.current = true
		setRunning(true)
		abortAllRef.current = false
		setIsAborting(false)
		startKeepAwake(KEEP_AWAKE.queue)
		let completedAny = false
		const runStartedAt = Date.now()
		const runTotal = jobsRef.current.filter((job) => job.status === 'queued').length
		const runIds = new Set(jobsRef.current.filter((job) => job.status === 'queued').map((job) => job.id))
		let runDone = 0
		let runSeconds = 0
		runResultsRef.current = new Map()
		await redecodeRef.current
		if (runTotal > 1) {
			setBatchSummary(null)
			setBatch({ total: runTotal, done: 0, startedAt: runStartedAt, secondsPerFile: null })
		}

		try {
			const current = preferenceRef.current
			if (!current.modelPath) {
				failPending(m.noModelSelected())
				toast.error(m.noModelSelected(), { position: 'bottom-center' })
				return
			}

			// Once the GPU runs out of memory the rest of the run stays on the CPU, and so does
			// this model on every later launch: a loaded model that fits can still overflow once
			// the working buffers of a long file or diarization arrive.
			let onCpu = current.noGpu || gpuOutOfMemoryBefore(current.modelPath)
			let shared: Record<string, unknown>
			try {
				const loadResult = await invoke<string>('load_model', {
					modelPath: current.modelPath,
					gpuDevice: current.gpuDevice,
					noGpu: onCpu,
					unloadTimeoutMinutes: current.unloadTimeoutMinutes,
				})
				if (loadResult === 'gpu_fallback') toast.warning(m.gpuFallbackToCpu(), { position: 'bottom-center', duration: 8000 })
				shared = await buildSharedOptions(current)
			} catch (error) {
				const { message } = errorParts(error)
				failPending(message)
				setErrorModal?.({ log: message, open: true })
				return
			}

			while (!abortAllRef.current) {
				const next = jobsRef.current.find((job) => job.status === 'queued')
				if (!next) break

				activeIdRef.current = next.id
				setActiveId(next.id)
				if (!pinnedRef.current) select(next.id)
				patch(next.id, { status: 'running', progress: 0, segments: [], error: undefined })
				abortCurrentRef.current = false

				const startedAt = performance.now()
				try {
					const options = preferenceRef.current
					// The detection's windows have no text: kept out of the job like the draft's lines.
					draftingRef.current = true
					// A call can mix up Ukrainian and Russian: its turns are heard one person at a time to see whom.
					const turns = canConfuse(options.spokenLanguages) ? next.callSpeakers : undefined
					const { languages, heard: detections } = await spokenLanguages(
						next.path,
						options.languageMode,
						options.spokenLanguages,
						// A fixed language needs no allow-list: detecting is only for auto.
						(options.modelMetadata?.capabilities.language_detection ?? false) &&
							(!options.modelOptions.lang || options.modelOptions.lang === 'auto'),
						(message) => toast.warning(m.languageDetectionFailed({ message }), { position: 'bottom-center', duration: 8000 }),
						turns,
					)
					draftingRef.current = false
					if (abortCurrentRef.current || abortAllRef.current) throw new Error('cancelled')
					let remembered = options.speakerLanguages
					const check = turns && languageDoubts(detections, turns, remembered)
					if (check) {
						void notify(m.speakerLanguagesNotifyTitle(), m.speakerLanguagesNotifyBody({ name: next.name, count: String(check.doubts.length) }))
						const answer = await new Promise<Record<string, string> | null>((resolve) => {
							answerRef.current = resolve
							const choices = options.spokenLanguages.length > 0 ? options.spokenLanguages : ['uk', 'ru', 'en']
							setLanguageQuestion({ ...check, jobName: next.name, languages: choices })
						})
						if (abortCurrentRef.current || abortAllRef.current) throw new Error('cancelled')
						if (answer) {
							remembered = { ...remembered, ...answer }
							options.setSpeakerLanguages((current) => ({ ...current, ...answer }))
						}
					}
					let hints: Hints | null = null
					if (options.hints.enabled && options.modelMetadata?.capabilities.text_prompts !== false) {
						draftingRef.current = true
						try {
							hints = await hintOptions(next.path, next.callSpeakers, {
								settings: options.hints,
								connection: options.ai.connection,
								mainModelPath: current.modelPath,
								vocabularyPath: options.hints.learn ? await vocabularyPath(current.projectsPath) : undefined,
								lang: options.modelOptions.lang,
								languages,
								loadModel: async (modelPath) => {
									await invoke('load_model', {
										modelPath,
										gpuDevice: current.gpuDevice,
										noGpu: onCpu,
										unloadTimeoutMinutes: current.unloadTimeoutMinutes,
									})
								},
								isAborted: () => abortCurrentRef.current || abortAllRef.current,
								onWarning: (message) => toast.warning(m.hintsFailed({ message }), { position: 'bottom-center', duration: 8000 }),
							})
						} finally {
							draftingRef.current = false
						}
						// Cancelled during the draft: the catch below marks the job cancelled.
						if (abortCurrentRef.current || abortAllRef.current) throw new Error('cancelled')
					}
					const result = await invoke<Transcript>('transcribe', {
						options: {
							path: next.path,
							...withoutUnsupportedOptions(options.modelOptions, options.modelMetadata?.capabilities),
							...(languages.length ? { languages } : {}),
							...shared,
						},
					})
					const seconds = Math.round((performance.now() - startedAt) / 1000)
					// More runs to merge with: the draft, plus one per extra model. Their lines are not the job's.
					let runs: Segment[][] = hints?.draft.length ? [hints.draft] : []
					let mainCopies = 0
					if (options.extraPasses.length > 0 || options.mainPasses > 0 || Object.values(options.languagePasses).some(Boolean)) {
						draftingRef.current = true
						try {
							;({ runs, mainPasses: mainCopies } = await extraPasses(
								next.path,
								options.extraPasses,
								{ model: hints?.draft.length ? options.hints.draftModelPath : null, segments: hints?.draft ?? [] },
								{
									mainModelPath: current.modelPath,
									loadModel: async (modelPath) => {
										await invoke('load_model', {
											modelPath,
											gpuDevice: current.gpuDevice,
											noGpu: onCpu,
											unloadTimeoutMinutes: current.unloadTimeoutMinutes,
										})
									},
									isAborted: () => abortCurrentRef.current || abortAllRef.current,
									onWarning: (message) => toast.warning(m.extraPassFailed({ message }), { position: 'bottom-center', duration: 8000 }),
									lang: options.modelOptions.lang,
									languages,
								},
								options.mainPasses,
								{ segments: result.segments, models: options.languagePasses },
							))
						} finally {
							draftingRef.current = false
						}
						if (abortCurrentRef.current || abortAllRef.current) throw new Error('cancelled')
					}
					// The main pass votes once more for each of its own speed passes, last so the first run stays another's.
					let heard = mergeRuns(result.segments, [...runs, ...Array(mainCopies).fill(result.segments)])
					// The known terms come from the hints' vocabulary: without hints there are none to fix by.
					const families = hints?.families ?? []
					heard = fixSpelling(heard, families)
					if (options.hints.enabled && (options.hints.correct || options.hints.postEdit) && options.hints.refiner !== 'words') {
						try {
							const names = options.hints.callNames ? callNames(next.callSpeakers) : []
							const known = families.map((family) => family.join(' / '))
							const lines = heard.map((segment) => segment.text.trim())
							if (options.hints.postEdit) heard = guardedEdits(heard, await postEditLines(lines, names, known, options.ai.connection))
							else heard = applyReplacements(heard, await correctTerms(lines, names, known, options.hints, options.ai.connection))
						} catch (error) {
							toast.warning(m.hintsFailed({ message: errorParts(error).message }), { position: 'bottom-center', duration: 8000 })
						}
					}
					// A recorded call knows who was talking when: give each sentence that person.
					const fromCall = next.callSpeakers && speakersFromCall(heard, next.callSpeakers)
					let segments = fromCall ? fromCall.segments : heard
					// Re-transcribed: names the user typed before win over the call's.
					const typed =
						next.previous?.speakerNames &&
						typedSpeakerNames(next.previous.segments, next.previous.speakerNames, next.previous.callSpeakers ?? next.callSpeakers)
					const carried = typed && carrySpeakerNames(next.previous!.segments, typed, segments)
					const speakerNames = carried ? { ...fromCall?.speakerNames, ...carried } : fromCall ? fromCall.speakerNames : next.speakerNames
					// Someone picked to speak another language than the call settled on: their lines again, in it.
					for (const { speaker, language } of speakersToRedo(segments, speakerNames, remembered)) {
						draftingRef.current = true
						try {
							const decodeOptions = { ...withoutUnsupportedOptions(options.modelOptions, options.modelMetadata?.capabilities), ...shared }
							segments = withSpeakerLines(segments, speaker, await decodeSpeaker(next.path, segments, speaker, language, decodeOptions))
						} catch (error) {
							toast.warning(m.speakerLanguageFailed({ message: errorParts(error).message }), { position: 'bottom-center', duration: 8000 })
						} finally {
							draftingRef.current = false
						}
					}
					patch(next.id, { status: 'done', progress: 100, segments, seconds, speakerNames })
					completedAny = true
					runDone += 1
					runSeconds += seconds
					if (runTotal > 1) setBatch({ total: runTotal, done: runDone, startedAt: runStartedAt, secondsPerFile: runSeconds / runDone })
					if (next.savedPath) {
						// Renaming a project is asynchronous. Serialize the transcript write behind it and
						// re-read the live path so completion can never target the folder's old name.
						void serializeProjectOperation(next.id, async () => {
							const savedPath = jobsRef.current.find((candidate) => candidate.id === next.id)?.savedPath
							if (!savedPath || !(await updateTranscriptSegments(savedPath, segments))) return
							// A redo replaces the old names too: they belong to the old run's speaker numbers.
							if (fromCall || next.previous) await updateTranscriptSpeakerNames(savedPath, speakerNames ?? {})
							notifyTranscriptsChanged()
						})
					} else {
						persist({ ...next, speakerNames }, segments)
					}
					if (!abortCurrentRef.current && !abortAllRef.current) void autoExportJob({ ...next, speakerNames }, segments)
				} catch (error) {
					if (abortCurrentRef.current || abortAllRef.current) {
						patch(next.id, { status: 'cancelled', progress: 0 })
					} else {
						const { code, message } = errorParts(error)
						if (!onCpu && isGpuOutOfMemory(code, message) && (await reloadOnCpu(current))) {
							onCpu = true
							rememberGpuOutOfMemory(current.modelPath)
							toast.warning(m.gpuFallbackToCpu(), { position: 'bottom-center', duration: 8000 })
							// Back to the queue for one more try; on the CPU an overflow is the plain error.
							patch(next.id, { status: 'queued', progress: 0 })
							continue
						}
						patch(next.id, { status: 'error', progress: 0, error: message })
						const userError = Boolean(code && isUserError(code))
						if (userError) {
							toast.error(`${m.error()}: ${message}`, { position: 'bottom-center' })
						} else {
							setErrorModal?.({ log: message, open: true })
							// A dead sidecar or an unloaded model fails every following file the same way.
							const fatal = fatalRunError(code, message)
							if (fatal) {
								toast.error(fatal === 'no_model' ? m.noModelLoadedBatchStopped() : m.transcribeEngineStoppedBatchStopped(), {
									position: 'bottom-center',
								})
								failPending(message)
								break
							}
						}
					}
				} finally {
					abortCurrentRef.current = false
					setIsAborting(false)
				}
			}

			if (abortAllRef.current) {
				commit(jobsRef.current.map((job) => (job.status === 'queued' ? { ...job, status: 'cancelled' } : job)))
			}
		} finally {
			stopKeepAwake(KEEP_AWAKE.queue)
			activeIdRef.current = null
			setActiveId(null)
			runningRef.current = false
			setRunning(false)
			setIsAborting(false)

			setBatch(null)
			if (completedAny && runTotal > 1) {
				// Export results may still be landing; wait for the ones this run started.
				await new Promise((resolve) => setTimeout(resolve, 50))
				const results = [...runIds].map((id) => runResultsRef.current.get(id)).filter((r): r is AutoExportResult => Boolean(r))
				const counts = summarizeResults(results)
				const summary: BatchSummary = {
					total: runTotal,
					seconds: Math.round((Date.now() - runStartedAt) / 1000),
					...counts,
					folder: sharedFolder(results),
					exceptions: jobsRef.current
						.filter((job) => runIds.has(job.id) && job.exported && job.exported.status !== 'exported')
						.map((job) => ({ name: job.name, detail: job.exported?.detail ?? job.exported?.status ?? '' })),
				}
				setBatchSummary(summary)
				const exportedLine = preferenceRef.current.autoExport.enabled
					? m.batchFinishedExported({ count: String(counts.exported + counts.fallback) })
					: m.batchFinishedFiles({ count: String(runDone) })
				void notify(m.batchFinishedTitle(), exportedLine)
			}
			if (completedAny) {
				const finished = preferenceRef.current
				if (finished.soundOnFinish) new Audio(successSound).play()
				if (finished.focusOnFinish) {
					webview.getCurrentWebviewWindow().unminimize()
					webview.getCurrentWebviewWindow().setFocus()
				}
			}

			// A file enqueued while the loop was winding down would otherwise stay queued forever.
			if (!abortAllRef.current && jobsRef.current.some((job) => job.status === 'queued')) void runLoop()
		}
	}, [autoExportJob, commit, failPending, patch, persist, select, serializeProjectOperation, setErrorModal])

	const unexportedCount = jobs.filter((job) => job.status === 'done' && job.segments.length > 0 && !job.exported).length

	/** "Export all": catch up every finished job with nothing written, with the current settings. */
	const exportFinished = useCallback(async () => {
		const pending = jobsRef.current.filter((job) => job.status === 'done' && job.segments.length > 0 && !job.exported)
		const results: AutoExportResult[] = []
		for (const job of pending) {
			const result = await autoExportJob(job, job.segments)
			if (result) results.push(result)
		}
		if (results.length === 0) return
		const counts = summarizeResults(results)
		const folder = sharedFolder(results)
		toast.success(m.batchFinishedExported({ count: String(counts.exported + counts.fallback) }), {
			position: 'bottom-center',
			...(folder ? { action: { label: m.openFolder(), onClick: () => void openPath({ name: '', path: folder }) } } : {}),
		})
	}, [autoExportJob])

	const dismissBatchSummary = useCallback(() => setBatchSummary(null), [])

	const transcribeJob = useCallback(
		(jobId: string) => {
			const job = jobsRef.current.find((candidate) => candidate.id === jobId)
			if (!job?.hydrated || !job.savedPath || !job.path || !['done', 'error', 'cancelled'].includes(job.status) || job.segments.length > 0) return
			pinnedRef.current = true
			commit(jobsRef.current.map((candidate) => (candidate.id === jobId ? { ...candidate, status: 'queued', progress: 0, error: undefined } : candidate)))
			select(jobId)
			void runLoop()
		},
		[commit, runLoop, select],
	)

	const enqueue = useCallback(
		(files: EnqueueItem[]) => {
			const accepted = files.filter((file) => validPath(file.path.toLowerCase()))
			if (accepted.length === 0) {
				if (files.length > 0) toast.error(m.supportsFormats(), { position: 'bottom-center' })
				return
			}

			const created: Job[] = accepted.map((file) => ({
				id: nextJobId(),
				// A re-transcribed project keeps its own title: building it again would stack
				// another date onto it on every run.
				name: file.projectName ?? autoProjectName(file.name, file.source ?? 'file'),
				path: file.path,
				source: file.source ?? 'file',
				status: 'queued',
				progress: 0,
				segments: [],
				previous: file.previous,
				callSpeakers: file.previous?.callSpeakers,
				savedPath: file.savedPath,
			}))
			commit([...jobsRef.current, ...created])
			if (!selectedIdRef.current) select(created[0].id)
			void runLoop()
		},
		[commit, runLoop, select],
	)

	/** Load a saved transcript as the whole session: one finished job the done view can render. */
	const hydrate = useCallback(
		(record: TranscriptRecord, savedPath: string, audioPath?: string | null, source?: ProjectSource) => {
			// Opening an older Recent while a run is active remains disallowed. A recording finish is
			// different: its durable project must enter the session even if another job is running.
			if (runningRef.current && source !== 'record') return null
			const id = nextJobId()
			const job: Job = {
				id,
				name: record.name,
				// The project folder's own copy of the media, else the original path it came from.
				path: audioPath || record.sourcePath,
				source,
				status: 'done',
				progress: 100,
				segments: record.segments,
				savedPath,
				hydrated: true,
				summary: record.summary,
				thread: record.thread,
				speakerNames: record.speakerNames,
				callSpeakers: record.callSpeakers,
				slackCall: record.slackCall,
			}
			pinnedRef.current = true
			commit(runningRef.current ? [...jobsRef.current, job] : [job])
			select(job.id)
			return id
		},
		[commit, select],
	)

	/**
	 * Replace the text of one segment. The write back to the store is fire-and-forget for the same
	 * reason `persist` is: an unwritable file must not cost the user their edit on screen.
	 */
	const updateSegmentText = useCallback(
		(jobId: string, segmentIndex: number, text: string) => {
			const job = jobsRef.current.find((candidate) => candidate.id === jobId)
			const segment = job?.segments[segmentIndex]
			if (!job || !segment || segment.text === text) return
			const segments = job.segments.map((item, index) => (index === segmentIndex ? { ...item, text } : item))
			commit(jobsRef.current.map((candidate) => (candidate.id === jobId ? { ...candidate, segments } : candidate)))
			if (job.savedPath) void updateTranscriptSegments(job.savedPath, segments)
		},
		[commit],
	)

	const removeSegment = useCallback(
		(jobId: string, segmentIndex: number, count = 1) => {
			const job = jobsRef.current.find((candidate) => candidate.id === jobId)
			if (!job?.segments[segmentIndex] || count < 1) return
			const segments = job.segments.filter((_, index) => index < segmentIndex || index >= segmentIndex + count)
			commit(jobsRef.current.map((candidate) => (candidate.id === jobId ? { ...candidate, segments } : candidate)))
			if (job.savedPath) void updateTranscriptSegments(job.savedPath, segments)
		},
		[commit],
	)

	const fixSegments = useCallback(
		(jobId: string, fixes: Replacement[]) => {
			const { job } = target(jobId)
			if (!job) {
				void writeClosed(jobId, async (path) => {
					const record = await readTranscript(path)
					if (record) await updateTranscriptSegments(path, applyReplacements(record.segments, fixes))
				})
				return
			}
			const segments = applyReplacements(job.segments, fixes)
			if (segments.every((segment, index) => segment === job.segments[index])) return
			commit(jobsRef.current.map((candidate) => (candidate.id === job.id ? { ...candidate, segments } : candidate)))
			if (job.savedPath) void updateTranscriptSegments(job.savedPath, segments)
		},
		[commit, target, writeClosed],
	)

	const setSegmentSpeaker = useCallback(
		(jobId: string, segmentIndex: number, speaker: number) => {
			const job = jobsRef.current.find((candidate) => candidate.id === jobId)
			const segment = job?.segments[segmentIndex]
			if (!job || !segment || segment.speaker === speaker) return
			const segments = job.segments.map((item, index) => (index === segmentIndex ? { ...item, speaker } : item))
			commit(jobsRef.current.map((candidate) => (candidate.id === jobId ? { ...candidate, segments } : candidate)))
			if (job.savedPath) void updateTranscriptSegments(job.savedPath, segments)
		},
		[commit],
	)

	const renameJob = useCallback(
		async (jobId: string, name: string, from?: string) => {
			const next = name.trim()
			if (!next) return false
			const open = target(jobId).job
			if (!open) {
				let renamed = false
				await writeClosed(jobId, async (path) => {
					const record = await readTranscript(path)
					if (!record || (from !== undefined && record.name !== from)) return
					const entry = await renameTranscript(path, next)
					if (!entry) return
					savedPathsRef.current.set(jobId, entry.path)
					notifyTranscriptsChanged()
					renamed = true
				})
				return renamed
			}
			const id = open.id
			return serializeProjectOperation(id, async () => {
				const job = jobsRef.current.find((candidate) => candidate.id === id)
				if (!job || (from !== undefined && job.name !== from)) return false
				if (!job.savedPath) {
					patch(id, { name: next })
					return true
				}
				const renamed = await renameTranscript(job.savedPath, next)
				if (!renamed) return false
				const latest = jobsRef.current.find((candidate) => candidate.id === id)
				patch(id, {
					...(latest?.name === job.name || latest?.name === next ? { name: next } : {}),
					savedPath: renamed.path,
					path: renamed.mediaPath ?? job.path,
				})
				notifyTranscriptsChanged()
				return true
			})
		},
		[patch, serializeProjectOperation, target, writeClosed],
	)

	const previewJobName = useCallback((jobId: string, name: string) => patch(jobId, { name }), [patch])

	/** Same fire-and-forget write-back as the segment edits: the screen must not wait on the disk. */
	const setJobSummary = useCallback(
		(jobId: string, summary: string) => {
			const { job } = target(jobId)
			if (!job) return void writeClosed(jobId, (path) => updateTranscriptSummary(path, summary))
			if (job.summary === summary) return
			commit(jobsRef.current.map((candidate) => (candidate.id === job.id ? { ...candidate, summary } : candidate)))
			if (job.savedPath) void updateTranscriptSummary(job.savedPath, summary)
		},
		[commit, target, writeClosed],
	)

	const setJobThread = useCallback(
		(jobId: string, thread: AiThreadEntry[]) => {
			const { job } = target(jobId)
			if (!job) return void writeClosed(jobId, (path) => updateTranscriptThread(path, thread))
			commit(jobsRef.current.map((candidate) => (candidate.id === job.id ? { ...candidate, thread } : candidate)))
			if (job.savedPath) void updateTranscriptThread(job.savedPath, thread)
		},
		[commit, target, writeClosed],
	)

	const setSpeakerName = useCallback(
		(jobId: string, speaker: number, name: string) => {
			const job = jobsRef.current.find((candidate) => candidate.id === jobId)
			if (!job) return
			const next = name.trim()
			const speakerNames: SpeakerNames = { ...job.speakerNames }
			if (next) speakerNames[speaker] = next
			else delete speakerNames[speaker]
			if ((job.speakerNames?.[speaker] ?? '') === next) return
			commit(jobsRef.current.map((candidate) => (candidate.id === jobId ? { ...candidate, speakerNames } : candidate)))
			if (job.savedPath) void updateTranscriptSpeakerNames(job.savedPath, speakerNames)
		},
		[commit],
	)

	const setSpeakerLanguage = useCallback(
		async (jobId: string, speaker: number, language: string) => {
			const job = jobsRef.current.find((candidate) => candidate.id === jobId)
			if (!job) return
			const current = preferenceRef.current
			const name = job.speakerNames?.[speaker]?.trim()
			if (name) current.setSpeakerLanguages((languages) => ({ ...languages, [name]: language }))
			if (runningRef.current) {
				toast.warning(m.speakerLanguageBusy(), { position: 'bottom-center' })
				return
			}
			if (!current.modelPath) {
				toast.error(m.noModelSelected(), { position: 'bottom-center' })
				return
			}
			const toastId = toast.loading(m.speakerLanguageRunning(), { position: 'bottom-center' })
			const work = (async () => {
				await invoke('load_model', {
					modelPath: current.modelPath,
					gpuDevice: current.gpuDevice,
					noGpu: current.noGpu || gpuOutOfMemoryBefore(current.modelPath),
					unloadTimeoutMinutes: current.unloadTimeoutMinutes,
				})
				const options = {
					...withoutUnsupportedOptions(current.modelOptions, current.modelMetadata?.capabilities),
					...(await buildSharedOptions(current)),
				}
				const heard = await decodeSpeaker(job.path, job.segments, speaker, language, options)
				// Merged into the lines as they are now: an edit made while it decoded stays.
				const latest = jobsRef.current.find((candidate) => candidate.id === jobId)
				if (!latest) return
				const segments = withSpeakerLines(latest.segments, speaker, heard)
				commit(jobsRef.current.map((candidate) => (candidate.id === jobId ? { ...candidate, segments } : candidate)))
				if (latest.savedPath) void updateTranscriptSegments(latest.savedPath, segments)
			})()
			redecodeRef.current = work.catch(() => {})
			try {
				await work
				toast.dismiss(toastId)
			} catch (error) {
				toast.error(m.speakerLanguageFailed({ message: errorParts(error).message }), { id: toastId, position: 'bottom-center' })
			}
		},
		[commit],
	)

	const cancelCurrent = useCallback(() => {
		if (!activeIdRef.current) return
		abortCurrentRef.current = true
		setIsAborting(true)
		emit('abort_transcribe')
		answerLanguageQuestion(null)
	}, [answerLanguageQuestion])

	const cancelAll = useCallback(() => {
		abortAllRef.current = true
		abortCurrentRef.current = true
		setIsAborting(true)
		emit('abort_transcribe')
		answerLanguageQuestion(null)
		commit(jobsRef.current.map((job) => (job.status === 'queued' ? { ...job, status: 'cancelled' } : job)))
	}, [answerLanguageQuestion, commit])

	const reset = useCallback(() => {
		if (runningRef.current) cancelAll()
		pinnedRef.current = false
		commit([])
		select(null)
	}, [cancelAll, commit, select])

	const selectedJob = jobs.find((job) => job.id === selectedId) ?? null
	const hasResults = jobs.some((job) => job.segments.length > 0)

	return {
		jobs,
		activeId,
		selectedId,
		selectedJob,
		running,
		isAborting,
		hasResults,
		selectJob,
		liveJobId,
		enqueue,
		transcribeJob,
		hydrate,
		updateSegmentText,
		removeSegment,
		fixSegments,
		renameJob,
		previewJobName,
		setJobSummary,
		setJobThread,
		setSpeakerName,
		setSegmentSpeaker,
		setSpeakerLanguage,
		languageQuestion,
		answerLanguageQuestion,
		cancelCurrent,
		cancelAll,
		reset,
		batch,
		batchSummary,
		dismissBatchSummary,
		unexportedCount,
		exportFinished,
	}
}
