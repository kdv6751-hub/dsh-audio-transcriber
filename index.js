import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import { promises as fsp } from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { fileURLToPath } from 'node:url'

export const name = 'audio-transcriber'
export const inject = ['tools', 'commands']

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const WORKER = path.join(__dirname, 'lib', 'worker.py')
const POSTPROCESS = path.join(__dirname, 'lib', 'postprocess.py')
const TEMPLATES_DIR = path.join(__dirname, 'templates')
const BUILTIN_TEMPLATES = { meeting: 'meeting.md', call: 'call.md', interview: 'interview.md' }

const DEFAULTS = {
  model: 'Systran/faster-whisper-large-v3',
  mlxModel: 'mlx-community/whisper-large-v3-mlx',
  backend: 'auto',
  language: 'ru',
  numSpeakers: 0,
  clusterThreshold: 0,
  computeType: 'int8',
  cpuThreads: 8,
  python: 'python3',
  runtimeDir: '',
  summaryTemplate: 'meeting',
  summaryMode: 'llm',
  llmModel: 'qwen3.5:4b-64k',
  llmUrl: 'http://127.0.0.1:11434',
  llmTimeout: 240,
  llmMaxChars: 70000,
  includeTranscript: true,
  includeTimestamps: false,
  voiceNames: {},
}

const SEG_URL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2'
const EMBED_URL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'

function expandHome(p) {
  if (!p) return p
  if (p === '~') return os.homedir()
  if (p.startsWith('~/') || p.startsWith('~' + path.sep)) return path.join(os.homedir(), p.slice(2))
  return p
}

function runtimeDirOf(cfg) {
  if (cfg.runtimeDir && String(cfg.runtimeDir).trim()) return path.resolve(expandHome(String(cfg.runtimeDir).trim()))
  const home = process.env.DSH_HOME || path.join(os.homedir(), '.dsh')
  return path.join(home, 'audio-transcriber')
}

function jobFilePath(rt, token) {
  const value = String(token || '').trim()
  if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value)) throw new Error('Некорректный идентификатор задания jobToken')
  return path.join(rt, 'jobs', value + '.json')
}

async function loadEditState(rt, token) {
  const file = jobFilePath(rt, token)
  let raw
  try { raw = await fsp.readFile(file, 'utf8') } catch { throw new Error('Задание транскрибации не найдено или срок его хранения истёк. Запустите распознавание заново.') }
  let state
  try { state = JSON.parse(raw) } catch { throw new Error('Файл состояния задания повреждён') }
  if (!state || typeof state !== 'object' || !state.markdownPath || !Array.isArray(state.segments)) throw new Error('Файл состояния задания имеет неверный формат')
  return state
}

async function saveEditState(rt, state) {
  const jobs = path.join(rt, 'jobs')
  await fsp.mkdir(jobs, { recursive: true })
  const token = randomUUID()
  const file = jobFilePath(rt, token)
  const tmp = file + '.tmp-' + process.pid + '-' + Date.now()
  await fsp.writeFile(tmp, JSON.stringify(state), 'utf8')
  await fsp.rename(tmp, file)
  try {
    const cutoff = Date.now() - 14 * 24 * 60 * 60 * 1000
    const names = await fsp.readdir(jobs)
    await Promise.all(names.filter((n) => /^[0-9a-f-]{36}\.json$/i.test(n)).map(async (n) => {
      const p = path.join(jobs, n)
      try { const st = await fsp.stat(p); if (st.mtimeMs < cutoff) await fsp.rm(p, { force: true }) } catch {}
    }))
  } catch {}
  return token
}

function reviewInfo(token, state) {
  const durations = new Map((state.voices || []).map((v) => [Number(v.id), Number(v.seconds) || 0]))
  const base = state.baseLabels || {}
  const rawGroups = Array.isArray(state.groups) && state.groups.length
    ? state.groups
    : Object.keys(base).map((k) => ({ id: Number(k), name: '', label: base[k], members: [Number(k)] }))
  const groups = rawGroups.map((g) => ({
    id: Number(g.id),
    name: String(g.name || ''),
    label: String(g.label || g.name || base[g.id] || ('Голос ' + g.id)),
    members: (Array.isArray(g.members) ? g.members : [g.id]).map(Number),
  })).sort((a, b) => a.id - b.id)
  const voices = groups.map((g) => ({
    id: g.id,
    name: g.label,
    seconds: Math.round(g.members.reduce((sum, id) => sum + (durations.get(id) || 0), 0) * 10) / 10,
    members: g.members,
  }))
  return {
    jobToken: token,
    markdownPath: String(state.markdownPath),
    title: String(state.title || ''),
    durationSeconds: Number(state.duration || 0),
    language: String(state.detectedLang || 'unknown'),
    summaryMode: String(state.summaryMode || 'none'),
    summaryModel: String(state.summaryModel || ''),
    includeTranscript: state.includeTranscript !== false,
    includeTimestamps: state.includeTimestamps !== false,
    backend: String(state.backendLabel || ''),
    warnings: (state.warnings || []).map(String),
    baseLabels: Object.assign({}, base),
    originalVoices: (state.voices || []).map((v) => ({
      id: Number(v.id),
      seconds: Number(v.seconds) || 0,
      label: String(base[Number(v.id)] || ('Голос ' + v.id)),
    })).sort((a, b) => a.id - b.id),
    voices,
    groups,
    segments: state.segments.map((s) => ({
      start: Number(s.start) || 0,
      end: Number(s.end) || 0,
      voiceId: Number(s.voiceId) || 0,
      text: String(s.text || ''),
    })),
  }
}

function errorText(e) {
  return String(e && e.message ? e.message : e)
}

function boolOption(value, fallback, label) {
  if (value === undefined || value === null || value === '') return Boolean(fallback)
  if (typeof value === 'boolean') return value
  if (typeof value === 'number') return value !== 0
  const text = String(value).trim().toLowerCase()
  if (['1', 'true', 'yes', 'on', 'да', 'вкл'].includes(text)) return true
  if (['0', 'false', 'no', 'off', 'нет', 'выкл'].includes(text)) return false
  throw new Error('Параметр ' + label + ' должен быть true или false')
}

function runProcess(cmd, args, opts = {}) {
  return new Promise((resolve, reject) => {
    let child
    try {
      child = spawn(cmd, args, { cwd: opts.cwd, env: opts.env || process.env, stdio: ['ignore', 'pipe', 'pipe'] })
    } catch (e) {
      reject(e)
      return
    }
    let out = ''
    let err = ''
    const CAP = 40000
    child.stdout.on('data', (d) => { out = (out + String(d)).slice(-CAP) })
    child.stderr.on('data', (d) => { err = (err + String(d)).slice(-CAP) })
    let settled = false
    const cleanup = () => { if (opts.signal) opts.signal.removeEventListener('abort', onAbort) }
    const done = (fn, v) => { if (settled) return; settled = true; cleanup(); fn(v) }
    const onAbort = () => {
      try { child.kill('SIGTERM') } catch {}
      const timer = setTimeout(() => { try { child.kill('SIGKILL') } catch {} }, 2000)
      if (timer.unref) timer.unref()
    }
    if (opts.signal) {
      if (opts.signal.aborted) onAbort()
      else opts.signal.addEventListener('abort', onAbort, { once: true })
    }
    child.on('error', (e) => done(reject, new Error(cmd + ': ' + e.message)))
    child.on('close', (code, signal) => {
      if (opts.signal && opts.signal.aborted) return done(reject, new Error('Операция отменена (aborted)'))
      if (code === 0) return done(resolve, { stdout: out, stderr: err })
      const tail = (err || out).trim().slice(-4000)
      done(reject, new Error(cmd + ' завершился с кодом ' + code + (signal ? ' (' + signal + ')' : '') + (tail ? '\n' + tail : '')))
    })
  })
}

async function downloadFile(url, dest, signal) {
  await fsp.mkdir(path.dirname(dest), { recursive: true })
  const tmp = dest + '.part-' + process.pid + '-' + Date.now()
  try {
    await runProcess('curl', ['-fSL', '--retry', '3', '--retry-delay', '2', '-o', tmp, url], { signal })
    await fsp.rename(tmp, dest)
  } finally {
    await fsp.rm(tmp, { force: true }).catch(() => {})
  }
}

async function ensureDiarizationModels(rt, signal, onLog) {
  const dir = path.join(rt, 'models', 'diar')
  await fsp.mkdir(dir, { recursive: true })
  const segDir = path.join(dir, 'sherpa-onnx-pyannote-segmentation-3-0')
  const segModel = path.join(segDir, 'model.onnx')
  if (!fs.existsSync(segModel)) {
    onLog('Скачивание модели сегментации речи (pyannote-segmentation-3.0, ~7 МБ)...')
    const archive = path.join(dir, 'sherpa-onnx-pyannote-segmentation-3-0.tar.bz2')
    await downloadFile(SEG_URL, archive, signal)
    await runProcess('tar', ['xjf', archive, '-C', dir], { signal })
    await fsp.rm(archive, { force: true })
    if (!fs.existsSync(segModel)) throw new Error('Модель сегментации не найдена после распаковки: ' + segModel)
  }
  const embedModel = path.join(dir, 'campplus.onnx')
  let ok = false
  if (fs.existsSync(embedModel)) {
    try { ok = fs.statSync(embedModel).size > 5000000 } catch { ok = false }
  }
  if (!ok) {
    onLog('Скачивание модели распознавания голосов (CAM++, ~28 МБ)...')
    await downloadFile(EMBED_URL, embedModel, signal)
  }
  return { segModel, embedModel }
}

async function ensurePython(rt, cfg, signal, onLog) {
  const venv = path.join(rt, 'venv')
  const py = path.join(venv, 'bin', 'python')
  if (!fs.existsSync(py)) {
    onLog('Первый запуск: создание Python-окружения в ' + venv + ' ...')
    await runProcess(cfg.python || 'python3', ['-m', 'venv', venv], { signal })
  }
  const marker = path.join(venv, '.audio-transcriber-deps-v2')
  if (!fs.existsSync(marker)) {
    let baseOk = false
    try { await runProcess(py, ['-c', 'import faster_whisper, sherpa_onnx, numpy'], { signal }) ; baseOk = true } catch { baseOk = false }
    if (!baseOk) {
      onLog('Установка Python-зависимостей (faster-whisper, sherpa-onnx, numpy)...')
      await runProcess(py, ['-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--only-binary=:all:', 'faster-whisper', 'sherpa-onnx', 'numpy'], { signal })
    }
    if (process.platform === 'darwin' && process.arch === 'arm64') {
      let mlxOk = false
      try { await runProcess(py, ['-c', 'import mlx_whisper'], { signal }); mlxOk = true } catch { mlxOk = false }
      if (!mlxOk) {
        onLog('Установка MLX Whisper для Apple Silicon (mlx-whisper, mlx)...')
        try {
          await runProcess(py, ['-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', 'mlx-whisper'], { signal })
        } catch (e) {
          onLog('MLX Whisper не установлен: ' + errorText(e).slice(0, 500) + ' — будет использован faster-whisper на CPU.')
        }
      }
    }
    await fsp.writeFile(marker, new Date().toISOString())
  }
  return py
}

async function convertToWav16k(input, wavOut, signal) {
  await fsp.mkdir(path.dirname(wavOut), { recursive: true })
  let firstError
  try {
    await runProcess('afconvert', ['-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', input, wavOut], { signal })
    return
  } catch (e) {
    firstError = e
  }
  try {
    await runProcess('ffmpeg', ['-y', '-i', input, '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', wavOut], { signal })
    return
  } catch (e) {
    throw new Error('Не удалось декодировать аудиофайл. Нужен afconvert (macOS) или ffmpeg в PATH.\n' + String(firstError || '').slice(0, 500) + '\n' + String(e).slice(0, 500))
  }
}

async function uniquePath(p) {
  if (!fs.existsSync(p)) return p
  const ext = path.extname(p)
  const base = p.slice(0, p.length - ext.length)
  for (let i = 2; i < 1000; i++) {
    const q = base + ' (' + i + ')' + ext
    if (!fs.existsSync(q)) return q
  }
  return base + ' (' + Date.now() + ')' + ext
}

function normalizeVoiceNames(value) {
  const out = {}
  let entries = []
  if (Array.isArray(value)) entries = value.map((v, i) => [String(i + 1), v])
  else if (value && typeof value === 'object') entries = Object.entries(value)
  for (const [k, v] of entries) {
    const key = String(k).trim()
    const name = typeof v === 'string' ? v.trim() : ''
    if (/^\d+$/.test(key) && name) out[key] = name.slice(0, 80)
  }
  return out
}

async function resolveTemplate(cfg, requested, cwd) {
  const raw = requested === undefined || requested === null ? (cfg.summaryTemplate ?? DEFAULTS.summaryTemplate) : requested
  const value = String(raw).trim()
  if (!value || ['none', 'off', 'no', 'нет', 'без выжимки'].includes(value.toLowerCase())) return { id: 'none', path: '' }
  const lower = value.toLowerCase()
  if (BUILTIN_TEMPLATES[lower]) {
    const p = path.join(TEMPLATES_DIR, BUILTIN_TEMPLATES[lower])
    if (!fs.existsSync(p)) throw new Error('Встроенный шаблон выжимки не найден: ' + p)
    return { id: lower, path: p }
  }
  const expanded = expandHome(value)
  let candidate = path.isAbsolute(expanded) ? expanded : path.resolve(cwd, expanded)
  let st = null
  try { st = await fsp.stat(candidate) } catch { st = null }
  if ((!st || !st.isFile()) && !candidate.toLowerCase().endsWith('.md')) {
    candidate += '.md'
    try { st = await fsp.stat(candidate) } catch { st = null }
  }
  if (st && st.isFile()) return { id: path.basename(candidate).replace(/\.md$/i, ''), path: candidate }
  const runtimeCandidate = path.join(runtimeDirOf(cfg), 'templates', value.toLowerCase().endsWith('.md') ? value : value + '.md')
  try { const rs = await fsp.stat(runtimeCandidate); if (rs.isFile()) return { id: path.basename(runtimeCandidate).replace(/\.md$/i, ''), path: runtimeCandidate } } catch {}
  throw new Error('Шаблон выжимки не найден: ' + value + '. Доступны встроенные шаблоны: meeting, call, interview, none — или укажите путь к .md-файлу.')
}

async function resolveWorkingDirectory(ctx, agent, signal) {
  let cwd = process.cwd()
  try {
    const wd = ctx.get ? ctx.get('workingDirectory') : undefined
    if (wd && agent && typeof wd.ensure === 'function') cwd = await wd.ensure(agent, signal)
  } catch {}
  return cwd
}

function formatResultText(value) {
  const voiceList = (value.voices || []).map((v) => v.name + ' — ' + Math.round(v.seconds) + ' с').join(', ')
  const mode = value.summaryMode || 'none'
  const summaryMethod = mode === 'llm'
    ? 'умная, локальная модель ' + (value.summaryModel || 'Qwen')
    : mode === 'extractive'
      ? 'по ключевым словам'
      : 'режим не определён'
  const lines = [
    'Транскрибация готова: ' + value.markdownPath,
    'Длительность: ' + Math.round(value.durationSeconds) + ' с; язык: ' + value.language + '; голосов: ' + (value.voices ? value.voices.length : 0) + '; сегментов: ' + value.segments + '.',
    'Бэкенд: ' + (value.backend || 'неизвестен') + '.',
    voiceList ? 'Голоса: ' + voiceList + '.' : '',
    value.summaryTemplate && value.summaryTemplate !== 'none' ? 'Выжимка добавлена по шаблону: ' + value.summaryTemplate + ' (' + summaryMethod + ').' : 'Шаблон выжимки не выбран.',
    'В файл включено: ' + (value.includeTranscript ? ('выжимка и расшифровка' + (value.includeTimestamps ? ' с таймкодами' : ' без таймкодов')) : ('только краткая выжимка' + (value.includeTimestamps ? ' с таймкодами' : ''))) + '.',
    value.warnings && value.warnings.length ? 'Предупреждения: ' + value.warnings.join(' ') : '',
  ].filter(Boolean)
  return lines.join('\n')
}

async function transcribeCore(ctx, cfg, rawArgs, agent, signal) {
  const args = rawArgs || {}
  const cwd = await resolveWorkingDirectory(ctx, agent, signal)
  if (typeof args.path !== 'string' || !args.path.trim()) throw new Error('Параметр path должен быть непустой строкой')
  const input = path.resolve(cwd, expandHome(args.path.trim()))
  let st
  try { st = await fsp.stat(input) } catch { st = null }
  if (!st || !st.isFile()) throw new Error('Аудиофайл не найден: ' + input)

  const requestedTemplate = args.summary_template !== undefined ? args.summary_template : args.summaryTemplate
  const template = await resolveTemplate(cfg, requestedTemplate, cwd)
  const requestedSummaryMode = args.summary_mode !== undefined ? args.summary_mode : (args.summaryMode !== undefined ? args.summaryMode : cfg.summaryMode)
  const summaryMode = String(requestedSummaryMode || DEFAULTS.summaryMode).trim().toLowerCase()
  if (!['llm', 'extractive'].includes(summaryMode)) throw new Error('Параметр summary_mode должен быть llm или extractive')
  const requestedIncludeTranscript = args.include_transcript !== undefined ? args.include_transcript : (args.includeTranscript !== undefined ? args.includeTranscript : cfg.includeTranscript)
  const includeTranscript = boolOption(requestedIncludeTranscript, DEFAULTS.includeTranscript, 'include_transcript')
  const requestedIncludeTimestamps = args.include_timestamps !== undefined ? args.include_timestamps : (args.includeTimestamps !== undefined ? args.includeTimestamps : cfg.includeTimestamps)
  const includeTimestamps = boolOption(requestedIncludeTimestamps, DEFAULTS.includeTimestamps, 'include_timestamps')
  const llmModel = String(cfg.llmModel || DEFAULTS.llmModel).trim() || DEFAULTS.llmModel
  const llmUrl = String(cfg.llmUrl || DEFAULTS.llmUrl).trim() || DEFAULTS.llmUrl
  const llmTimeout = Number.isFinite(Number(cfg.llmTimeout)) && Number(cfg.llmTimeout) > 0 ? Number(cfg.llmTimeout) : DEFAULTS.llmTimeout
  const llmMaxChars = Number.isFinite(Number(cfg.llmMaxChars)) && Number(cfg.llmMaxChars) > 0 ? Math.floor(Number(cfg.llmMaxChars)) : DEFAULTS.llmMaxChars
  const voiceNames = normalizeVoiceNames(args.voice_names !== undefined ? args.voice_names : (args.voiceNames !== undefined ? args.voiceNames : cfg.voiceNames))
  const backend = typeof args.backend === 'string' && args.backend.trim() ? args.backend.trim() : String(cfg.backend || DEFAULTS.backend)
  if (!['auto', 'mlx', 'faster-whisper'].includes(backend)) throw new Error('Параметр backend должен быть auto, mlx или faster-whisper')
  if (backend === 'mlx' && !(process.platform === 'darwin' && process.arch === 'arm64')) throw new Error('MLX-бэкенд доступен только на Apple Silicon (macOS arm64)')

  const rt = runtimeDirOf(cfg)
  await fsp.mkdir(rt, { recursive: true })
  const tmpDir = path.join(rt, 'tmp')
  await fsp.mkdir(tmpDir, { recursive: true })
  const stamp = process.pid + '-' + Date.now()
  const wavPath = path.join(tmpDir, 'audio-' + stamp + '.wav')
  const resultPath = path.join(tmpDir, 'result-' + stamp + '.json')

  const sourceForName = typeof args.sourceName === 'string' && args.sourceName.trim() ? args.sourceName.trim() : input
  const stem = path.basename(sourceForName, path.extname(sourceForName)) || 'audio'
  let outPath
  if (typeof args.output === 'string' && args.output.trim()) {
    outPath = path.resolve(cwd, expandHome(args.output.trim()))
    if (!outPath.toLowerCase().endsWith('.md')) outPath += '.md'
    await fsp.mkdir(path.dirname(outPath), { recursive: true })
  } else {
    outPath = await uniquePath(path.join(cwd, 'transcripts', stem + ' — транскрибация.md'))
    await fsp.mkdir(path.dirname(outPath), { recursive: true })
  }

  const onLog = (msg) => { if (process.env.DSH_AUDIO_TRANSCRIBER_DEBUG) process.stderr.write('[audio-transcriber] ' + msg + '\n') }

  try {
    onLog('Подготовка окружения: ' + rt)
    const py = await ensurePython(rt, cfg, signal, onLog)
    const { segModel, embedModel } = await ensureDiarizationModels(rt, signal, onLog)
    onLog('Конвертация аудио в WAV 16 кГц...')
    await convertToWav16k(input, wavPath, signal)

    const language = typeof args.language === 'string' && args.language.trim() ? args.language.trim() : cfg.language
    const requestedNum = args.num_speakers !== undefined ? args.num_speakers : args.numSpeakers
    const numSpeakers = Number.isInteger(requestedNum) && requestedNum > 0 ? requestedNum : (Number(cfg.numSpeakers) > 0 ? Math.floor(Number(cfg.numSpeakers)) : 0)
    const threshold = Number.isFinite(Number(cfg.clusterThreshold)) ? Math.max(0, Number(cfg.clusterThreshold)) : 0
    const threads = Number.isFinite(Number(cfg.cpuThreads)) && Number(cfg.cpuThreads) > 0 ? Math.floor(Number(cfg.cpuThreads)) : 8
    const model = String(cfg.model || DEFAULTS.model)
    const mlxModel = String(cfg.mlxModel || DEFAULTS.mlxModel)
    const wargs = [
      WORKER,
      '--wav', wavPath,
      '--output', outPath,
      '--result', resultPath,
      '--seg-model', segModel,
      '--embed-model', embedModel,
      '--model', model,
      '--mlx-model', mlxModel,
      '--backend', backend,
      '--language', String(language || 'ru'),
      '--num-speakers', String(numSpeakers),
      '--threshold', String(threshold),
      '--compute-type', String(cfg.computeType || 'int8'),
      '--cpu-threads', String(threads),
      '--source-name', stem,
      '--voice-names', JSON.stringify(voiceNames),
      '--template-file', template.path,
      '--summary-mode', summaryMode,
      '--llm-model', llmModel,
      '--llm-url', llmUrl,
      '--llm-timeout', String(llmTimeout),
      '--llm-max-chars', String(llmMaxChars),
      '--include-transcript', includeTranscript ? 'true' : 'false',
      '--include-timestamps', includeTimestamps ? 'true' : 'false',
    ]
    if (typeof args.context === 'string' && args.context.trim()) wargs.push('--prompt', args.context.trim())

    onLog('Запуск распознавания (backend ' + backend + ')...')
    const env = Object.assign({}, process.env, {
      HF_HOME: path.join(rt, 'hf-cache'),
      HF_HUB_DISABLE_TELEMETRY: '1',
      PYTHONUNBUFFERED: '1',
    })
    try {
      await runProcess(py, wargs, { env, signal })
    } catch (e) {
      throw new Error('Ошибка распознавания: ' + errorText(e))
    }
    if (!fs.existsSync(resultPath)) throw new Error('Распознавание завершилось без файла результата: ' + resultPath)
    const result = JSON.parse(await fsp.readFile(resultPath, 'utf8'))
    if (!fs.existsSync(outPath)) throw new Error('Markdown-файл не был создан: ' + outPath)
    let jobToken = ''
    if (result.editState && typeof result.editState === 'object') {
      jobToken = await saveEditState(rt, result.editState)
    }
    return {
      jobToken,
      markdownPath: outPath,
      title: String(result.title || stem),
      durationSeconds: Number(result.durationSeconds || 0),
      language: String(result.language || language || 'unknown'),
      backend: String(result.backend || backend),
      voices: Array.isArray(result.voices) ? result.voices.map((v) => ({ name: String(v.name), seconds: Number(v.seconds) || 0 })) : [],
      voiceNames,
      summaryTemplate: template.id === 'none' ? 'none' : String(template.id || result.summaryTemplate || 'none'),
      summaryMode: String(result.summaryMode || 'none'),
      summaryModel: String(result.summaryModel || ''),
      includeTranscript,
      includeTimestamps,
      segments: Number(result.segments) || 0,
      warnings: Array.isArray(result.warnings) ? result.warnings.map(String) : [],
    }
  } finally {
    await fsp.rm(wavPath, { force: true }).catch(() => {})
    await fsp.rm(resultPath, { force: true }).catch(() => {})
  }
}

async function voiceEditCore(ctx, cfg, rawArgs, agent, signal) {
  const args = rawArgs || {}
  const action = String(args.action || 'get').trim().toLowerCase()
  if (!['get', 'apply'].includes(action)) throw new Error('Параметр action должен быть get или apply')
  const rt = runtimeDirOf(cfg)
  const token = String(args.jobToken || '').trim()
  const statePath = jobFilePath(rt, token)
  let state = await loadEditState(rt, token)
  if (action === 'get') return reviewInfo(token, state)
  if (!Array.isArray(args.groups)) throw new Error('Параметр groups должен быть массивом голосов')
  const tmpDir = path.join(rt, 'tmp')
  await fsp.mkdir(tmpDir, { recursive: true })
  const stamp = process.pid + '-' + Date.now()
  const requestPath = path.join(tmpDir, 'voices-request-' + stamp + '.json')
  const resultPath = path.join(tmpDir, 'voices-result-' + stamp + '.json')
  try {
    const py = await ensurePython(rt, cfg, signal, () => {})
    await fsp.writeFile(requestPath, JSON.stringify({ groups: args.groups }), 'utf8')
    try {
      await runProcess(py, [POSTPROCESS, statePath, requestPath, resultPath], { signal })
    } catch (e) {
      throw new Error('Не удалось обновить расшифровку: ' + errorText(e))
    }
    if (!fs.existsSync(resultPath)) throw new Error('Обновление завершилось без результата')
    const applied = JSON.parse(await fsp.readFile(resultPath, 'utf8'))
    state = await loadEditState(rt, token)
    return Object.assign(reviewInfo(token, state), { applied: true, markdownPath: String(applied.markdownPath || state.markdownPath) })
  } finally {
    await fsp.rm(requestPath, { force: true }).catch(() => {})
    await fsp.rm(resultPath, { force: true }).catch(() => {})
  }
}

function parseCommandArgs(rawInput) {
  const raw = String(rawInput || '').trim()
  if (!raw) return {}
  let parsed
  try { parsed = JSON.parse(raw) } catch { throw new Error('Аргументы /transcribe должны быть JSON-объектом, например {"summaryTemplate":"meeting"}') }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Аргументы /transcribe должны быть JSON-объектом')
  return parsed
}

export function apply(ctx, config) {
  const cfg = Object.assign({}, DEFAULTS, config && typeof config === 'object' ? config : {})

  const tool = {
    name: 'transcribe_audio',
    description: 'Локально транскрибирует аудиозапись (собрание, звонок, интервью), разделяет речь по голосам и сохраняет Markdown с автоматической выжимкой. '
      + 'Поддерживает привязку имён к голосам (voice_names: {"1":"Имя"}), шаблоны выжимки (summary_template: meeting, call, interview, none или путь к .md), а на Apple Silicon автоматически использует быстрый MLX Whisper (backend: auto|mlx|faster-whisper). '
      + 'По умолчанию смысловую выжимку готовит локальная модель Qwen через Ollama (summary_mode: llm); при её недоступности автоматически используется выжимка по ключевым словам (summary_mode: extractive). '
      + 'Расшифровку (include_transcript) и таймкоды (include_timestamps) можно включать независимо; по умолчанию расшифровка включена, таймкоды выключены. Если выключены оба — в файле остаётся только краткая выжимка. '
      + 'Звук никуда не отправляется, всё работает локально. Проверяй имена, номера и поручения в готовом Markdown.',
    parameters: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Путь к аудиофайлу (m4a, wav, mp3 и др.; абсолютный или относительно рабочей папки сессии).' },
        language: { type: 'string', description: 'Код языка речи (например, ru, en) или auto для автоопределения. По умолчанию из настроек плагина (ru).' },
        num_speakers: { type: 'integer', description: 'Известное число говорящих; 0 или не указывать — определить автоматически.' },
        output: { type: 'string', description: 'Путь к итоговому Markdown-файлу (абсолютный или относительно рабочей папки). По умолчанию — transcripts/<имя аудио> — транскрибация.md.' },
        context: { type: 'string', description: 'Необязательная подсказка-контекст для распознавания: имена, названия систем, специфические термины.' },
        voice_names: { type: 'object', additionalProperties: true, description: 'Имена для голосов, например {"1":"Иван","2":"Мария"}. Номер голоса — порядок первого появления в записи.' },
        summary_template: { type: 'string', description: 'Шаблон автоматической выжимки: meeting, call, interview, none или путь к пользовательскому .md-шаблону. По умолчанию из настроек плагина.' },
        summary_mode: { type: 'string', enum: ['llm', 'extractive'], description: 'Способ выжимки: llm — смысловая выжимка локальной Qwen через Ollama (по умолчанию); extractive — быстрая выжимка по ключевым словам без языковой модели. При недоступности модели llm автоматически откатывается на extractive.' },
        include_transcript: { type: 'boolean', description: 'Включать в Markdown полную расшифровку и таблицу голосов (по умолчанию true). Если false, в файле остаётся только выжимка (и служебная шапка).' },
        include_timestamps: { type: 'boolean', description: 'Включать таймкоды: раздел реплик с таймкодами и отметки времени в выжимке (по умолчанию false). Если расшифровка включена, а таймкоды выключены, текст сохраняется по голосам без таймкодов.' },
        backend: { type: 'string', enum: ['auto', 'mlx', 'faster-whisper'], description: 'Бэкенд распознавания. auto использует MLX Whisper на Apple Silicon и faster-whisper на CPU ' + "(или если MLX недоступен)" + '.' },
      },
      required: ['path'],
      additionalProperties: false,
    },
    output: {
      schema: {
        type: 'object',
        properties: {
          jobToken: { type: 'string' },
          markdownPath: { type: 'string' },
          title: { type: 'string' },
          durationSeconds: { type: 'number' },
          language: { type: 'string' },
          backend: { type: 'string' },
          voices: { type: 'array', items: { type: 'object', properties: { name: { type: 'string' }, seconds: { type: 'number' } }, required: ['name', 'seconds'], additionalProperties: false } },
          voiceNames: { type: 'object', additionalProperties: true },
          summaryTemplate: { type: 'string' },
          summaryMode: { type: 'string', enum: ['llm', 'extractive', 'none'] },
          summaryModel: { type: 'string' },
          includeTranscript: { type: 'boolean' },
          includeTimestamps: { type: 'boolean' },
          segments: { type: 'integer' },
          warnings: { type: 'array', items: { type: 'string' } },
        },
        required: ['jobToken', 'markdownPath', 'title', 'durationSeconds', 'language', 'backend', 'voices', 'voiceNames', 'summaryTemplate', 'summaryMode', 'summaryModel', 'includeTranscript', 'includeTimestamps', 'segments', 'warnings'],
        additionalProperties: false,
      },
      render(args, value) {
        return [{ type: 'text', text: formatResultText(value) }]
      },
    },
    async execute(args, exec) {
      return transcribeCore(ctx, cfg, args, exec && exec.agent, exec && exec.signal)
    },
  }

  ctx.tools.register(tool)

  ctx.commands.register({
    definitionId: 'dsh-audio-transcriber',
    name: 'transcribe',
    description: 'Транскрибировать прикреплённый аудиофайл локально (голоса, имена, переключатели расшифровки и таймкодов, умная выжимка Qwen или по ключевым словам, MLX)',
    input: { hint: '{"summaryTemplate":"meeting","summaryMode":"llm","includeTranscript":true,"includeTimestamps":false}', attachments: true },
    recordInput: false,
    async handler(inv) {
      try {
        const files = (inv.attachments || []).filter((b) => b && b.type === 'file')
        if (!files.length) return { kind: 'error', text: 'Прикрепите аудиофайл к команде /transcribe (кнопка «Аудио» ниже или вложение в поле ввода).' }
        const block = files[0]
        const att = block.attachment
        const svc = ctx.get ? ctx.get('attachments') : undefined
        const hostPath = svc && typeof svc.fileHostPath === 'function' ? svc.fileHostPath(att) : undefined
        if (!hostPath) return { kind: 'error', text: 'Не удалось получить путь к прикреплённому файлу.' }
        const opts = parseCommandArgs(inv.rawInput)
        const result = await transcribeCore(ctx, cfg, Object.assign({}, opts, { path: hostPath, sourceName: att && att.name ? att.name : undefined }), inv.agent, inv.signal)
        if (opts.client === true) {
          return { kind: 'success', text: JSON.stringify({ ok: true, text: formatResultText(result), jobToken: result.jobToken || '' }) }
        }
        return { kind: 'success', text: formatResultText(result) }
      } catch (e) {
        return { kind: 'error', text: 'Ошибка транскрибации: ' + errorText(e) }
      }
    },
  })

  ctx.commands.register({
    definitionId: 'dsh-audio-transcriber-voices',
    name: 'transcribe-voices',
    description: 'Служебная команда плагина аудиотранскрибации: получить голоса и реплики для ревью или применить имена и объединение голосов',
    input: { hint: '{"action":"get","jobToken":"..."}', attachments: false },
    recordInput: false,
    async handler(inv) {
      try {
        const args = parseCommandArgs(inv.rawInput)
        const result = await voiceEditCore(ctx, cfg, args, inv.agent, inv.signal)
        return { kind: 'success', text: JSON.stringify({ ok: true, data: result }) }
      } catch (e) {
        return { kind: 'error', text: JSON.stringify({ ok: false, error: errorText(e) }) }
      }
    },
  })
}
