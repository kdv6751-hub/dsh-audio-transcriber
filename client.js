window.__ModuleLoader__.load({
  id: 'dsh-audio-transcriber-kdv',
  factory(require) {
    const React = require('react');
    const ReactDOM = require('react-dom');
    const h = React.createElement;
    const { useState, useRef, useEffect } = React;

    const STRINGS = {
      ru: {
        pill: 'Аудио → текст',
        pillTitle: 'Транскрибировать аудиозапись локально',
        title: 'Транскрибация аудио',
        subtitle: 'Локально: распознавание речи, разделение по голосам и выжимка. Аудио никуда не отправляется.',
        file: 'Аудиофайл',
        choose: 'Выбрать файл',
        noFile: 'Файл не выбран (m4a, mp3, wav, ogg, flac, aac, mp4, mov)',
        voices: 'Число говорящих (необязательно)',
        voicesAuto: 'Определить автоматически',
        voiceN: 'Голос {n}',
        voicePlaceholder: 'Имя (необязательно)',
        voiceHint: 'Если число участников известно, укажите его для разделения голосов. Имена и объединение голосов можно настроить сразу после расшифровки.',
        template: 'Шаблон выжимки',
        summaryMode: 'Способ выжимки',
        summaryLlm: 'Умная — локальная Qwen3.5 4B (по умолчанию)',
        summaryExtractive: 'По ключевым словам (без языковой модели)',
        summaryHint: 'Qwen работает локально через Ollama; если модель недоступна, выжимка автоматически будет сделана по ключевым словам.',
        outputOptions: 'Что включить в файл',
        includeTranscript: 'Расшифровка',
        includeTranscriptHint: 'Полный текст реплик и таблица голосов. Если выключить оба переключателя, в файле останется только краткая выжимка.',
        includeTimestamps: 'Таймкоды',
        includeTimestampsHint: 'Отметки времени в выжимке и раздел реплик с таймкодами. Без таймкодов расшифровка сохраняется по голосам.',
        tMeeting: 'Совещание (решения, поручения, сроки)',
        tCall: 'Звонок (договорённости, контакты)',
        tInterview: 'Интервью (вопросы и ответы, темы)',
        tNone: 'Без шаблона (оставить заглушку)',
        context: 'Контекст и термины (необязательно)',
        contextPlaceholder: 'Например: имена участников, названия объектов, аббревиатуры, специфические слова',
        start: 'Транскрибировать',
        cancel: 'Отмена',
        close: 'Закрыть',
        uploading: 'Загрузка файла в сессию…',
        processing: 'Идёт обработка: распознавание речи и диалектов голосов. Это может занять несколько минут…',
        uploadError: 'Не удалось загрузить файл',
        chooseError: 'Сначала выберите аудиофайл',
        failed: 'Ошибка транскрибации',
        cancelled: 'Транскрибация отменена',
        unknown: 'Неизвестный ответ сервера',
        doneTitle: 'Готово',
        sizeBytes: 'Б',
        sizeKb: 'КБ',
        sizeMb: 'МБ',
        modalLabel: 'Транскрибация аудио',
        local: 'MLX на Apple Silicon или faster-whisper на CPU',
        reviewTitle: 'Голоса и имена',
        reviewSubtitle: 'Проверьте реплики и назовите говорящих. Похожие голоса можно объединить; расшифровка обновится без повторного распознавания.',
        reviewNameLabel: 'Имя голоса',
        reviewNamePlaceholder: 'Например, Иван',
        reviewTime: 'Время речи',
        reviewMergedVoices: 'Объединены голоса: {list}',
        reviewSamples: 'Характерные реплики',
        reviewAllLines: 'Все реплики ({n})',
        reviewNoLines: 'Реплик для этого голоса нет.',
        reviewMerge: 'Объединить с другим голосом',
        reviewMergePlaceholder: 'Выберите голос…',
        reviewMergeHint: 'Голос и его реплики будут объединены с выбранным голосом; имя выбранного голоса станет общим.',
        reviewSave: 'Сохранить и применить',
        reviewGetting: 'Загрузка голосов…',
        reviewSaving: 'Сохранение изменений…',
        reviewSaved: 'Расшифровка обновлена без повторного распознавания.',
        reviewSavedFile: 'Файл: {path}',
        reviewReset: 'Сбросить имена и объединения',
        reviewResetPending: 'Исходные голоса восстановлены в форме. Нажмите «Сохранить и применить», чтобы записать это в файл.',
        reviewLoadError: 'Не удалось открыть разбор голосов',
        reviewEmpty: 'В записи не найдено голосов для назначения имён.',
        reviewApplyError: 'Не удалось сохранить имена и объединения'
      },
      en: {
        pill: 'Audio → text',
        pillTitle: 'Transcribe audio locally',
        title: 'Audio transcription',
        subtitle: 'Local speech recognition, speaker diarization and a keyword summary. Audio never leaves this machine.',
        file: 'Audio file',
        choose: 'Choose file',
        noFile: 'No file selected (m4a, mp3, wav, ogg, flac, aac, mp4, mov)',
        voices: 'Number of speakers (optional)',
        voicesAuto: 'Auto-detect',
        voiceN: 'Voice {n}',
        voicePlaceholder: 'Name (optional)',
        voiceHint: 'If you know how many people speak, set it to guide diarization. Names and voice merging can be configured right after transcription.',
        template: 'Summary template',
        summaryMode: 'Summary method',
        summaryLlm: 'Smart — local Qwen3.5 4B (default)',
        summaryExtractive: 'Keywords only (no language model)',
        summaryHint: 'Qwen runs locally through Ollama; if the model is unavailable, the summary automatically falls back to keywords.',
        outputOptions: 'Include in the file',
        includeTranscript: 'Transcript',
        includeTranscriptHint: 'Full dialogue text and speaker table. If both switches are off, the file contains only the short summary.',
        includeTimestamps: 'Timestamps',
        includeTimestampsHint: 'Time markers in the summary and a timed dialogue section. Without timestamps, the transcript is saved by speaker.',
        tMeeting: 'Meeting (decisions, tasks, dates)',
        tCall: 'Call (agreements, contacts)',
        tInterview: 'Interview (Q&A, topics)',
        tNone: 'No template (leave placeholder)',
        context: 'Context and terms (optional)',
        contextPlaceholder: 'E.g. participant names, site names, abbreviations, domain-specific words',
        start: 'Transcribe',
        cancel: 'Cancel',
        close: 'Close',
        uploading: 'Uploading the file to the session…',
        processing: 'Processing: speech recognition and speaker diarization. This may take several minutes…',
        uploadError: 'File upload failed',
        chooseError: 'Choose an audio file first',
        failed: 'Transcription failed',
        cancelled: 'Transcription cancelled',
        unknown: 'Unknown server response',
        doneTitle: 'Done',
        sizeBytes: 'B',
        sizeKb: 'KB',
        sizeMb: 'MB',
        modalLabel: 'Audio transcription',
        local: 'MLX on Apple Silicon or faster-whisper on CPU',
        reviewTitle: 'Voices and names',
        reviewSubtitle: 'Review the lines and name the speakers. Similar voices can be merged; the transcript is updated without running recognition again.',
        reviewNameLabel: 'Voice name',
        reviewNamePlaceholder: 'E.g. Ivan',
        reviewTime: 'Speaking time',
        reviewMergedVoices: 'Merged voices: {list}',
        reviewSamples: 'Characteristic lines',
        reviewAllLines: 'All lines ({n})',
        reviewNoLines: 'No lines for this voice.',
        reviewMerge: 'Merge with another voice',
        reviewMergePlaceholder: 'Choose a voice…',
        reviewMergeHint: 'This voice and its lines will be merged into the chosen voice; the chosen voice name becomes the shared name.',
        reviewSave: 'Save and apply',
        reviewGetting: 'Loading voices…',
        reviewSaving: 'Saving changes…',
        reviewSaved: 'Transcript updated without running recognition again.',
        reviewSavedFile: 'File: {path}',
        reviewReset: 'Reset names and merges',
        reviewResetPending: 'Original voices are restored in the form. Click “Save and apply” to write this to the file.',
        reviewLoadError: 'Could not open voice review',
        reviewEmpty: 'No voices found in the recording to name.',
        reviewApplyError: 'Failed to save names and merges'
      }
    };

    function detectLang(ctx) {
      try {
        const face = ctx.get('locale');
        const snap = face && typeof face.getSnapshot === 'function' ? face.getSnapshot() : (face && typeof face.getLocale === 'function' ? face.getLocale() : null);
        const active = String((snap && snap.active) || '').toLowerCase();
        if (active.startsWith('ru')) return 'ru';
        if (active) return 'en';
      } catch {}
      try {
        if (typeof navigator !== 'undefined' && String(navigator.language || '').toLowerCase().startsWith('ru')) return 'ru';
      } catch {}
      return 'en';
    }

    function fmtSize(bytes) {
      const n = Number(bytes) || 0;
      if (n < 1024) return n + ' Б';
      if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' КБ';
      return (n / (1024 * 1024)).toFixed(1) + ' МБ';
    }

    function fmtClock(seconds) {
      const s = Math.max(0, Math.floor(Number(seconds) || 0));
      const h = Math.floor(s / 3600);
      const m = Math.floor((s % 3600) / 60);
      const sec = String(s % 60).padStart(2, '0');
      if (h > 0) return h + ':' + String(m).padStart(2, '0') + ':' + sec;
      return m + ':' + sec;
    }

    function draftFromInfo(info) {
      return ((info && info.groups) || []).map((g) => ({
        id: Number(g.id),
        name: String(g.name || ''),
        members: (Array.isArray(g.members) ? g.members : [g.id]).map(Number).sort((a, b) => a - b)
      })).sort((a, b) => a.id - b.id);
    }

    function groupLabel(group, info) {
      const custom = String((group && group.name) || '').trim();
      if (custom) return custom;
      const base = info && info.baseLabels ? info.baseLabels[String(group.id)] : '';
      return base ? String(base) : 'Голос ' + group.id;
    }

    function segmentsForGroup(group, info) {
      const members = new Set((group.members || []).map(Number));
      return ((info && info.segments) || []).filter((s) => members.has(Number(s.voiceId)));
    }

    function sampleSegments(group, info) {
      const own = segmentsForGroup(group, info);
      if (own.length <= 3) return own;
      return own.map((seg, i) => ({ seg, i }))
        .sort((a, b) => (String(b.seg.text || '').length - String(a.seg.text || '').length) || (a.i - b.i))
        .slice(0, 3)
        .sort((a, b) => a.i - b.i)
        .map((x) => x.seg);
    }

    const palette = {
      card: 'var(--dsw-alias-bg-layer-2, #1f2023)',
      text: 'var(--dsw-alias-label-primary, #e8e8e8)',
      secondary: 'var(--dsw-alias-label-secondary, #b8b8b8)',
      caption: 'var(--dsw-alias-label-caption, #9a9a9a)',
      border: 'var(--dsw-alias-border-l1, rgba(128,128,128,0.3))',
      hover: 'var(--dsw-alias-interactive-bg-hover, rgba(128,128,128,0.12))',
      accent: 'var(--dsw-alias-state-business-primary, #3b82f6)',
      fieldBg: 'rgba(127,127,127,0.08)'
    };

    const S = {
      overlay: {
        position: 'fixed', inset: 0, zIndex: 10000, display: 'flex', alignItems: 'center', justifyContent: 'center',
        padding: 16, background: 'rgba(0,0,0,0.42)', backdropFilter: 'blur(2px)', boxSizing: 'border-box'
      },
      card: {
        width: 'min(720px, 100%)', maxHeight: '90vh', overflowY: 'auto', boxSizing: 'border-box',
        background: palette.card, color: palette.text, border: '1px solid ' + palette.border,
        borderRadius: 16, boxShadow: '0 16px 60px rgba(0,0,0,0.45)', padding: 20,
        fontFamily: 'inherit', fontSize: 14, lineHeight: 1.45
      },
      headerRow: { display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, marginBottom: 4 },
      title: { margin: 0, fontSize: 18, fontWeight: 600, color: palette.text },
      subtitle: { margin: '4px 0 16px', fontSize: 12.5, color: palette.caption },
      label: { display: 'block', fontSize: 12.5, fontWeight: 600, color: palette.secondary, margin: '14px 0 6px' },
      field: {
        width: '100%', boxSizing: 'border-box', padding: '8px 10px', borderRadius: 8,
        border: '1px solid ' + palette.border, background: palette.fieldBg, color: palette.text,
        fontSize: 13.5, fontFamily: 'inherit', outline: 'none'
      },
      row: { display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' },
      btn: {
        display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: 6,
        padding: '8px 14px', borderRadius: 9, border: '1px solid ' + palette.border,
        background: 'transparent', color: palette.text, fontSize: 13, fontWeight: 500,
        cursor: 'pointer', fontFamily: 'inherit', whiteSpace: 'nowrap'
      },
      btnPrimary: {
        display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: 6,
        padding: '9px 18px', borderRadius: 9, border: 'none',
        background: palette.accent, color: '#fff', fontSize: 13.5, fontWeight: 600,
        cursor: 'pointer', fontFamily: 'inherit'
      },
      btnDisabled: { opacity: 0.55, cursor: 'default' },
      fileName: { fontSize: 13, color: palette.text, wordBreak: 'break-all' },
      fileNameMuted: { fontSize: 12.5, color: palette.caption },
      hint: { fontSize: 12, color: palette.caption, margin: '6px 0 0' },
      switchRow: {
        display: 'flex', alignItems: 'center', gap: 12, padding: '10px 12px',
        border: '1px solid ' + palette.border, borderRadius: 10, background: 'rgba(127,127,127,0.04)',
        cursor: 'pointer', userSelect: 'none', marginTop: 8
      },
      switchText: { flex: '1 1 auto', minWidth: 0 },
      switchLabel: { display: 'block', fontSize: 13, fontWeight: 600, color: palette.text },
      switchHint: { display: 'block', marginTop: 3, fontSize: 11.5, color: palette.caption, lineHeight: 1.35 },
      switchControl: { position: 'relative', flex: '0 0 auto', width: 40, height: 24, display: 'inline-block' },
      switchInput: { position: 'absolute', inset: 0, width: '100%', height: '100%', margin: 0, opacity: 0, cursor: 'pointer', zIndex: 2 },
      switchTrack: (checked, disabled) => ({
        display: 'block', width: 40, height: 24, borderRadius: 999,
        background: checked ? palette.accent : 'rgba(127,127,127,0.45)',
        opacity: disabled ? 0.55 : 1, transition: 'background 0.15s ease'
      }),
      switchKnob: (checked) => ({
        position: 'absolute', top: 3, left: checked ? 19 : 3, width: 18, height: 18, borderRadius: '50%',
        background: '#fff', boxShadow: '0 1px 3px rgba(0,0,0,0.35)', transition: 'left 0.15s ease', pointerEvents: 'none'
      }),
      grid: { display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '8px 10px', marginTop: 8 },
      voiceRow: { display: 'flex', flexDirection: 'column', gap: 3 },
      voiceLabel: { fontSize: 11.5, color: palette.caption },
      progressOuter: { height: 6, borderRadius: 999, background: 'rgba(127,127,127,0.2)', overflow: 'hidden', marginTop: 12 },
      progressInner: { height: '100%', borderRadius: 999, background: palette.accent, transition: 'width 0.15s ease' },
      statusText: { fontSize: 12.5, color: palette.secondary, marginTop: 8 },
      errorBox: {
        marginTop: 14, padding: '10px 12px', borderRadius: 9, background: 'rgba(220,38,38,0.12)',
        border: '1px solid rgba(220,38,38,0.35)', color: '#f87171', fontSize: 12.5, whiteSpace: 'pre-wrap', wordBreak: 'break-word'
      },
      doneBox: {
        marginTop: 14, padding: '10px 12px', borderRadius: 9, background: 'rgba(22,163,74,0.12)',
        border: '1px solid rgba(22,163,74,0.35)', color: 'var(--dsw-alias-label-primary, #86efac)', fontSize: 12.5, whiteSpace: 'pre-wrap', wordBreak: 'break-word'
      },
      footer: { display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 10, marginTop: 18 },
      closeX: {
        flex: '0 0 auto', width: 30, height: 30, borderRadius: 8, border: 'none', background: 'transparent',
        color: palette.caption, fontSize: 20, lineHeight: 1, cursor: 'pointer', fontFamily: 'inherit'
      },
      reviewGrid: {
        display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))', gap: 10, marginTop: 12
      },
      voiceCard: {
        border: '1px solid ' + palette.border, borderRadius: 12, padding: 12,
        background: 'rgba(127,127,127,0.05)', display: 'flex', flexDirection: 'column', gap: 8, minWidth: 0
      },
      cardHeader: { display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 },
      cardTitle: { margin: 0, fontSize: 14.5, fontWeight: 600, color: palette.text, wordBreak: 'break-word' },
      cardMeta: { fontSize: 11.5, color: palette.caption, marginTop: 2 },
      timeBadge: {
        flex: '0 0 auto', fontSize: 11.5, color: palette.secondary, border: '1px solid ' + palette.border,
        borderRadius: 999, padding: '2px 8px', whiteSpace: 'nowrap'
      },
      cardSubLabel: { display: 'block', fontSize: 11.5, fontWeight: 600, color: palette.secondary },
      sampleBox: {
        borderLeft: '2px solid ' + palette.border, paddingLeft: 8, display: 'flex', flexDirection: 'column', gap: 4,
        fontSize: 12, color: palette.secondary
      },
      sampleLine: { wordBreak: 'break-word' },
      sampleTime: { color: palette.caption, fontVariantNumeric: 'tabular-nums', marginRight: 4 },
      details: { fontSize: 12, color: palette.secondary },
      detailsSummary: { cursor: 'pointer', color: palette.accent, userSelect: 'none', fontSize: 12 },
      linesBox: {
        marginTop: 6, maxHeight: 170, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4,
        padding: '6px 8px', borderRadius: 8, background: 'rgba(127,127,127,0.06)', fontSize: 12, color: palette.secondary
      },
      reviewNotice: {
        marginTop: 12, padding: '10px 12px', borderRadius: 9, background: 'rgba(22,163,74,0.12)',
        border: '1px solid rgba(22,163,74,0.35)', color: 'var(--dsw-alias-label-primary, #86efac)', fontSize: 12.5,
        whiteSpace: 'pre-wrap', wordBreak: 'break-word'
      },
      reviewEmpty: { marginTop: 12, fontSize: 13, color: palette.secondary },
      footerLeft: { marginRight: 'auto' }
    };

    function PillButton(props) {
      const [hover, setHover] = useState(false);
      const { busy, onClick, label, title } = props;
      return h('button', {
        type: 'button',
        title,
        disabled: !!busy,
        onClick,
        onMouseEnter: () => setHover(true),
        onMouseLeave: () => setHover(false),
        style: {
          display: 'inline-flex', alignItems: 'center', gap: 6, height: 28, padding: '0 11px',
          borderRadius: 999, border: '1px solid ' + palette.border,
          background: hover ? palette.hover : 'transparent',
          color: palette.secondary, fontSize: 12, fontWeight: 500, cursor: busy ? 'default' : 'pointer',
          opacity: busy ? 0.6 : 1, fontFamily: 'inherit', whiteSpace: 'nowrap'
        }
      }, h('span', { 'aria-hidden': true, style: { fontSize: 13, lineHeight: 1 } }, '🎙'), h('span', null, label));
    }

    function AudioTranscribeDock(props) {
      const { sessionId, ctx, lang } = props;
      const t = STRINGS[lang] || STRINGS.ru;
      const [open, setOpen] = useState(false);
      const [file, setFile] = useState(null);
      const [voiceCount, setVoiceCount] = useState(0);
      const [template, setTemplate] = useState('meeting');
      const [summaryMode, setSummaryMode] = useState('llm');
      const [includeTranscript, setIncludeTranscript] = useState(true);
      const [includeTimestamps, setIncludeTimestamps] = useState(false);
      const [context, setContext] = useState('');
      const [busy, setBusy] = useState(false);
      const [stage, setStage] = useState('');
      const [progress, setProgress] = useState(0);
      const [error, setError] = useState('');
      const [done, setDone] = useState('');
      const [review, setReview] = useState(null);
      const [reviewDraft, setReviewDraft] = useState([]);
      const [reviewMessage, setReviewMessage] = useState('');
      const fileRef = useRef(null);
      const abortRef = useRef(null);

      useEffect(() => {
        return () => {
          try { if (abortRef.current) abortRef.current.abort(); } catch {}
        };
      }, []);

      const resetMessages = () => { setError(''); setDone(''); };

      const onPickFile = (ev) => {
        const f = ev && ev.target && ev.target.files && ev.target.files[0];
        if (f) { setFile(f); resetMessages(); }
        try { if (ev && ev.target) ev.target.value = ''; } catch {}
      };

      const onVoiceCount = (ev) => {
        const n = Math.max(0, Math.min(10, parseInt(ev.target.value, 10) || 0));
        setVoiceCount(n);
      };

      const close = () => {
        try { if (abortRef.current) abortRef.current.abort(); } catch {}
        setOpen(false);
        setReview(null);
        setReviewDraft([]);
        setReviewMessage('');
        setStage('');
      };

      const callCommand = async (line, attachments, signal) => {
        const res = await ctx.remote.commands.execute(sessionId, line, attachments || []);
        if (!res || !res.ok) {
          const msg = (res && res.error && (res.error.message || res.error.code)) || t.failed;
          throw new Error(String(msg));
        }
        const cmdResult = res.value && res.value.result;
        if (!cmdResult || !cmdResult.kind) throw new Error(t.unknown);
        if (cmdResult.kind === 'error') {
          let msg = cmdResult.text || t.failed;
          try { const p = JSON.parse(msg); if (p && p.error) msg = p.error; } catch {}
          throw new Error(String(msg));
        }
        return cmdResult.text || '';
      };

      const voicesCommand = async (payload, signal) => {
        const text = await callCommand('/transcribe-voices ' + JSON.stringify(payload), [], signal);
        let parsed;
        try { parsed = JSON.parse(text); } catch { throw new Error(t.unknown); }
        if (!parsed || !parsed.ok || !parsed.data) throw new Error((parsed && parsed.error) || t.unknown);
        return parsed.data;
      };

      const openReview = async (jobToken, signal) => {
        setStage(t.reviewGetting);
        const info = await voicesCommand({ action: 'get', jobToken }, signal);
        setReview(info);
        setReviewDraft(draftFromInfo(info));
        setReviewMessage('');
      };

      const onReviewName = (id) => (ev) => {
        const value = String(ev.target.value || '').slice(0, 80);
        setReviewDraft((prev) => prev.map((g) => (g.id === id ? Object.assign({}, g, { name: value }) : g)));
        setReviewMessage('');
      };

      const mergeVoiceInto = (sourceId, targetId) => {
        if (!sourceId || !targetId || sourceId === targetId) return;
        setReviewDraft((prev) => {
          const src = prev.find((g) => g.id === sourceId);
          const dst = prev.find((g) => g.id === targetId);
          if (!src || !dst) return prev;
          const members = Array.from(new Set(dst.members.concat(src.members))).map(Number).sort((a, b) => a - b);
          return prev.filter((g) => g.id !== sourceId).map((g) => (g.id === targetId ? Object.assign({}, g, { members }) : g));
        });
        setReviewMessage('');
      };

      const resetReviewDraft = () => {
        if (!review) return;
        const originals = (review.originalVoices || [])
          .map((v) => ({ id: Number(v.id), name: '', members: [Number(v.id)] }))
          .sort((a, b) => a.id - b.id);
        setReviewDraft(originals);
        setReviewMessage(t.reviewResetPending);
      };

      const applyReview = async () => {
        if (busy || !review) return;
        setBusy(true); resetMessages(); setReviewMessage(''); setStage(t.reviewSaving);
        const ac = new AbortController();
        abortRef.current = ac;
        try {
          const groups = reviewDraft.map((g) => ({
            id: g.id, name: String(g.name || '').trim(), members: g.members.map(Number)
          }));
          const info = await voicesCommand({ action: 'apply', jobToken: review.jobToken, groups }, ac.signal);
          setReview(info);
          setReviewDraft(draftFromInfo(info));
          setReviewMessage(t.reviewSaved + '\n' + t.reviewSavedFile.replace('{path}', info.markdownPath || ''));
        } catch (e) {
          if (ac.signal.aborted || (e && e.name === 'AbortError')) setError(t.cancelled);
          else setError(t.reviewApplyError + ': ' + String((e && e.message) || e));
        } finally {
          setBusy(false);
          setStage('');
          abortRef.current = null;
        }
      };

      const submit = async () => {
        if (busy) return;
        if (!file) { setError(t.chooseError); return; }
        setBusy(true); resetMessages(); setProgress(0); setStage(t.uploading);
        const ac = new AbortController();
        abortRef.current = ac;
        try {
          const up = await ctx.fileUpload.upload(sessionId, file, file.name, ac.signal, (p) => {
            if (p && p.total) setProgress(Math.max(0, Math.min(100, Math.round(100 * p.loaded / p.total))));
          });
          if (!up || !up.ok) {
            const msg = (up && up.error && (up.error.message || up.error.code)) || t.uploadError;
            throw new Error(String(msg));
          }
          if (!up.value || !up.value.receiptId) throw new Error(t.uploadError);
          const payload = { summaryTemplate: template, summaryMode, client: true, includeTranscript, includeTimestamps };
          if (voiceCount > 0) payload.num_speakers = voiceCount;
          if (context.trim()) payload.context = context.trim();
          setStage(t.processing);
          setProgress(100);
          const line = '/transcribe ' + JSON.stringify(payload);
          const cmdText = await callCommand(line, [{ type: 'file', receiptId: up.value.receiptId }], ac.signal);
          let summaryText = cmdText || t.doneTitle;
          let jobToken = '';
          try {
            const parsed = JSON.parse(cmdText);
            if (parsed && typeof parsed === 'object' && parsed.text) {
              summaryText = parsed.text;
              jobToken = String(parsed.jobToken || '');
            }
          } catch {}
          setDone(summaryText);
          if (jobToken) {
            try {
              await openReview(jobToken, ac.signal);
            } catch (e) {
              if (ac.signal.aborted || (e && e.name === 'AbortError')) throw e;
              setError(t.reviewLoadError + ': ' + String((e && e.message) || e));
            }
          }
        } catch (e) {
          if (ac.signal.aborted || (e && e.name === 'AbortError')) setError(t.cancelled);
          else setError(String((e && e.message) || e || t.failed));
        } finally {
          setBusy(false);
          setStage('');
          abortRef.current = null;
        }
      };

      const pill = h(PillButton, {
        busy,
        label: busy ? t.pill + ' …' : t.pill,
        title: t.pillTitle,
        onClick: () => { resetMessages(); setReview(null); setReviewDraft([]); setReviewMessage(''); setOpen(true); }
      });

      if (!open) return pill;

      const inReview = !!review;
      const durationByVoice = new Map(((review && review.originalVoices) || []).map((v) => [Number(v.id), Number(v.seconds) || 0]));
      const groupSeconds = (group) => (group.members || []).reduce((sum, id) => sum + (durationByVoice.get(Number(id)) || 0), 0);

      const reviewCards = inReview ? reviewDraft.map((group) => {
        const label = groupLabel(group, review);
        const ownSegments = segmentsForGroup(group, review);
        const samples = sampleSegments(group, review);
        const others = reviewDraft.filter((g) => g.id !== group.id);
        const mergedNames = group.members.length > 1
          ? group.members.map((id) => (review.baseLabels && review.baseLabels[String(id)]) || ('Голос ' + id)).join(' + ')
          : '';
        return h('div', { key: 'voice-' + group.id, style: S.voiceCard },
          h('div', { style: S.cardHeader },
            h('div', { style: { minWidth: 0 } },
              h('h3', { style: S.cardTitle }, label),
              mergedNames ? h('div', { style: S.cardMeta }, t.reviewMergedVoices.replace('{list}', mergedNames)) : null
            ),
            h('span', { style: S.timeBadge, title: t.reviewTime }, fmtClock(groupSeconds(group)))
          ),
          h('label', { htmlFor: 'dsh-at-review-name-' + group.id, style: S.cardSubLabel }, t.reviewNameLabel),
          h('input', {
            id: 'dsh-at-review-name-' + group.id,
            type: 'text',
            value: group.name || '',
            placeholder: t.reviewNamePlaceholder,
            maxLength: 80,
            disabled: busy,
            onChange: onReviewName(group.id),
            style: S.field
          }),
          h('div', { style: S.cardSubLabel }, t.reviewSamples),
          samples.length
            ? h('div', { style: S.sampleBox },
                samples.map((seg, idx) => h('div', { key: idx, style: S.sampleLine },
                  h('span', { style: S.sampleTime }, '[' + fmtClock(seg.start) + ']'),
                  String(seg.text || '')
                ))
              )
            : h('div', { style: S.hint }, t.reviewNoLines),
          h('details', { style: S.details },
            h('summary', { style: S.detailsSummary }, t.reviewAllLines.replace('{n}', String(ownSegments.length))),
            h('div', { style: S.linesBox },
              ownSegments.length
                ? ownSegments.map((seg, idx) => h('div', { key: idx, style: S.sampleLine },
                    h('span', { style: S.sampleTime }, '[' + fmtClock(seg.start) + ']'),
                    String(seg.text || '')
                  ))
                : h('div', null, t.reviewNoLines)
            )
          ),
          others.length
            ? h('div', null,
                h('label', { htmlFor: 'dsh-at-merge-' + group.id, style: S.cardSubLabel }, t.reviewMerge),
                h('select', {
                  id: 'dsh-at-merge-' + group.id,
                  value: '',
                  disabled: busy,
                  style: S.field,
                  onChange: (ev) => {
                    const target = Number(ev.target.value);
                    try { ev.target.value = ''; } catch {}
                    if (target) mergeVoiceInto(group.id, target);
                  }
                },
                  h('option', { value: '' }, t.reviewMergePlaceholder),
                  others.map((o) => h('option', { key: o.id, value: o.id }, groupLabel(o, review)))
                ),
                h('p', { style: Object.assign({}, S.hint, { margin: '4px 0 0' }) }, t.reviewMergeHint)
              )
            : null
        );
      }) : [];

      const cancelButton = busy ? h('button', { type: 'button', style: S.btn, onClick: () => { try { if (abortRef.current) abortRef.current.abort(); } catch {} } }, t.cancel) : null;

      const reviewBody = h(React.Fragment, null,
        done ? h('div', { style: S.doneBox, role: 'status' }, done) : null,
        error ? h('div', { style: S.errorBox, role: 'alert' }, error) : null,
        reviewMessage ? h('div', { style: S.reviewNotice, role: 'status' }, reviewMessage) : null,
        reviewDraft.length
          ? h('div', { style: S.reviewGrid }, reviewCards)
          : h('div', { style: S.reviewEmpty }, t.reviewEmpty),
        busy ? h('div', { style: Object.assign({}, S.statusText, { marginTop: 12 }), role: 'status' }, stage || t.reviewSaving) : null
      );

      const formBody = h(React.Fragment, null,
        h('label', { style: Object.assign({}, S.label, { marginTop: 6 }) }, t.file),
        h('div', { style: S.row },
          h('button', { type: 'button', style: busy ? Object.assign({}, S.btn, S.btnDisabled) : S.btn, disabled: busy, onClick: () => fileRef.current && fileRef.current.click() }, t.choose),
          file
            ? h('div', null,
                h('div', { style: S.fileName }, file.name || 'audio'),
                h('div', { style: S.fileNameMuted }, fmtSize(file.size))
              )
            : h('span', { style: S.fileNameMuted }, t.noFile)
        ),
        h('input', { ref: fileRef, type: 'file', accept: 'audio/*,.m4a,.mp3,.wav,.ogg,.flac,.aac,.mp4,.mov', style: { display: 'none' }, onChange: onPickFile, tabIndex: -1 }),

        h('label', { htmlFor: 'dsh-at-voices', style: S.label }, t.voices),
        h('select', {
          id: 'dsh-at-voices', value: voiceCount, disabled: busy,
          onChange: onVoiceCount, style: S.field
        },
          h('option', { value: 0 }, t.voicesAuto),
          Array.from({ length: 10 }, (_, i) => i + 1).map((n) => h('option', { key: n, value: n }, String(n)))
        ),
        h('p', { style: S.hint }, t.voiceHint),

        h('label', { htmlFor: 'dsh-at-template', style: S.label }, t.template),
        h('select', {
          id: 'dsh-at-template', value: template, disabled: busy,
          onChange: (ev) => setTemplate(ev.target.value), style: S.field
        },
          h('option', { value: 'meeting' }, t.tMeeting),
          h('option', { value: 'call' }, t.tCall),
          h('option', { value: 'interview' }, t.tInterview),
          h('option', { value: 'none' }, t.tNone)
        ),

        h('label', { htmlFor: 'dsh-at-summary-mode', style: S.label }, t.summaryMode),
        h('select', {
          id: 'dsh-at-summary-mode', value: summaryMode, disabled: busy,
          onChange: (ev) => setSummaryMode(ev.target.value), style: S.field
        },
          h('option', { value: 'llm' }, t.summaryLlm),
          h('option', { value: 'extractive' }, t.summaryExtractive)
        ),
        h('p', { style: S.hint }, t.summaryHint),

        h('div', { style: Object.assign({}, S.label, { marginBottom: 0 }) }, t.outputOptions),
        h('label', { htmlFor: 'dsh-at-include-transcript', style: S.switchRow },
          h('span', { style: S.switchText },
            h('span', { style: S.switchLabel }, t.includeTranscript),
            h('span', { style: S.switchHint }, t.includeTranscriptHint)
          ),
          h('span', { style: S.switchControl },
            h('input', {
              id: 'dsh-at-include-transcript', type: 'checkbox', role: 'switch',
              checked: includeTranscript, disabled: busy,
              'aria-checked': includeTranscript ? 'true' : 'false',
              onChange: (ev) => setIncludeTranscript(!!ev.target.checked),
              style: S.switchInput
            }),
            h('span', { style: S.switchTrack(includeTranscript, busy), 'aria-hidden': true },
              h('span', { style: S.switchKnob(includeTranscript) })
            )
          )
        ),
        h('label', { htmlFor: 'dsh-at-include-timestamps', style: S.switchRow },
          h('span', { style: S.switchText },
            h('span', { style: S.switchLabel }, t.includeTimestamps),
            h('span', { style: S.switchHint }, t.includeTimestampsHint)
          ),
          h('span', { style: S.switchControl },
            h('input', {
              id: 'dsh-at-include-timestamps', type: 'checkbox', role: 'switch',
              checked: includeTimestamps, disabled: busy,
              'aria-checked': includeTimestamps ? 'true' : 'false',
              onChange: (ev) => setIncludeTimestamps(!!ev.target.checked),
              style: S.switchInput
            }),
            h('span', { style: S.switchTrack(includeTimestamps, busy), 'aria-hidden': true },
              h('span', { style: S.switchKnob(includeTimestamps) })
            )
          )
        ),

        h('label', { htmlFor: 'dsh-at-context', style: S.label }, t.context),
        h('textarea', {
          id: 'dsh-at-context', rows: 2, value: context, disabled: busy,
          placeholder: t.contextPlaceholder, maxLength: 1500,
          onChange: (ev) => setContext(String(ev.target.value || '')),
          style: Object.assign({}, S.field, { resize: 'vertical', minHeight: 54 })
        }),

        busy ? h('div', null,
          h('div', { style: S.progressOuter }, h('div', { style: Object.assign({}, S.progressInner, { width: String(stage === t.uploading ? Math.max(progress, 4) : 100) + '%' }) })),
          h('div', { style: S.statusText, role: 'status' }, stage || t.processing)
        ) : null,

        error ? h('div', { style: S.errorBox, role: 'alert' }, error) : null,
        done ? h('div', { style: S.doneBox, role: 'status' }, done) : null
      );

      const modal = h('div', {
        style: S.overlay,
        role: 'presentation',
        onMouseDown: (ev) => { if (ev.target === ev.currentTarget && !busy) close(); }
      }, h('div', {
        role: 'dialog',
        'aria-modal': 'true',
        'aria-label': inReview ? t.reviewTitle : t.modalLabel,
        style: S.card
      },
        h('div', { style: S.headerRow },
          h('div', null,
            h('h2', { style: S.title }, inReview ? t.reviewTitle : t.title),
            h('p', { style: S.subtitle }, inReview ? t.reviewSubtitle : t.subtitle)
          ),
          h('button', { type: 'button', style: S.closeX, 'aria-label': t.close, title: t.close, disabled: busy, onClick: close }, '×')
        ),
        inReview ? reviewBody : formBody,
        h('div', { style: S.footer },
          inReview
            ? [
                h('button', { key: 'reset', type: 'button', style: Object.assign({}, S.btn, S.footerLeft, busy ? S.btnDisabled : {}), disabled: busy, onClick: resetReviewDraft }, t.reviewReset),
                busy ? (cancelButton ? h(React.Fragment, { key: 'cancel' }, cancelButton) : null) : h('button', { key: 'close', type: 'button', style: S.btn, onClick: close }, t.close),
                h('button', { key: 'save', type: 'button', style: busy ? Object.assign({}, S.btnPrimary, S.btnDisabled) : S.btnPrimary, disabled: busy || !reviewDraft.length, onClick: applyReview }, busy ? t.reviewSaving : t.reviewSave)
              ]
            : [
                cancelButton ? h(React.Fragment, { key: 'cancel' }, cancelButton) : null,
                h('button', { key: 'start', type: 'button', style: busy ? Object.assign({}, S.btnPrimary, S.btnDisabled) : S.btnPrimary, disabled: busy, onClick: submit }, busy ? (t.start + ' …') : t.start)
              ]
        )
      ));
      return h(React.Fragment, null, pill, ReactDOM.createPortal(modal, document.body));
    }

    return {
      inject: ['slots', 'remote', 'remote:commands', 'fileUpload'],
      apply(ctx) {
        const lang = detectLang(ctx);
        ctx.slots.inject('conversation.composer.dock', () => ctx.slots.register(
          {
            name: 'conversation.composer.dock',
            id: 'dsh-audio-transcriber-kdv',
            order: 25,
            label: 'Транскрибация аудио'
          },
          (slotProps) => h(AudioTranscribeDock, { sessionId: slotProps && slotProps.sessionId, ctx, lang })
        ));
      }
    };
  }
});
