(text, rate) => {
    const status = document.getElementById('__STATUS_ID__');
    const show = (message) => { if (status) status.textContent = message; };
    if (!('speechSynthesis' in window) || !('SpeechSynthesisUtterance' in window)) {
        show('Speech is unavailable in this browser. Open the demo in Edge or Chrome.');
        return [];
    }
    text = String(text || '').trim();
    if (!text) { show('Generate or enter commentary first.'); return []; }
    if (text.length > 12000) { show('Please shorten commentary to 12,000 characters.'); return []; }
    const previous = window.__sportsFreeSpeech;
    if (previous) {
        previous.cancelled = true;
        const oldStatus = document.getElementById(previous.statusId);
        if (oldStatus) oldStatus.textContent = 'Stopped.';
    }
    window.speechSynthesis.cancel();
    const state = {cancelled: false, statusId: '__STATUS_ID__', utterance: null};
    window.__sportsFreeSpeech = state;
    // Keep utterances short: some browser voices stall on long passages.
    const chunks = [];
    for (let sentence of text.match(/[^.!?]+[.!?]*\s*/g) || [text]) {
        sentence = sentence.trim();
        while (sentence.length > 220) {
            let end = sentence.lastIndexOf(' ', 220);
            if (end < 1) end = 220;
            chunks.push(sentence.slice(0, end));
            sentence = sentence.slice(end).trim();
        }
        if (sentence) chunks.push(sentence);
    }
    const voices = window.speechSynthesis.getVoices();
    const voice = voices.find(v => v.localService && /^en\b/i.test(v.lang))
        || voices.find(v => /^en\b/i.test(v.lang));
    let index = 0;
    const next = () => {
        if (state.cancelled || window.__sportsFreeSpeech !== state) return;
        if (index >= chunks.length) { show('Finished. No API credits used.'); return; }
        const utterance = new SpeechSynthesisUtterance(chunks[index++]);
        state.utterance = utterance; // Retain while native synthesis is active.
        utterance.lang = voice ? voice.lang : 'en-US';
        if (voice) utterance.voice = voice;
        utterance.rate = Math.min(1.5, Math.max(0.75, Number(rate) || 1));
        utterance.onend = next;
        utterance.onerror = (event) => {
            if (!state.cancelled) show('Speech could not play (' + event.error + '). Try Edge or Chrome.');
        };
        show('Reading commentary aloud — free browser voice.');
        window.speechSynthesis.speak(utterance);
    };
    next();
    return [];
}
