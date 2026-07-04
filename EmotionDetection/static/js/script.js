document.addEventListener('DOMContentLoaded', () => {
    const textArea = document.getElementById('text');
    const wordCount = document.getElementById('wordCount');
    const charCount = document.getElementById('charCount');
    const clearBtn = document.getElementById('clearBtn');
    const copyBtn = document.getElementById('copyBtn');
    const themeToggle = document.getElementById('themeToggle');
    const form = document.querySelector('form');
    const submitBtn = form?.querySelector('button[type="submit"]');

    function updateCounts() {
        if (!textArea) return;
        const value = textArea.value.trim();
        const words = value ? value.split(/\s+/).length : 0;
        const chars = value.length;
        if (wordCount) wordCount.textContent = words;
        if (charCount) charCount.textContent = chars;
    }

    if (textArea) {
        textArea.addEventListener('input', updateCounts);
        updateCounts();
    }

    if (clearBtn && textArea) {
        clearBtn.addEventListener('click', () => {
            textArea.value = '';
            updateCounts();
            textArea.focus();
        });
    }

    if (copyBtn) {
        copyBtn.addEventListener('click', async () => {
            const resultText = document.querySelector('.prediction-box')?.textContent || '';
            if (resultText) {
                await navigator.clipboard.writeText(resultText);
                copyBtn.textContent = 'Copied!';
                setTimeout(() => (copyBtn.textContent = 'Copy Result'), 1500);
            }
        });
    }

    if (themeToggle) {
        const savedTheme = localStorage.getItem('theme') || 'light';
        document.body.setAttribute('data-bs-theme', savedTheme);
        themeToggle.textContent = savedTheme === 'dark' ? '☀️ Light' : '🌙 Dark';
        themeToggle.addEventListener('click', () => {
            const current = document.body.getAttribute('data-bs-theme') === 'dark' ? 'light' : 'dark';
            document.body.setAttribute('data-bs-theme', current);
            localStorage.setItem('theme', current);
            themeToggle.textContent = current === 'dark' ? '☀️ Light' : '🌙 Dark';
        });
    }

    if (form && submitBtn) {
        form.addEventListener('submit', () => {
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<span class="spinner"></span>Analyzing...';
        });
    }
});

function downloadResult(emotion, confidence, emoji) {
    const content = `Emotion Detection Result\nEmotion: ${emotion}\nConfidence: ${confidence}%\nEmoji: ${emoji}`;
    const blob = new Blob([content], { type: 'application/pdf' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'emotion_result.txt';
    link.click();
    URL.revokeObjectURL(url);
}

function exportHistoryCsv() {
    fetch('/history')
        .then(response => response.json())
        .then(data => {
            if (!data.success) return;
            const rows = [['id', 'input_text', 'predicted_emotion', 'confidence', 'timestamp']];
            data.history.forEach(item => rows.push([item.id, item.input_text, item.predicted_emotion, item.confidence, item.timestamp]));
            const csv = rows.map(row => row.join(',')).join('\n');
            const blob = new Blob([csv], { type: 'text/csv' });
            const url = URL.createObjectURL(blob);
            const link = document.createElement('a');
            link.href = url;
            link.download = 'prediction_history.csv';
            link.click();
            URL.revokeObjectURL(url);
        });
}

function clearHistory() {
    fetch('/history', { method: 'DELETE' })
        .then(() => window.location.reload());
}
