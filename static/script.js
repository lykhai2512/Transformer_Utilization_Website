/* ============================================================
   SCRIPT.JS - Frontend Logic
   ============================================================ */

/**
 * Get DOM elements
 */
const textInput = document.getElementById('textInput');
const classifyBtn = document.getElementById('classifyBtn');
const loading = document.getElementById('loading');
const error = document.getElementById('error');
const resultSection = document.getElementById('resultSection');
const resultBox = document.getElementById('resultBox');
const originalText = document.getElementById('originalText');
const preprocessedText = document.getElementById('preprocessedText');
const probabilitiesContainer = document.getElementById('probabilitiesContainer');
const exampleBtns = document.querySelectorAll('.example-btn');

const LABEL_EMOJIS = {
    'CLEAN': '🟢',
    'OFFENSIVE': '🟡',
    'HATE': '🔴',
};

const LABEL_COLORS = {
    'CLEAN': 'clean',
    'OFFENSIVE': 'offensive',
    'HATE': 'hate',
};

/**
 * Handle classify button click
 */
classifyBtn.addEventListener('click', async () => {
    const text = textInput.value.trim();
    
    if (!text) {
        showError('Please enter some text!');
        return;
    }
    
    await classify(text);
});

/**
 * Handle example button clicks
 */
exampleBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const text = btn.getAttribute('data-text');
        textInput.value = text;
        classify(text);
    });
});

/**
 * Allow Enter to classify
 */
textInput.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') {
        classifyBtn.click();
    }
});

/**
 * Classify text
 */
async function classify(text) {
    try {
        // Show loading
        hideError();
        showLoading();
        hideResult();
        
        // Make request
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text }),
        });
        
        const data = await response.json();
        
        if (!data.success) {
            throw new Error(data.error || 'Prediction failed');
        }
        
        // Display result
        hideLoading();
        displayResult(data.result);
        showResult();
        
    } catch (err) {
        hideLoading();
        showError(err.message);
    }
}

/**
 * Display prediction result
 */
function displayResult(result) {
    const { label, emoji, confidence, probabilities, preprocessed_text } = result;
    
    // Result box
    const colorClass = LABEL_COLORS[label];
    const confidencePercent = (confidence * 100).toFixed(1);
    
    resultBox.className = `result-box ${colorClass}`;
    resultBox.innerHTML = `
        <h2>${emoji} Classification: <strong>${label}</strong></h2>
        <div class="confidence-label">Confidence: <span class="confidence-value">${confidencePercent}%</span></div>
        <div class="confidence-bar-container">
            <div class="confidence-bar" style="width: ${confidence * 100}%"></div>
        </div>
    `;
    
    // Preprocessing
    originalText.textContent = textInput.value;
    preprocessedText.textContent = preprocessed_text;
    
    // Probabilities
    probabilitiesContainer.innerHTML = '';
    
    for (const [label_name, prob] of Object.entries(probabilities)) {
        const probPercent = (prob * 100).toFixed(1);
        const emoji = LABEL_EMOJIS[label_name];
        
        const html = `
            <div class="probability-item">
                <div class="probability-label">${emoji} ${label_name}</div>
                <div class="probability-bar-container">
                    <div class="probability-bar" style="width: ${prob * 100}%">
                        <span class="probability-value">${probPercent}%</span>
                    </div>
                </div>
            </div>
        `;
        
        probabilitiesContainer.innerHTML += html;
    }
    
    // Scroll to result
    resultSection.scrollIntoView({ behavior: 'smooth' });
}

/**
 * Show/hide elements
 */
function showLoading() {
    loading.classList.remove('hidden');
}

function hideLoading() {
    loading.classList.add('hidden');
}

function showResult() {
    resultSection.classList.remove('hidden');
}

function hideResult() {
    resultSection.classList.add('hidden');
}

function showError(message) {
    error.textContent = '❌ Error: ' + message;
    error.classList.remove('hidden');
}

function hideError() {
    error.classList.add('hidden');
}

/**
 * Initialize
 */
document.addEventListener('DOMContentLoaded', () => {
    console.log('🎯 ViHSD Classifier loaded');
    textInput.focus();
});
