// ==========================================================================
// APPLICATION STATE MANAGEMENT
// ==========================================================================
let state = {
    hasDataset: false,
    hasModel: false,
    filename: null,
    columnsInfo: [],
    numericFeatures: [],
    categoricalFeatures: [],
    targetColumn: null,
    featureMeta: {}, // Stores ranges/options of trained features
    modelHistory: {} // Stores trained models and their scores
};

let comparisonChart = null;

// ==========================================================================
// DOM CONTENT LOADED & INITIALIZATION
// ==========================================================================
document.addEventListener('DOMContentLoaded', () => {
    initTabNavigation();
    initUploadTab();
    initPreprocessTab();
    initEdaTab();
    initTrainingTab();
    initEvaluationTab();
    initPredictTab();
    initResetButton();
});

// ==========================================================================
// TAB NAVIGATION LOGIC
// ==========================================================================
function initTabNavigation() {
    const menuItems = document.querySelectorAll('.menu-item');
    const tabPanels = document.querySelectorAll('.tab-panel');
    const pageTitle = document.getElementById('page-title');

    menuItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            
            // Check if tab is disabled
            if (item.classList.contains('disabled')) {
                showToast("Please complete the previous steps first!", "error");
                return;
            }

            // Remove active classes
            menuItems.forEach(i => i.classList.remove('active'));
            tabPanels.forEach(p => p.classList.remove('active'));

            // Set active class
            item.classList.add('active');
            const tabId = item.getAttribute('data-tab');
            const targetPanel = document.getElementById(`tab-${tabId}`);
            targetPanel.classList.add('active');

            // Update page title
            pageTitle.textContent = item.querySelector('span').textContent;
        });
    });
}

function updateNavigationState() {
    const navPreprocess = document.getElementById('nav-preprocess');
    const navEda = document.getElementById('nav-eda');
    const navTrain = document.getElementById('nav-train');
    const navEvaluate = document.getElementById('nav-evaluate');
    const navPredict = document.getElementById('nav-predict');

    const statusDatasetDot = document.getElementById('status-dataset-dot');
    const statusDatasetText = document.getElementById('status-dataset-text');
    const statusModelDot = document.getElementById('status-model-dot');
    const statusModelText = document.getElementById('status-model-text');

    // Dataset updates
    if (state.hasDataset) {
        navPreprocess.classList.remove('disabled');
        navEda.classList.remove('disabled');
        navTrain.classList.remove('disabled');
        statusDatasetDot.className = 'status-dot green';
        statusDatasetText.textContent = `Data: ${state.filename || 'Loaded'}`;
    } else {
        navPreprocess.classList.add('disabled');
        navEda.classList.add('disabled');
        navTrain.classList.add('disabled');
        statusDatasetDot.className = 'status-dot red';
        statusDatasetText.textContent = 'No Dataset Loaded';
    }

    // Model updates
    if (state.hasModel) {
        navEvaluate.classList.remove('disabled');
        navPredict.classList.remove('disabled');
        statusModelDot.className = 'status-dot green';
        statusModelText.textContent = 'Active Model Ready';
    } else {
        navEvaluate.classList.add('disabled');
        navPredict.classList.add('disabled');
        statusModelDot.className = 'status-dot red';
        statusModelText.textContent = 'No Active Model';
    }
}

// Navigate programmatically to a specific tab
function navigateToTab(tabId) {
    const item = document.querySelector(`.menu-item[data-tab="${tabId}"]`);
    if (item) {
        item.classList.remove('disabled');
        item.click();
    }
}

// ==========================================================================
// TAB 1: DATASET UPLOAD LOGIC
// ==========================================================================
function initUploadTab() {
    const dropZone = document.getElementById('file-drop-zone');
    const fileInput = document.getElementById('csv-file-input');
    const selectedFileInfo = document.getElementById('selected-file-info');
    const btnUploadFile = document.getElementById('btn-upload-file');
    const sampleCards = document.querySelectorAll('.sample-card');
    const btnGenerateSample = document.getElementById('btn-generate-sample');
    
    let selectedFile = null;
    let selectedSampleType = 'churn'; // default

    // Highlight initial sample card
    document.querySelector('.sample-card[data-type="churn"]').classList.add('selected');

    // Drag and Drop
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileSelection(files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (fileInput.files.length > 0) {
            handleFileSelection(fileInput.files[0]);
        }
    });

    function handleFileSelection(file) {
        if (!file.name.endsWith('.csv')) {
            showToast("Only CSV files are supported!", "error");
            return;
        }
        selectedFile = file;
        selectedFileInfo.textContent = `Selected: ${file.name} (${formatBytes(file.size)})`;
    }

    // Upload Action
    btnUploadFile.addEventListener('click', () => {
        if (!selectedFile) {
            showToast("Please select or drop a CSV file first.", "error");
            return;
        }

        const formData = new FormData();
        formData.append('file', selectedFile);

        btnUploadFile.disabled = true;
        btnUploadFile.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';

        fetch('/api/upload', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            btnUploadFile.disabled = false;
            btnUploadFile.innerHTML = '<i class="fa-solid fa-upload"></i> Process Dataset';
            
            if (data.error) {
                showToast(data.error, "error");
            } else {
                handleDatasetLoaded(data);
                showToast("Dataset uploaded and analyzed successfully!", "success");
            }
        })
        .catch(err => {
            btnUploadFile.disabled = false;
            btnUploadFile.innerHTML = '<i class="fa-solid fa-upload"></i> Process Dataset';
            showToast("Network error uploading file.", "error");
            console.error(err);
        });
    });

    // Sample datasets selection
    sampleCards.forEach(card => {
        card.addEventListener('click', () => {
            sampleCards.forEach(c => c.classList.remove('selected'));
            card.classList.add('selected');
            selectedSampleType = card.getAttribute('data-type');
        });
    });

    // Generate sample action
    btnGenerateSample.addEventListener('click', () => {
        btnGenerateSample.disabled = true;
        btnGenerateSample.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Generating...';

        fetch('/api/generate-sample', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ type: selectedSampleType })
        })
        .then(response => response.json())
        .then(data => {
            btnGenerateSample.disabled = false;
            btnGenerateSample.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Generate and Load';
            
            if (data.error) {
                showToast(data.error, "error");
            } else {
                handleDatasetLoaded(data);
                showToast(`Generated and loaded sample dataset: ${selectedSampleType}`, "success");
            }
        })
        .catch(err => {
            btnGenerateSample.disabled = false;
            btnGenerateSample.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Generate and Load';
            showToast("Network error generating sample.", "error");
            console.error(err);
        });
    });
}

function handleDatasetLoaded(data) {
    state.hasDataset = true;
    state.hasModel = false; // Reset model on new data
    state.filename = data.filename;
    state.columnsInfo = data.columns_info;
    
    updateNavigationState();

    // Render summary stats
    document.getElementById('badge-rows').textContent = `${data.rows.toLocaleString()} Rows`;
    document.getElementById('badge-cols').textContent = `${data.cols} Columns`;
    document.getElementById('dataset-stats-panel').classList.remove('hidden');

    // Render columns table
    const tableBody = document.querySelector('#columns-info-table tbody');
    tableBody.innerHTML = '';
    
    data.columns_info.forEach(col => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td><strong>${col.name}</strong></td>
            <td><code>${col.type}</code></td>
            <td><span class="${col.missing > 0 ? 'text-danger' : 'text-success'}">${col.missing}</span></td>
            <td>${col.unique}</td>
            <td><span class="text-muted">${col.sample}</span></td>
        `;
        tableBody.appendChild(row);
    });

    // Render table preview
    const previewTable = document.getElementById('preview-table');
    const headerRow = previewTable.querySelector('thead');
    const bodyRows = previewTable.querySelector('tbody');
    
    headerRow.innerHTML = '';
    bodyRows.innerHTML = '';

    if (data.preview && data.preview.length > 0) {
        // Headers
        const trHead = document.createElement('tr');
        Object.keys(data.preview[0]).forEach(key => {
            const th = document.createElement('th');
            th.textContent = key;
            trHead.appendChild(th);
        });
        headerRow.appendChild(trHead);

        // Body rows
        data.preview.forEach(rowData => {
            const tr = document.createElement('tr');
            Object.values(rowData).forEach(val => {
                const td = document.createElement('td');
                td.textContent = val === null ? 'NaN' : val;
                tr.appendChild(td);
            });
            bodyRows.appendChild(tr);
        });
        
        document.getElementById('dataset-preview-panel').classList.remove('hidden');
    }

    // Populate Preprocessing config
    populatePreprocessingOptions();
    
    // Jump to Preprocessing
    setTimeout(() => {
        navigateToTab('preprocess');
    }, 800);
}

// ==========================================================================
// TAB 2: PREPROCESSING LOGIC
// ==========================================================================
function initPreprocessTab() {
    const btnRunPreprocess = document.getElementById('btn-run-preprocess');
    const btnSelectAll = document.getElementById('btn-select-all-features');
    const targetSelect = document.getElementById('select-target-column');
    const featuresList = document.getElementById('features-checkbox-list');

    // Select target column changes features list (excludes target)
    targetSelect.addEventListener('change', () => {
        const activeTarget = targetSelect.value;
        const checkboxes = featuresList.querySelectorAll('input[type="checkbox"]');
        checkboxes.forEach(cb => {
            const parent = cb.closest('.checkbox-item');
            if (cb.value === activeTarget) {
                parent.style.display = 'none';
                cb.checked = false;
            } else {
                parent.style.display = 'flex';
            }
        });
    });

    // Select All features
    btnSelectAll.addEventListener('click', () => {
        const activeTarget = targetSelect.value;
        const checkboxes = featuresList.querySelectorAll('input[type="checkbox"]');
        checkboxes.forEach(cb => {
            if (cb.value !== activeTarget) {
                cb.checked = true;
            }
        });
    });

    // Run Preprocessing Action
    btnRunPreprocess.addEventListener('click', () => {
        const target_col = targetSelect.value;
        
        // Gather selected features
        const features = [];
        featuresList.querySelectorAll('input[type="checkbox"]:checked').forEach(cb => {
            features.push(cb.value);
        });

        if (!target_col) {
            showToast("Please select a target label column.", "error");
            return;
        }
        if (features.length === 0) {
            showToast("Please select at least one feature column.", "error");
            return;
        }

        const impute_strategy = document.getElementById('select-impute-strategy').value;
        const scale_strategy = document.getElementById('select-scale-strategy').value;

        btnRunPreprocess.disabled = true;
        btnRunPreprocess.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing Features...';

        fetch('/api/preprocess', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                target_col,
                features,
                impute_strategy,
                scale_strategy
            })
        })
        .then(response => response.json())
        .then(data => {
            btnRunPreprocess.disabled = false;
            btnRunPreprocess.innerHTML = '<i class="fa-solid fa-play"></i> Apply Preprocessing Pipeline';
            
            if (data.error) {
                showToast(data.error, "error");
            } else {
                // Preprocessing completed successfully
                state.numericFeatures = data.features.numeric;
                state.categoricalFeatures = data.features.categorical;
                state.targetColumn = target_col;

                // Update UI results
                document.getElementById('preprocess-results-empty').classList.add('hidden');
                document.getElementById('preprocess-results-content').classList.remove('hidden');
                
                document.getElementById('res-rows-count').textContent = data.rows_remaining.toLocaleString();
                document.getElementById('res-num-count').textContent = data.features.numeric.length;
                document.getElementById('res-cat-count').textContent = data.features.categorical.length;
                document.getElementById('res-target-name').textContent = data.target.name;

                // Show scaler step detail
                const stepScaler = document.getElementById('step-scaler');
                if (scale_strategy === 'none') {
                    stepScaler.innerHTML = '<i class="fa-solid fa-circle-xmark text-muted"></i> Numerical Scaling disabled';
                } else {
                    stepScaler.innerHTML = `<i class="fa-solid fa-circle-check text-success"></i> ${scale_strategy.toUpperCase()} Scaler enabled`;
                }

                // Render target class breakdown details
                const distList = document.getElementById('target-dist-list');
                distList.innerHTML = '';
                
                // Calculate percentage distributions
                const total = data.rows_remaining;
                Object.entries(data.target.class_counts).forEach(([cls, count]) => {
                    const pct = ((count / total) * 100).toFixed(1);
                    const item = document.createElement('div');
                    item.className = 'dist-bar-item';
                    item.innerHTML = `
                        <div class="dist-bar-label">
                            <span>Class "${cls}"</span>
                            <span>${count} (${pct}%)</span>
                        </div>
                        <div class="dist-bar-track">
                            <div class="dist-bar-fill" style="width: ${pct}%"></div>
                        </div>
                    `;
                    distList.appendChild(item);
                });

                showToast("Preprocessing settings applied successfully!", "success");
                
                // Enable Training navigation
                document.getElementById('nav-train').classList.remove('disabled');
            }
        })
        .catch(err => {
            btnRunPreprocess.disabled = false;
            btnRunPreprocess.innerHTML = '<i class="fa-solid fa-play"></i> Apply Preprocessing Pipeline';
            showToast("Network error applying preprocess.", "error");
            console.error(err);
        });
    });
}

function populatePreprocessingOptions() {
    const targetSelect = document.getElementById('select-target-column');
    const featuresList = document.getElementById('features-checkbox-list');

    targetSelect.innerHTML = '';
    featuresList.innerHTML = '';

    // Sort columns to place target suspects (Churn, Target, Class) at the end or top
    const cols = state.columnsInfo.map(c => c.name);
    
    // Choose standard defaults if available
    let defaultTarget = cols[cols.length - 1]; // standard last column
    for (let c of cols) {
        const lower = c.toLowerCase();
        if (lower === 'target' || lower === 'churn' || lower === 'class' || lower === 'label') {
            defaultTarget = c;
            break;
        }
    }

    cols.forEach(col => {
        // Target dropdown option
        const opt = document.createElement('option');
        opt.value = col;
        opt.textContent = col;
        if (col === defaultTarget) opt.selected = true;
        targetSelect.appendChild(opt);

        // Feature checklist item
        const div = document.createElement('div');
        div.className = 'checkbox-item';
        div.innerHTML = `
            <input type="checkbox" id="fe-${col}" value="${col}" checked>
            <label for="fe-${col}">${col}</label>
        `;
        featuresList.appendChild(div);
    });

    // Fire event to filter initial list (excluding selected default target)
    targetSelect.dispatchEvent(new Event('change'));
}

// ==========================================================================
// TAB 3: EXPLORATORY DATA ANALYSIS (EDA) LOGIC
// ==========================================================================
function initEdaTab() {
    const btnGenerateEda = document.getElementById('btn-generate-eda');
    const edaEmpty = document.getElementById('eda-empty');
    const edaGrid = document.getElementById('eda-plots-grid');

    btnGenerateEda.addEventListener('click', () => {
        const targetSelect = document.getElementById('select-target-column');
        const target_col = targetSelect.value;
        const features = [];
        
        document.querySelectorAll('#features-checkbox-list input[type="checkbox"]:checked').forEach(cb => {
            features.push(cb.value);
        });

        btnGenerateEda.disabled = true;
        btnGenerateEda.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Compiling Plots...';

        fetch('/api/eda', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ target_col, features })
        })
        .then(response => response.json())
        .then(data => {
            btnGenerateEda.disabled = false;
            btnGenerateEda.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Generate EDA Visualizations';

            if (data.error) {
                showToast(data.error, "error");
            } else {
                edaEmpty.classList.add('hidden');
                edaGrid.classList.remove('hidden');

                // Load Plots using cache-busting timestamp
                const ts = new Date().getTime();
                
                document.getElementById('img-plot-class-dist').src = `${data.plots.class_distribution}?t=${ts}`;
                
                const cardCorr = document.getElementById('card-corr-matrix');
                if (data.plots.correlation_matrix) {
                    cardCorr.classList.remove('hidden');
                    document.getElementById('img-plot-corr').src = `${data.plots.correlation_matrix}?t=${ts}`;
                } else {
                    cardCorr.classList.add('hidden'); // No numeric columns for correlation matrix
                }

                const cardFeat = document.getElementById('card-feat-dist');
                if (data.plots.feature_distribution) {
                    cardFeat.classList.remove('hidden');
                    document.getElementById('img-plot-dist').src = `${data.plots.feature_distribution}?t=${ts}`;
                } else {
                    cardFeat.classList.add('hidden');
                }

                showToast("EDA visualizations loaded successfully!", "success");
            }
        })
        .catch(err => {
            btnGenerateEda.disabled = false;
            btnGenerateEda.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Generate EDA Visualizations';
            showToast("Network error generating EDA charts.", "error");
            console.error(err);
        });
    });
}

// ==========================================================================
// TAB 4: MODEL TRAINING LOGIC
// ==========================================================================
function initTrainingTab() {
    const modelSelect = document.getElementById('select-model-type');
    const sliderSplit = document.getElementById('input-test-size');
    const labelSplit = document.getElementById('val-test-size');
    const btnTrain = document.getElementById('btn-train-model');
    const consoleBox = document.getElementById('train-console');
    const loader = document.getElementById('training-loader');

    // Update Split labels
    sliderSplit.addEventListener('input', () => {
        const val = Math.round(sliderSplit.value * 100);
        labelSplit.textContent = `${val}% Test, ${100 - val}% Train`;
    });

    // Toggle Hyperparameter block displays based on model selected
    modelSelect.addEventListener('change', () => {
        const allBlocks = document.querySelectorAll('.hyper-params-block');
        allBlocks.forEach(b => b.classList.add('hidden'));

        const targetBlock = document.getElementById(`params-${modelSelect.value}`);
        if (targetBlock) {
            targetBlock.classList.remove('hidden');
        }
    });

    // Train action
    btnTrain.addEventListener('click', () => {
        const model_type = modelSelect.value;
        const test_size = sliderSplit.value;
        const random_state = document.getElementById('input-random-state').value;
        const target_col = state.targetColumn;
        
        // Extract features
        const features = [];
        document.querySelectorAll('#features-checkbox-list input[type="checkbox"]:checked').forEach(cb => {
            features.push(cb.value);
        });

        if (!target_col || features.length === 0) {
            showToast("Please apply Preprocessing first!", "error");
            navigateToTab('preprocess');
            return;
        }

        // Get hyperparameters
        let hyperparams = {};
        if (model_type === 'logistic_regression') {
            hyperparams.C = document.getElementById('lr-c').value;
            hyperparams.penalty = document.getElementById('lr-penalty').value;
        } else if (model_type === 'decision_tree') {
            hyperparams.max_depth = document.getElementById('dt-max-depth').value || 'None';
            hyperparams.min_samples_split = document.getElementById('dt-min-split').value;
        } else if (model_type === 'knn') {
            hyperparams.n_neighbors = document.getElementById('knn-neighbors').value;
            hyperparams.weights = document.getElementById('knn-weights').value;
        }

        const impute_strategy = document.getElementById('select-impute-strategy').value;
        const scale_strategy = document.getElementById('select-scale-strategy').value;

        // Reset console UI logs
        consoleBox.innerHTML = '';
        logConsole('SYSTEM', 'Initializing ML training context...', 'system-line');
        logConsole('SYSTEM', `Target Variable: ${target_col}`, 'info-line');
        logConsole('SYSTEM', `Selected Input Features: ${features.join(', ')}`, 'info-line');
        logConsole('SYSTEM', `Train Ratio: ${Math.round((1 - test_size) * 100)}% | Test Ratio: ${Math.round(test_size * 100)}%`, 'info-line');
        logConsole('SYSTEM', `Algorithm Selected: ${model_type.toUpperCase()}`, 'info-line');
        logConsole('SYSTEM', `Starting fit pipeline on server...`, 'system-line');

        loader.classList.remove('hidden');
        btnTrain.disabled = true;

        fetch('/api/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                model_type,
                target_col,
                features,
                impute_strategy,
                scale_strategy,
                test_size,
                random_state,
                hyperparams
            })
        })
        .then(response => response.json())
        .then(data => {
            loader.classList.add('hidden');
            btnTrain.disabled = false;

            if (data.error) {
                logConsole('ERROR', data.error, 'error-line');
                showToast(data.error, "error");
            } else {
                state.hasModel = true;
                state.featureMeta = data.feature_meta;
                state.modelHistory = data.history;

                updateNavigationState();

                // Console output logs
                logConsole('SUCCESS', `Fitted ${data.model_name} successfully!`, 'success-line');
                logConsole('METRICS', `Validation Accuracy: ${(data.metrics.accuracy * 100).toFixed(2)}%`, 'success-line');
                logConsole('METRICS', `Precision Score: ${(data.metrics.precision * 100).toFixed(2)}%`, 'info-line');
                logConsole('METRICS', `Recall Score: ${(data.metrics.recall * 100).toFixed(2)}%`, 'info-line');
                logConsole('METRICS', `F1 Score: ${(data.metrics.f1 * 100).toFixed(2)}%`, 'info-line');
                logConsole('SYSTEM', `Generated Confusion Matrix plots on disk.`, 'system-line');
                logConsole('SYSTEM', `Saved dynamic inference pipeline files. Ready for Predict.`, 'system-line');

                // Populate dynamic evaluation layouts
                renderEvaluationData(data);
                
                // Populate dynamic predictions layout
                generatePredictiveInputs(data.feature_meta);

                showToast(`Model ${data.model_name} trained successfully!`, "success");
                
                // Switch tab after short delay
                setTimeout(() => {
                    navigateToTab('evaluate');
                }, 1500);
            }
        })
        .catch(err => {
            loader.classList.add('hidden');
            btnTrain.disabled = false;
            logConsole('ERROR', 'Pipeline execution crashed due to server/network constraints.', 'error-line');
            showToast("Network error training model.", "error");
            console.error(err);
        });
    });

    function logConsole(sender, msg, lineClass = 'console-line') {
        const line = document.createElement('div');
        line.className = `console-line ${lineClass}`;
        line.textContent = `[${sender}] ${msg}`;
        consoleBox.appendChild(line);
        consoleBox.scrollTop = consoleBox.scrollHeight;
    }
}

// ==========================================================================
// TAB 5: EVALUATION LOGIC
// ==========================================================================
function initEvaluationTab() {}

function renderEvaluationData(data) {
    // Populate cards
    document.getElementById('metric-accuracy').textContent = `${(data.metrics.accuracy * 100).toFixed(2)}%`;
    document.getElementById('metric-precision').textContent = `${(data.metrics.precision * 100).toFixed(2)}%`;
    document.getElementById('metric-recall').textContent = `${(data.metrics.recall * 100).toFixed(2)}%`;
    document.getElementById('metric-f1').textContent = `${(data.metrics.f1 * 100).toFixed(2)}%`;

    // Cache-bust confusion matrix and feature importance
    const ts = new Date().getTime();
    document.getElementById('img-eval-confusion').src = `${data.confusion_matrix_url}?t=${ts}`;

    const cardImportance = document.getElementById('card-eval-importance');
    const imgImportance = document.getElementById('img-eval-importance');
    const emptyImportance = document.getElementById('importance-empty');

    if (data.importance_plot_url) {
        cardImportance.classList.remove('hidden');
        imgImportance.classList.remove('hidden');
        emptyImportance.classList.add('hidden');
        imgImportance.src = `${data.importance_plot_url}?t=${ts}`;
    } else {
        // Naive bayes or KNN
        imgImportance.classList.add('hidden');
        emptyImportance.classList.remove('hidden');
    }

    // Insert Report Text
    document.getElementById('classification-report-text').textContent = data.classification_report;

    // Draw / Redraw comparison chart
    drawModelComparison();
}

function drawModelComparison() {
    const ctx = document.getElementById('model-comparison-canvas').getContext('2d');
    
    // Extract labels & scores
    const labels = [];
    const accuracies = [];
    const f1Scores = [];

    Object.entries(state.modelHistory).forEach(([key, model]) => {
        labels.push(model.name);
        accuracies.push(Math.round(model.accuracy * 100));
        f1Scores.push(Math.round(model.f1 * 100));
    });

    if (comparisonChart) {
        comparisonChart.destroy();
    }

    comparisonChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Accuracy (%)',
                    data: accuracies,
                    backgroundColor: 'rgba(6, 182, 212, 0.6)',
                    borderColor: 'rgba(6, 182, 212, 1)',
                    borderWidth: 1,
                    borderRadius: 6
                },
                {
                    label: 'F1-Score (%)',
                    data: f1Scores,
                    backgroundColor: 'rgba(139, 92, 246, 0.6)',
                    borderColor: 'rgba(139, 92, 246, 1)',
                    borderWidth: 1,
                    borderRadius: 6
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)'
                    },
                    ticks: {
                        color: '#94a3b8'
                    }
                },
                x: {
                    grid: {
                        display: false
                    },
                    ticks: {
                        color: '#94a3b8'
                    }
                }
            },
            plugins: {
                legend: {
                    labels: {
                        color: '#f8fafc'
                    }
                }
            }
        }
    });
}

// ==========================================================================
// TAB 6: PREDICTION / INFERENCE LOGIC
// ==========================================================================
function initPredictTab() {
    const btnPredict = document.getElementById('btn-run-prediction');
    const formFields = document.getElementById('prediction-form-fields');
    const emptyResult = document.getElementById('predict-results-empty');
    const contentResult = document.getElementById('predict-results-content');

    btnPredict.addEventListener('click', () => {
        // Collect inputs dynamically
        const inputs = {};
        let missingInput = false;

        formFields.querySelectorAll('.form-control').forEach(el => {
            const feature = el.getAttribute('data-feature');
            const type = el.getAttribute('data-type');
            const val = el.value.trim();

            if (val === '') {
                missingInput = true;
                el.classList.add('border-danger');
            } else {
                el.classList.remove('border-danger');
                inputs[feature] = type === 'numeric' ? parseFloat(val) : val;
            }
        });

        if (missingInput) {
            showToast("Please fill out all feature parameter values.", "error");
            return;
        }

        btnPredict.disabled = true;
        btnPredict.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Calculating Prediction...';

        fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ inputs })
        })
        .then(response => response.json())
        .then(data => {
            btnPredict.disabled = false;
            btnPredict.innerHTML = '<i class="fa-solid fa-play"></i> Compute Prediction Model';

            if (data.error) {
                showToast(data.error, "error");
            } else {
                emptyResult.classList.add('hidden');
                contentResult.classList.remove('hidden');

                // Predicted class
                document.getElementById('res-predict-class').textContent = data.prediction;
                
                // Confidence pct
                document.getElementById('res-predict-confidence').textContent = `${data.confidence.toFixed(2)}%`;
                document.getElementById('res-predict-confidence-bar').style.width = `${data.confidence}%`;

                // Render all class options probabilities details
                const probList = document.getElementById('res-predict-probabilities-list');
                probList.innerHTML = '';

                Object.entries(data.probabilities).forEach(([cls, prob]) => {
                    const item = document.createElement('div');
                    item.className = 'dist-bar-item';
                    item.innerHTML = `
                        <div class="dist-bar-label">
                            <span>Class: <strong>${cls}</strong></span>
                            <span>${prob.toFixed(2)}%</span>
                        </div>
                        <div class="dist-bar-track">
                            <div class="dist-bar-fill" style="width: ${prob}%; background: ${cls === data.prediction ? 'var(--grad-primary)' : 'rgba(255,255,255,0.1)'}"></div>
                        </div>
                    `;
                    probList.appendChild(item);
                });

                showToast("Prediction completed successfully!", "success");
            }
        })
        .catch(err => {
            btnPredict.disabled = false;
            btnPredict.innerHTML = '<i class="fa-solid fa-play"></i> Compute Prediction Model';
            showToast("Network error executing prediction.", "error");
            console.error(err);
        });
    });
}

function generatePredictiveInputs(meta) {
    const formFields = document.getElementById('prediction-form-fields');
    formFields.innerHTML = '';

    Object.entries(meta).forEach(([feature, details]) => {
        const group = document.createElement('div');
        group.className = 'form-group';

        if (details.type === 'numeric') {
            const stepVal = (details.max - details.min) / 100;
            const step = stepVal < 0.1 ? 0.01 : (stepVal < 1 ? 0.1 : 1);
            
            group.innerHTML = `
                <label class="form-label">${feature}</label>
                <input type="number" 
                       class="form-control" 
                       data-feature="${feature}" 
                       data-type="numeric" 
                       min="${details.min}" 
                       max="${details.max}" 
                       step="${step}"
                       value="${details.default.toFixed(3)}" 
                       placeholder="Range: ${details.min.toFixed(2)} to ${details.max.toFixed(2)}">
                <div class="field-tip">Valid training values range: ${details.min.toFixed(2)} to ${details.max.toFixed(2)}</div>
            `;
        } else {
            // Categorical options
            const optionsHtml = details.options.map(opt => `
                <option value="${opt}" ${opt === details.default ? 'selected' : ''}>${opt}</option>
            `).join('');

            group.innerHTML = `
                <label class="form-label">${feature}</label>
                <select class="form-control" data-feature="${feature}" data-type="categorical">
                    ${optionsHtml}
                </select>
                <div class="field-tip">Categorical label choices</div>
            `;
        }
        formFields.appendChild(group);
    });
}

// ==========================================================================
// RESET APPLICATION LOGIC
// ==========================================================================
function initResetButton() {
    const btnReset = document.getElementById('btn-reset-app');
    btnReset.addEventListener('click', () => {
        if (!confirm("Are you sure you want to reset the application status? All custom data and trained models will be deleted.")) {
            return;
        }

        fetch('/api/reset', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            // Reset state
            state = {
                hasDataset: false,
                hasModel: false,
                filename: null,
                columnsInfo: [],
                numericFeatures: [],
                categoricalFeatures: [],
                targetColumn: null,
                featureMeta: {},
                modelHistory: {}
            };

            // Reset navigation layouts
            updateNavigationState();

            // Clear Upload elements
            document.getElementById('selected-file-info').textContent = '';
            document.getElementById('csv-file-input').value = '';
            document.getElementById('dataset-stats-panel').classList.add('hidden');
            document.getElementById('dataset-preview-panel').classList.add('hidden');
            
            // Clear Preprocessing
            document.getElementById('preprocess-results-empty').classList.remove('hidden');
            document.getElementById('preprocess-results-content').classList.add('hidden');
            document.getElementById('select-target-column').innerHTML = '';
            document.getElementById('features-checkbox-list').innerHTML = '';

            // Clear EDA
            document.getElementById('eda-empty').classList.remove('hidden');
            document.getElementById('eda-plots-grid').classList.add('hidden');

            // Clear Training Console
            document.getElementById('train-console').innerHTML = '<div class="console-line system-line">[SYSTEM] Ready to train. Please configure settings and execute.</div>';

            // Clear Evaluation
            document.getElementById('metric-accuracy').textContent = '0.00%';
            document.getElementById('metric-precision').textContent = '0.00%';
            document.getElementById('metric-recall').textContent = '0.00%';
            document.getElementById('metric-f1').textContent = '0.00%';
            document.getElementById('img-eval-confusion').src = '';
            document.getElementById('img-eval-importance').src = '';
            document.getElementById('classification-report-text').textContent = '';
            if (comparisonChart) {
                comparisonChart.destroy();
                comparisonChart = null;
            }

            // Clear Predictions
            document.getElementById('prediction-form-fields').innerHTML = '';
            document.getElementById('predict-results-empty').classList.remove('hidden');
            document.getElementById('predict-results-content').classList.add('hidden');

            showToast(data.message || "Application reset successfully.", "success");
            navigateToTab('upload');
        })
        .catch(err => {
            showToast("Network error resetting status.", "error");
            console.error(err);
        });
    });
}

// ==========================================================================
// CLIENT UTILITIES & TOASTS
// ==========================================================================
function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    let icon = 'fa-circle-info';
    if (type === 'success') icon = 'fa-circle-check';
    if (type === 'error') icon = 'fa-triangle-exclamation';

    toast.innerHTML = `
        <i class="fa-solid ${icon}"></i>
        <span>${message}</span>
    `;

    container.appendChild(toast);

    // Auto dismiss
    setTimeout(() => {
        toast.classList.add('fade-out');
        toast.addEventListener('animationend', () => {
            toast.remove();
        });
    }, 4000);
}
