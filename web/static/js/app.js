// AutoDAIdact Web Interface JavaScript

// Global variables
let trainingChart = null;
let eventSource = null;
let trainingData = {
    episodes: [],
    rewards: [],
    movingAvg: []
};

// Initialize when page loads
document.addEventListener('DOMContentLoaded', function() {
    initializeChart();
    loadSystemInfo();
    setupEventListeners();
});

// Initialize training chart
function initializeChart() {
    const ctx = document.getElementById('training-chart').getContext('2d');

    trainingChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Episode Reward',
                    data: [],
                    borderColor: 'rgb(75, 192, 192)',
                    backgroundColor: 'rgba(75, 192, 192, 0.2)',
                    borderWidth: 2,
                    tension: 0.1
                },
                {
                    label: 'Moving Average',
                    data: [],
                    borderColor: 'rgb(255, 99, 132)',
                    backgroundColor: 'rgba(255, 99, 132, 0.2)',
                    borderWidth: 3,
                    tension: 0.4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                },
                title: {
                    display: true,
                    text: 'Real-time Training Progress'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Reward'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Episode'
                    }
                }
            }
        }
    });
}

// Load system information
async function loadSystemInfo() {
    try {
        const response = await fetch('/api/stats');
        const stats = await response.json();

        document.getElementById('pytorch-version').textContent = stats.pytorch_version;
        document.getElementById('transformers-version').textContent = stats.transformers_version;
        document.getElementById('gym-version').textContent = stats.gym_version;
        document.getElementById('cuda-status').textContent = stats.cuda_available ? '✅ Yes' : '❌ No';
    } catch (error) {
        console.error('Error loading system info:', error);
    }
}

// Setup event listeners
function setupEventListeners() {
    const trainingForm = document.getElementById('training-form');
    trainingForm.addEventListener('submit', function(e) {
        e.preventDefault();
        startTraining();
    });
}

// Start training
async function startTraining() {
    const agent = document.getElementById('agent-select').value;
    const env = document.getElementById('env-select').value;
    const episodes = parseInt(document.getElementById('episodes-input').value);

    // Reset chart
    trainingData = { episodes: [], rewards: [], movingAvg: [] };
    trainingChart.data.labels = [];
    trainingChart.data.datasets[0].data = [];
    trainingChart.data.datasets[1].data = [];
    trainingChart.update();

    // Reset metrics
    document.getElementById('current-episode').textContent = '0';
    document.getElementById('latest-reward').textContent = '0.0';
    document.getElementById('moving-avg').textContent = '0.0';

    // Show training alert
    const alert = document.getElementById('training-alert');
    const statusText = document.getElementById('status-text');
    alert.classList.remove('d-none', 'alert-success');
    alert.classList.add('alert-info');
    statusText.textContent = 'Starting training...';

    // Update buttons
    document.getElementById('start-training-btn').classList.add('d-none');
    document.getElementById('stop-training-btn').classList.remove('d-none');

    try {
        // Start training
        const response = await fetch('/api/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ agent, env, episodes })
        });

        if (!response.ok) {
            throw new Error('Failed to start training');
        }

        statusText.textContent = `Training ${agent.toUpperCase()} on ${env}...`;

        // Connect to event stream
        connectEventStream();

    } catch (error) {
        console.error('Error starting training:', error);
        alert.classList.remove('alert-info');
        alert.classList.add('alert-danger');
        statusText.textContent = 'Error: ' + error.message;
        resetButtons();
    }
}

// Connect to training event stream
function connectEventStream() {
    if (eventSource) {
        eventSource.close();
    }

    eventSource = new EventSource('/api/training/stream');

    eventSource.onmessage = function(event) {
        const data = JSON.parse(event.data);

        if (data.error) {
            console.error('Training error:', data.error);
            const alert = document.getElementById('training-alert');
            alert.classList.remove('alert-info');
            alert.classList.add('alert-danger');
            document.getElementById('status-text').textContent = 'Error: ' + data.error;
            resetButtons();
            eventSource.close();
            return;
        }

        if (data.complete) {
            const alert = document.getElementById('training-alert');
            alert.classList.remove('alert-info');
            alert.classList.add('alert-success');
            document.getElementById('status-text').textContent =
                `Training complete! Final average: ${data.final_avg.toFixed(2)}`;
            resetButtons();
            eventSource.close();
            return;
        }

        // Update chart
        if (data.episode) {
            trainingData.episodes.push(data.episode);
            trainingData.rewards.push(data.reward);
            trainingData.movingAvg.push(data.moving_avg);

            trainingChart.data.labels.push(data.episode);
            trainingChart.data.datasets[0].data.push(data.reward);
            trainingChart.data.datasets[1].data.push(data.moving_avg);

            // Keep only last 100 points for performance
            if (trainingChart.data.labels.length > 100) {
                trainingChart.data.labels.shift();
                trainingChart.data.datasets[0].data.shift();
                trainingChart.data.datasets[1].data.shift();
            }

            trainingChart.update('none'); // Update without animation for smoothness

            // Update metrics
            document.getElementById('current-episode').textContent = data.episode;
            document.getElementById('latest-reward').textContent = data.reward.toFixed(2);
            document.getElementById('moving-avg').textContent = data.moving_avg.toFixed(2);
        }
    };

    eventSource.onerror = function(error) {
        console.error('EventSource error:', error);
        eventSource.close();
        resetButtons();
    };
}

// Reset buttons
function resetButtons() {
    document.getElementById('start-training-btn').classList.remove('d-none');
    document.getElementById('stop-training-btn').classList.add('d-none');
}

// Run demo
async function runDemo(demoType) {
    const resultsDiv = document.getElementById(demoType + '-results');

    // Show loading
    resultsDiv.innerHTML = `
        <div class="spinner-container">
            <div class="spinner-border text-primary" role="status">
                <span class="visually-hidden">Loading...</span>
            </div>
            <p class="mt-2">Running ${demoType} demo...</p>
        </div>
    `;

    try {
        const response = await fetch(`/api/demo/${demoType}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });

        if (!response.ok) {
            throw new Error('Demo failed');
        }

        const data = await response.json();

        // Display results
        let html = '<div class="demo-results fade-in">';
        html += '<h6><i class="fas fa-check-circle text-success"></i> Results:</h6>';

        if (data.results) {
            data.results.forEach(result => {
                html += '<div class="result-item">';
                html += `<strong>Episode ${result.episode}:</strong> `;
                html += `Reward = ${result.reward.toFixed(2)}`;
                if (result.steps) {
                    html += `, Steps = ${result.steps}`;
                }
                if (result.level !== undefined) {
                    html += `, Level = ${result.level}`;
                }
                html += '</div>';
            });
        }

        if (data.avg_reward) {
            html += `<div class="mt-3"><strong>Average Reward:</strong> ${data.avg_reward.toFixed(2)}</div>`;
        }

        html += '</div>';
        resultsDiv.innerHTML = html;

    } catch (error) {
        console.error('Demo error:', error);
        resultsDiv.innerHTML = `
            <div class="alert alert-danger fade-in">
                <i class="fas fa-exclamation-triangle"></i> Error running demo: ${error.message}
            </div>
        `;
    }
}

// Smooth scroll for navigation
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });
        }
    });
});

// Stop training
document.getElementById('stop-training-btn')?.addEventListener('click', function() {
    if (eventSource) {
        eventSource.close();
    }
    const alert = document.getElementById('training-alert');
    alert.classList.remove('alert-info');
    alert.classList.add('alert-warning');
    document.getElementById('status-text').textContent = 'Training stopped by user';
    resetButtons();
});
