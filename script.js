// script.js
document.addEventListener('DOMContentLoaded', () => {
    const imageUpload = document.getElementById('imageUpload');
    const imagePreview = document.getElementById('imagePreview');
    const imagePlaceholder = document.getElementById('imagePlaceholder');
    const predictButton = document.getElementById('predictButton');
    const resultSection = document.getElementById('resultSection');
    const predictionResult = document.getElementById('predictionResult');
    const confidenceResult = document.getElementById('confidenceResult');
    const confidenceFill = document.getElementById('confidenceFill');
    const descriptionResult = document.getElementById('descriptionResult');
    const saveReportButton = document.getElementById('saveReportButton');
    const canvas = document.getElementById('canvas');
    const loader = document.getElementById('loader');
    const resetButton = document.getElementById('resetButton');
    const predictionChartCanvas = document.getElementById('predictionChart')?.getContext('2d');
    const abcdeContainer = document.getElementById('abcdeResults');

    const webcamButton = document.getElementById('webcamButton');
    const captureButton = document.getElementById('captureButton');
    const webcamElement = document.getElementById('webcam');
    const webcamPlaceholder = document.getElementById('webcamPlaceholder');
    const guideContainer = document.getElementById('guideContainer');
    
    let currentFile = null;
    let predictionChart = null;
    let currentStream = null;

    function showPreview(url) {
        imagePreview.src = url;
        imagePreview.style.display = 'block';
        imagePlaceholder.style.display = 'none';
        resultSection.style.display = 'none';
        saveReportButton.style.display = 'none';
        resetButton.style.display = 'flex';
        predictButton.disabled = false;
    }

    function resetApp() {
        currentFile = null;
        imageUpload.value = '';
        imagePreview.style.display = 'none';
        imagePlaceholder.style.display = 'flex';
        resultSection.style.display = 'none';
        saveReportButton.style.display = 'none';
        predictButton.disabled = true;
        resetButton.style.display = 'none';
        if (predictionChart) { predictionChart.destroy(); predictionChart = null; }

        if (currentStream) {
            currentStream.getTracks().forEach(track => track.stop());
            currentStream = null;
        }
        webcamElement.style.display = 'none';
        webcamPlaceholder.style.display = 'flex';
        guideContainer.style.display = 'none';
        webcamButton.style.display = 'flex';
        captureButton.style.display = 'none';
    }

    async function startWebcam() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
            currentStream = stream;
            webcamElement.srcObject = stream;
            webcamElement.style.display = 'block';
            webcamPlaceholder.style.display = 'none';
            guideContainer.style.display = 'flex';
            webcamButton.style.display = 'none';
            captureButton.style.display = 'flex';
        } catch (err) {
            console.error("Webcam access denied or an error occurred: ", err);
            alert("Could not start the webcam. Please check your camera permissions.");
        }
    }

    function captureImage() {
        const context = canvas.getContext('2d');
        canvas.width = webcamElement.videoWidth;
        canvas.height = webcamElement.videoHeight;
        context.drawImage(webcamElement, 0, 0, canvas.width, canvas.height);

        canvas.toBlob((blob) => {
            if (blob) {
                const capturedFile = new File([blob], "webcam_capture.jpg", { type: 'image/jpeg' });
                currentFile = capturedFile;
                const url = URL.createObjectURL(capturedFile);
                showPreview(url);
                
                if (currentStream) {
                    currentStream.getTracks().forEach(track => track.stop());
                    currentStream = null;
                }
                webcamElement.style.display = 'none';
                webcamPlaceholder.style.display = 'flex';
                guideContainer.style.display = 'none';
                webcamButton.style.display = 'flex';
                captureButton.style.display = 'none';
            } else {
                alert("Failed to capture image from webcam.");
            }
        }, 'image/jpeg');
    }

    imageUpload.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            currentFile = file;
            const url = URL.createObjectURL(file);
            showPreview(url);
            if (currentStream) {
                resetApp();
            }
        }
    });

    resetButton.addEventListener('click', resetApp);
    predictButton.addEventListener('click', () => analyzeImage(currentFile));
    webcamButton.addEventListener('click', startWebcam);
    captureButton.addEventListener('click', captureImage);

    saveReportButton.addEventListener('click', () => {
        const { jsPDF } = window.jspdf;
        html2canvas(document.querySelector('.output-col'), { scale: 2 }).then(canvas => {
            const imgData = canvas.toDataURL('image/png');
            const pdf = new jsPDF('p', 'mm', 'a4');
            const pdfWidth = pdf.internal.pageSize.getWidth();
            const pdfHeight = (canvas.height * pdfWidth) / canvas.width;
            pdf.addImage(imgData, 'PNG', 0, 0, pdfWidth, pdfHeight);
            pdf.save('DermAI_Analysis_Report.pdf');
        });
    });

    async function analyzeImage(file) {
        if (!file) { alert("No image selected."); return; }
        const formData = new FormData();
        formData.append('file', file);
        loader.style.display = 'flex';
        resultSection.style.display = 'none';
        saveReportButton.style.display = 'none';
        predictButton.disabled = true;

        try {
            const response = await fetch('http://127.0.0.1:5000/predict', { method: 'POST', body: formData });
            if (!response.ok) {
                const errData = await response.json().catch(() => ({error: "Server error"}));
                throw new Error(errData.error || "Unknown server error");
            }
            const data = await response.json();
            displayResults(data);
        } catch (err) {
            console.error(err);
            alert(`Error: ${err.message}`);
        } finally {
            loader.style.display = 'none';
            predictButton.disabled = false;
        }
    }

    function displayResults(data) {
        if (!data.results || data.results.length === 0) {
            alert("No results returned from server.");
            return;
        }

        const topResult = data.results[0];
        const confidence = (topResult.confidence * 100).toFixed(2);
        predictionResult.textContent = topResult.display_name;
        confidenceResult.textContent = `${confidence}%`;
        descriptionResult.textContent = topResult.description;
        confidenceFill.style.width = '0%';
        setTimeout(() => { confidenceFill.style.width = `${confidence}%`; }, 50);
        if (topResult.confidence < 0.5) confidenceFill.style.backgroundColor = '#ef4444';
        else if (topResult.confidence < 0.8) confidenceFill.style.backgroundColor = '#f59e0b';
        else confidenceFill.style.backgroundColor = '#10b981';

        const probs = data.class_probabilities || [];
        const labels = data.class_names || [];
        let top4 = labels.map((label, idx) => ({ name: label, prob: probs[idx] })).sort((a,b) => b.prob - a.prob).slice(0, 4);
        const chartLabels = top4.map(x => x.name);
        const chartData = top4.map(x => x.prob * 100);

        if (predictionChart) predictionChart.destroy();
        predictionChart = new Chart(predictionChartCanvas, {
            type: 'bar',
            data: { labels: chartLabels, datasets: [{ label: 'Confidence (%)', data: chartData, backgroundColor: 'rgba(37, 99, 235, 0.7)' }] },
            options: { indexAxis: 'y', scales: { x: { beginAtZero: true, max: 100 } }, plugins: { legend: { display: false } } }
        });

        if (data.abcde_results && abcdeContainer) {
            const abcde = data.abcde_results;
            abcdeContainer.innerHTML = `
                <div class="result-item"><span class="result-label">A - Asymmetry</span><span class="result-value">${abcde.asymmetry || 'N/A'} (Score: ${abcde.asymmetry_score?.toFixed(2) || '-'})</span></div>
                <div class="result-item"><span class="result-label">B - Border</span><span class="result-value">${abcde.border || 'N/A'} (Circularity: ${abcde.circularity?.toFixed(2) || '-'})</span></div>
                <div class="result-item"><span class="result-label">C - Color Variation</span><span class="result-value">${abcde.color || 'N/A'} (StdDev: ${abcde.color_stddev?.toFixed(2) || '-'})</span></div>
            `;
        }

        resultSection.style.display = 'block';
        saveReportButton.style.display = 'flex';
    }
});