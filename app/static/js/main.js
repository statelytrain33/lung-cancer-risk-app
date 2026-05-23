/**
 * LungGuard AI — Frontend Logic
 * Handles form submission, prediction API, gauge animation,
 * SHAP visualization, summary generation, and PDF export.
 */

(function () {
    'use strict';

    // ── DOM Elements ────────────────────────────────────────────
    const form = document.getElementById('riskForm');
    const predictBtn = document.getElementById('predictBtn');
    const btnText = predictBtn.querySelector('.btn-text');
    const btnLoader = document.getElementById('btnLoader');
    const resultsSection = document.getElementById('results');
    const downloadPdfBtn = document.getElementById('downloadPdf');
    const newAssessmentBtn = document.getElementById('newAssessment');
    const energySlider = document.getElementById('ENERGY_LEVEL');
    const energyDisplay = document.getElementById('energyDisplay');

    // SVG gauge
    const gaugeFill = document.getElementById('gaugeFill');
    const gaugePercent = document.getElementById('gaugePercent');
    const gaugeLabel = document.getElementById('gaugeLabel');
    const riskAdvice = document.getElementById('riskAdvice');

    // SHAP & Summary
    const shapChart = document.getElementById('shapChart');
    const summaryContent = document.getElementById('summaryContent');

    // Gauge arc length (semicircle with r=90)
    const GAUGE_ARC_LENGTH = Math.PI * 90; // ~282.74

    // Store last prediction for PDF
    let lastPrediction = null;

    // ── Energy Slider Live Update ───────────────────────────────
    energySlider.addEventListener('input', function () {
        energyDisplay.textContent = this.value;
    });

    // ── Form Submission ─────────────────────────────────────────
    form.addEventListener('submit', async function (e) {
        e.preventDefault();

        // Collect form data
        const data = collectFormData();

        // UI: show loading
        setLoading(true);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (!result.success) {
                throw new Error(result.error || 'Prediction failed');
            }

            // Store for PDF
            lastPrediction = { input: data, result: result };

            // Render results
            renderResults(result);

        } catch (err) {
            alert('Error: ' + err.message);
            console.error('Prediction error:', err);
        } finally {
            setLoading(false);
        }
    });

    // ── Collect Form Data ───────────────────────────────────────
    function collectFormData() {
        // Gender (radio)
        const gender = document.querySelector('input[name="GENDER"]:checked').value;

        // Smoking (select)
        const smoking = document.getElementById('SMOKING').value;

        // Toggles (checkboxes → 0/1)
        const toggleFields = [
            'ALCOHOL_CONSUMPTION', 'EXPOSURE_TO_POLLUTION',
            'THROAT_DISCOMFORT', 'BREATHING_ISSUE',
            'IMMUNE_WEAKNESS', 'MENTAL_STRESS', 'STRESS_IMMUNE',
            'FAMILY_HISTORY', 'SMOKING_FAMILY_HISTORY'
        ];

        const data = {
            GENDER: parseInt(gender),
            SMOKING: parseInt(smoking),
            ENERGY_LEVEL: parseFloat(energySlider.value)
        };

        toggleFields.forEach(function (field) {
            const el = document.getElementById(field);
            data[field] = el && el.checked ? 1 : 0;
        });

        return data;
    }

    // ── Loading State ───────────────────────────────────────────
    function setLoading(loading) {
        predictBtn.disabled = loading;
        if (loading) {
            btnText.textContent = 'Analyzing...';
            btnLoader.classList.remove('hidden');
        } else {
            btnText.textContent = 'Assess My Risk';
            btnLoader.classList.add('hidden');
        }
    }

    // ── Render Results ──────────────────────────────────────────
    function renderResults(result) {
        // Show results section
        resultsSection.classList.remove('hidden');

        // Smooth scroll to results
        setTimeout(function () {
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);

        // Animate cards
        var cards = document.querySelectorAll('.result-card');
        cards.forEach(function (card, i) {
            card.classList.remove('animate-in');
            // Force reflow
            void card.offsetHeight;
            card.style.animationDelay = (i * 0.15) + 's';
            card.classList.add('animate-in');
        });

        // Render gauge
        animateGauge(result.percentage, result.risk_level, result.risk_color);

        // Render advice
        riskAdvice.textContent = result.risk_advice;

        // Render SHAP chart
        renderShapChart(result.shap_values);

        // Render summary
        renderSummary(result);
    }

    // ── Gauge Animation ─────────────────────────────────────────
    function animateGauge(percentage, riskLevel, riskColor) {
        var targetOffset = GAUGE_ARC_LENGTH * (1 - percentage / 100);

        // Reset
        gaugeFill.style.transition = 'none';
        gaugeFill.setAttribute('stroke-dashoffset', GAUGE_ARC_LENGTH);
        gaugePercent.textContent = '0%';

        // Animate after brief delay
        requestAnimationFrame(function () {
            requestAnimationFrame(function () {
                gaugeFill.style.transition = 'stroke-dashoffset 1.2s cubic-bezier(0.4, 0, 0.2, 1)';
                gaugeFill.setAttribute('stroke-dashoffset', targetOffset);

                // Animate percentage counter
                animateCounter(gaugePercent, 0, percentage, 1200);

                // Set risk level label and color
                gaugeLabel.textContent = riskLevel.toUpperCase() + ' RISK';
                gaugeLabel.setAttribute('fill', riskColor);
            });
        });
    }

    // ── Counter Animation ───────────────────────────────────────
    function animateCounter(element, start, end, duration) {
        var startTime = null;

        function step(timestamp) {
            if (!startTime) startTime = timestamp;
            var progress = Math.min((timestamp - startTime) / duration, 1);
            // Ease out cubic
            var eased = 1 - Math.pow(1 - progress, 3);
            var current = start + (end - start) * eased;
            element.textContent = current.toFixed(1) + '%';
            if (progress < 1) {
                requestAnimationFrame(step);
            }
        }

        requestAnimationFrame(step);
    }

    // ── SHAP Chart Rendering ────────────────────────────────────
    function renderShapChart(shapValues) {
        shapChart.innerHTML = '';

        if (!shapValues || shapValues.length === 0) return;

        var maxVal = Math.max.apply(null, shapValues.map(function (s) {
            return Math.abs(s.shap_value);
        }));

        if (maxVal === 0) maxVal = 1;

        shapValues.forEach(function (item, index) {
            var row = document.createElement('div');
            row.className = 'shap-row';
            row.style.animationDelay = (index * 0.06) + 's';

            // Feature label
            var label = document.createElement('div');
            label.className = 'shap-label';
            label.textContent = item.label;
            label.title = item.label + ': ' + item.display_value;

            // Bar wrapper
            var barWrapper = document.createElement('div');
            barWrapper.className = 'shap-bar-wrapper';

            // Bar
            var bar = document.createElement('div');
            var widthPercent = (Math.abs(item.shap_value) / maxVal) * 100;
            bar.className = 'shap-bar ' + (item.shap_value >= 0 ? 'positive' : 'negative');

            // Animate width
            bar.style.width = '0%';
            setTimeout(function (b, w) {
                return function () {
                    b.style.width = Math.max(w, 2) + '%';
                };
            }(bar, widthPercent), 200 + index * 60);

            barWrapper.appendChild(bar);

            // Value label
            var value = document.createElement('div');
            value.className = 'shap-value ' + (item.shap_value >= 0 ? 'positive' : 'negative');
            var sign = item.shap_value >= 0 ? '+' : '';
            value.textContent = sign + (item.shap_value * 100).toFixed(1) + '%';

            row.appendChild(label);
            row.appendChild(barWrapper);
            row.appendChild(value);
            shapChart.appendChild(row);
        });
    }

    // ── Summary Rendering ───────────────────────────────────────
    function renderSummary(result) {
        var html = '';

        // Risk score sentence
        html += '<p style="margin-bottom:12px">';
        html += 'Your predicted pulmonary disease risk is ';
        html += '<strong style="color:' + result.risk_color + '">' + result.percentage + '%</strong>';
        html += ' (<strong style="color:' + result.risk_color + '">' + result.risk_level + ' Risk</strong>).';
        html += '</p>';

        // SHAP-based summary
        if (result.summary) {
            var formatted = result.summary.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            html += '<p style="margin-bottom:12px">' + formatted + '</p>';
        }

        // Top factors
        var topRisk = result.shap_values.filter(function (s) { return s.shap_value > 0; }).slice(0, 3);
        var topProtect = result.shap_values.filter(function (s) { return s.shap_value < 0; }).slice(0, 3);

        if (topRisk.length > 0) {
            html += '<p style="margin-bottom:8px"><strong style="color:var(--risk-increase)">Top Risk Factors:</strong></p>';
            html += '<ul style="margin-bottom:12px;padding-left:20px">';
            topRisk.forEach(function (s) {
                html += '<li>' + s.label + ' (' + s.display_value + ') — ';
                html += '<span style="color:var(--risk-increase)">+' + (s.shap_value * 100).toFixed(1) + '% risk</span></li>';
            });
            html += '</ul>';
        }

        if (topProtect.length > 0) {
            html += '<p style="margin-bottom:8px"><strong style="color:var(--risk-decrease)">Protective Factors:</strong></p>';
            html += '<ul style="margin-bottom:12px;padding-left:20px">';
            topProtect.forEach(function (s) {
                html += '<li>' + s.label + ' (' + s.display_value + ') — ';
                html += '<span style="color:var(--risk-decrease)">' + (s.shap_value * 100).toFixed(1) + '% risk</span></li>';
            });
            html += '</ul>';
        }

        summaryContent.innerHTML = html;
    }

    // ── PDF Download ────────────────────────────────────────────
    downloadPdfBtn.addEventListener('click', async function () {
        if (!lastPrediction) return;

        downloadPdfBtn.disabled = true;
        downloadPdfBtn.querySelector('.btn-text').textContent = 'Generating PDF...';

        try {
            var resultsContent = document.getElementById('results-content');

            // Capture results as image
            var canvas = await html2canvas(resultsContent, {
                backgroundColor: '#0c1220',
                scale: 2,
                useCORS: true,
                logging: false
            });

            var imgData = canvas.toDataURL('image/png');
            var pdf = new jspdf.jsPDF('p', 'mm', 'a4');

            var pageWidth = pdf.internal.pageSize.getWidth();
            var pageHeight = pdf.internal.pageSize.getHeight();
            var margin = 15;
            var contentWidth = pageWidth - 2 * margin;

            // ── Header ──
            pdf.setFillColor(12, 18, 32);
            pdf.rect(0, 0, pageWidth, pageHeight, 'F');

            pdf.setFontSize(20);
            pdf.setTextColor(226, 232, 240);
            pdf.text('LungGuard AI', margin, 20);

            pdf.setFontSize(11);
            pdf.setTextColor(148, 163, 184);
            pdf.text('Lung Cancer Risk Assessment Report', margin, 28);

            // Date
            var now = new Date();
            var dateStr = now.toLocaleDateString('en-US', {
                year: 'numeric', month: 'long', day: 'numeric',
                hour: '2-digit', minute: '2-digit'
            });
            pdf.setFontSize(9);
            pdf.text('Generated: ' + dateStr, margin, 35);

            // Divider
            pdf.setDrawColor(99, 102, 241);
            pdf.setLineWidth(0.3);
            pdf.line(margin, 39, pageWidth - margin, 39);

            // ── Risk Score ──
            var result = lastPrediction.result;
            pdf.setFontSize(14);
            pdf.setTextColor(226, 232, 240);
            pdf.text('Risk Score: ' + result.percentage + '% (' + result.risk_level + ')', margin, 48);

            // ── Input Summary ──
            pdf.setFontSize(11);
            pdf.setTextColor(148, 163, 184);
            pdf.text('Input Summary:', margin, 58);

            pdf.setFontSize(9);
            var y = 64;
            var input = lastPrediction.input;
            var labels = {
                GENDER: 'Gender', SMOKING: 'Smoking Status',
                ALCOHOL_CONSUMPTION: 'Alcohol Consumption', EXPOSURE_TO_POLLUTION: 'Pollution Exposure',
                THROAT_DISCOMFORT: 'Throat Discomfort', BREATHING_ISSUE: 'Breathing Difficulties',
                ENERGY_LEVEL: 'Energy Level', IMMUNE_WEAKNESS: 'Immune Weakness',
                MENTAL_STRESS: 'Mental Stress', STRESS_IMMUNE: 'Stress-Immune Issues',
                FAMILY_HISTORY: 'Family Lung Disease', SMOKING_FAMILY_HISTORY: 'Family Smoking'
            };

            Object.keys(labels).forEach(function (key) {
                var val = input[key];
                var display;
                if (key === 'GENDER') display = val === 1 ? 'Male' : 'Female';
                else if (key === 'SMOKING') display = ['Never', 'Former', 'Current'][val];
                else if (key === 'ENERGY_LEVEL') display = val.toString();
                else display = val === 1 ? 'Yes' : 'No';

                pdf.text('  ' + labels[key] + ': ' + display, margin, y);
                y += 5;
            });

            // ── Results Image ──
            y += 5;
            var imgWidth = contentWidth;
            var imgHeight = (canvas.height / canvas.width) * imgWidth;

            // Check if image fits on page, scale down if needed
            var maxImgHeight = pageHeight - y - 30;
            if (imgHeight > maxImgHeight) {
                imgHeight = maxImgHeight;
                imgWidth = (canvas.width / canvas.height) * imgHeight;
            }

            pdf.addImage(imgData, 'PNG', margin, y, imgWidth, imgHeight);

            // ── Disclaimer ──
            var disclaimerY = pageHeight - 18;
            pdf.setFontSize(7);
            pdf.setTextColor(100, 116, 139);
            pdf.text(
                'Disclaimer: This tool is for educational purposes only. It does not constitute medical advice. Consult a healthcare professional.',
                margin, disclaimerY
            );
            pdf.text('WQD7001 Group 8 - Data Science Project | Model: Random Forest (Accuracy: 90.1%)', margin, disclaimerY + 4);

            // Save
            pdf.save('LungGuard_AI_Report_' + now.toISOString().slice(0, 10) + '.pdf');

        } catch (err) {
            console.error('PDF generation error:', err);
            alert('Failed to generate PDF: ' + err.message);
        } finally {
            downloadPdfBtn.disabled = false;
            downloadPdfBtn.querySelector('.btn-text').textContent = 'Download PDF Report';
        }
    });

    // ── New Assessment ──────────────────────────────────────────
    newAssessmentBtn.addEventListener('click', function () {
        resultsSection.classList.add('hidden');
        form.reset();
        energyDisplay.textContent = '55';
        lastPrediction = null;

        // Scroll to top
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });

})();
