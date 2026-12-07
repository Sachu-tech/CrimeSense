
const form = document.getElementById("complaintForm");
const analyzeBtn = document.getElementById("analyzeBtn");
const submitBtn = document.getElementById("submitBtn");
const categorySelect = document.getElementById("category");
const otherCrimeDiv = document.getElementById("otherCrimeDiv");
const otherCrimeInput = document.getElementById("other_crime");
const priorityInput = document.getElementById("priority");
const summaryInput = document.getElementById("summary");
const resultDiv = document.getElementById("result");
const complaintInput = document.getElementById("complaint");
const charCount = document.getElementById("charCount");
const priorityChip = document.getElementById("priorityChip");
const priorityValue = document.getElementById("priorityValue");
const analyzeLabel = analyzeBtn.querySelector(".btn-label");
const submitLabel = submitBtn.querySelector(".btn-label");
const caseTag = document.getElementById("caseTag");
const deskLabel = document.getElementById("deskLabel");
const stepper = document.getElementById("stepper");

// API URL
const API_URL = "https://linux.tail0ccc10.ts.net:8443";
const trackComplaintId = document.getElementById("trackComplaintId");
const trackBtn = document.getElementById("trackBtn");
const trackingResult = document.getElementById("trackingResult");

// Photo evidence elements
const evidenceInput = document.getElementById("evidence");
const evidencePreview = document.getElementById("evidencePreview");
const evidenceImage = document.getElementById("evidencePreviewImage");
const evidenceFileName = document.getElementById("evidenceFileName");
const evidenceError = document.getElementById("evidenceError");
const removeEvidenceBtn = document.getElementById("removeEvidenceBtn");

const MAX_EVIDENCE_SIZE = 5 * 1024 * 1024;

let analysis = null;

// =====================================
// DESK THEME LABEL
// =====================================

const DESKS = {
    navy: {
        name: "Precinct Navy",
        tagline: "Night desk, steady hands."
    },
    sepia: {
        name: "Case File Sepia",
        tagline: "Every report, on the record."
    },
    watch: {
        name: "Night Watch",
        tagline: "Eyes open till sunrise."
    },
    daybreak: {
        name: "Daybreak Bureau",
        tagline: "Clear light, clear facts."
    },
    amber: {
        name: "Alert Amber",
        tagline: "When minutes matter."
    }
};

(function initDesk() {
    const theme =
        document.documentElement.getAttribute("data-theme") || "navy";

    const desk = DESKS[theme] || DESKS.navy;

    if (deskLabel) {
        const nameElement = deskLabel.querySelector(".desk-name");
        const taglineElement = deskLabel.querySelector(".desk-tagline");

        if (nameElement) nameElement.textContent = desk.name;
        if (taglineElement) taglineElement.textContent = desk.tagline;
    }
})();

// =====================================
// UPDATE STEPS
// =====================================

function updateSteps() {
    const reporterDone =
        document.getElementById("name").value.trim() !== "" ||
        document.getElementById("phone").value.trim() !== "";

    const incidentDone =
        document.getElementById("incident_date").value !== "" &&
        document.getElementById("incident_time").value !== "" &&
        document.getElementById("location").value.trim() !== "";

    const complaintDone = complaintInput.value.trim().length > 0;
    const analyzeDone = analysis !== null;
    const fileDone = submitBtn.dataset.filed === "true";

    const states = {
        reporter: reporterDone ? "done" : "active",

        incident: incidentDone
            ? "done"
            : (complaintDone ? "active" : "upcoming"),

        complaint: complaintDone ? "done" : "active",

        analyze: fileDone
            ? "done"
            : (analyzeDone ? "done" : (complaintDone ? "active" : "upcoming")),

        file: fileDone
            ? "done"
            : (analyzeDone ? "active" : "upcoming")
    };

    if (stepper) {
        stepper.querySelectorAll(".step").forEach((item) => {
            const key = item.dataset.step;

            item.classList.remove("active", "done");

            if (states[key] === "done") {
                item.classList.add("done");
            } else if (states[key] === "active") {
                item.classList.add("active");
            }
        });
    }

    document.querySelectorAll(".field-group").forEach((section) => {
        const key = section.dataset.section;

        if (!key) return;

        section.classList.remove("active", "done");

        if (states[key] === "done") {
            section.classList.add("done");
        } else if (states[key] === "active") {
            section.classList.add("active");
        }
    });
}

// =====================================
// FORM INPUT LISTENERS
// =====================================

[
    "name",
    "phone",
    "incident_date",
    "incident_time",
    "location"
].forEach((id) => {
    const element = document.getElementById(id);

    if (element) {
        element.addEventListener("input", updateSteps);
        element.addEventListener("change", updateSteps);
    }
});

// =====================================
// CHARACTER COUNT
// =====================================

complaintInput.addEventListener("input", () => {
    const len = complaintInput.value.trim().length;

    charCount.textContent =
        `${len} character${len === 1 ? "" : "s"}`;

    // A changed complaint must be analyzed again.
    analysis = null;
    submitBtn.disabled = true;
    updateSteps();
});

// =====================================
// SHOW / HIDE OTHER CRIME
// =====================================

categorySelect.addEventListener("change", () => {
    if (categorySelect.value === "Other Crime") {
        otherCrimeDiv.style.display = "block";
    } else {
        otherCrimeDiv.style.display = "none";
        otherCrimeInput.value = "";
    }

    // Category correction is allowed after analysis.
    updateSteps();
});

// =====================================
// PRIORITY CHIP
// =====================================

function setPriorityChip(priority) {
    if (!priority) {
        priorityChip.hidden = true;
        return;
    }

    priorityChip.hidden = false;
    priorityValue.textContent = priority;

    priorityChip.classList.remove(
        "p-high",
        "p-medium",
        "p-low"
    );

    const p = String(priority).toLowerCase();

    if (p.includes("high")) {
        priorityChip.classList.add("p-high");
    } else if (p.includes("med")) {
        priorityChip.classList.add("p-medium");
    } else {
        priorityChip.classList.add("p-low");
    }
}

// =====================================
// ANALYZE COMPLAINT
// =====================================

analyzeBtn.addEventListener("click", async () => {
    const complaint = complaintInput.value.trim();

    if (!complaint) {
        alert("Please enter a complaint.");
        return;
    }

    const data = {
        name: document.getElementById("name").value.trim(),
        phone: document.getElementById("phone").value.trim(),
        incident_date: document.getElementById("incident_date").value,
        incident_time: document.getElementById("incident_time").value,
        location: document.getElementById("location").value.trim(),
        complaint: complaint
    };

    try {
        analyzeBtn.disabled = true;
        analyzeLabel.textContent = "Analyzing...";

        // Clear any previous analysis before a new request.
        analysis = null;
        submitBtn.disabled = true;

        const response = await fetch(`${API_URL}/analyze`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => null);
            throw new Error(errorData?.detail || "Analyze failed.");
        }

        analysis = await response.json();

        categorySelect.disabled = false;
        submitBtn.disabled = false;

        let found = false;

        for (const option of categorySelect.options) {
            if (
                option.value === analysis.category ||
                option.text === analysis.category
            ) {
                categorySelect.value = option.value || option.text;
                found = true;
                break;
            }
        }

        if (!found) {
            categorySelect.value = "Other Crime";
            otherCrimeDiv.style.display = "block";
            otherCrimeInput.value = analysis.category;
        } else {
            otherCrimeDiv.style.display =
                categorySelect.value === "Other Crime" ? "block" : "none";
        }

        priorityInput.value = analysis.priority;
        summaryInput.value = analysis.summary;

        setPriorityChip(analysis.priority);

        updateSteps();

        // Display prediction and confidence scores.
        resultDiv.innerHTML = `
            <div class="result-card">
                <h2>🔍 AI Prediction</h2>

                <p>
                    <strong>Predicted Category:</strong>
                    ${escapeHTML(analysis.category)}
                </p>

                <p>
                    <strong>Category Confidence:</strong>
                    ${formatConfidence(analysis.category_confidence)}
                </p>

                <p>
                    <strong>Priority:</strong>
                    ${escapeHTML(analysis.priority)}
                </p>

                <p>
                    <strong>Priority Confidence:</strong>
                    ${formatConfidence(analysis.priority_confidence)}
                </p>

                <p><strong>Summary:</strong></p>
                <p>${escapeHTML(analysis.summary)}</p>

                ${
                    analysis.requires_manual_review
                        ? `<p class="result-note">
                            This complaint requires manual review.
                           </p>`
                        : ""
                }

                <p class="result-note">
                    Review the prediction above. You can change the
                    category before filing.
                </p>
            </div>
        `;

    } catch (error) {
        console.error(error);
        analysis = null;
        submitBtn.disabled = true;

        resultDiv.innerHTML = `
            <div class="result-card error">
                <h2>Couldn't analyze this complaint</h2>
                <p>${escapeHTML(error.message)}</p>
            </div>
        `;

        updateSteps();

    } finally {
        analyzeBtn.disabled = false;
        analyzeLabel.textContent = "Analyze complaint";
    }
});

// =====================================
// SUBMIT COMPLAINT
// =====================================

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!analysis) {
        alert("Please analyze the complaint first.");
        return;
    }

    if (
        categorySelect.value === "Other Crime" &&
        otherCrimeInput.value.trim() === ""
    ) {
        alert("Please specify the crime.");
        return;
    }

    // Confidence scores must come from the latest /analyze response.
    if (
        analysis.category_confidence == null ||
        analysis.priority_confidence == null
    ) {
        alert("Confidence scores are missing. Please analyze the complaint again.");
        return;
    }

    const data = {
        name: document.getElementById("name").value.trim(),
        phone: document.getElementById("phone").value.trim(),
        incident_date: document.getElementById("incident_date").value,
        incident_time: document.getElementById("incident_time").value,
        location: document.getElementById("location").value.trim(),
        complaint: complaintInput.value.trim(),

        category: categorySelect.value,

        other_crime:
            categorySelect.value === "Other Crime"
                ? otherCrimeInput.value.trim()
                : "",

        priority: priorityInput.value,
        summary: summaryInput.value,

        // FIX: Include the AI confidence scores.
        category_confidence: analysis.category_confidence,
        priority_confidence: analysis.priority_confidence,

        evidence_data_url: "",
        evidence_filename: ""
    };

    const selectedEvidence =
        evidenceInput?.files?.[0];

    if (selectedEvidence) {
        try {
            if (!["image/jpeg", "image/png"].includes(selectedEvidence.type)) {
                alert("Only JPG and PNG images are allowed.");
                return;
            }

            if (selectedEvidence.size > MAX_EVIDENCE_SIZE) {
                alert("Image must be 5 MB or smaller.");
                return;
            }

            data.evidence_data_url =
                await readEvidenceAsDataURL(selectedEvidence);

            data.evidence_filename = selectedEvidence.name;

        } catch (error) {
            alert(error.message || "Could not read the selected photo.");
            return;
        }
    }

    try {
        submitBtn.disabled = true;
        submitLabel.textContent = "Filing...";

        const response = await fetch(`${API_URL}/submit`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => null);
            throw new Error(errorData?.detail || "Submit failed.");
        }

        const result = await response.json();

        submitBtn.dataset.filed = "true";

        caseTag.textContent = `CASE #${result.complaint_id}`;
        caseTag.classList.add("tag-filed");

        resultDiv.innerHTML = `
            <div class="result-card success">
                <h2>
                    ✅ Complaint Filed
                    <span class="stamp">Filed</span>
                </h2>

                <p>
                    <strong>Complaint ID:</strong>
                    ${escapeHTML(result.complaint_id)}
                </p>

                <p>
                    <strong>Status:</strong>
                    ${escapeHTML(result.status || "Pending")}
                </p>

                <p>
                    <strong>Final Category:</strong>
                    ${escapeHTML(result.category)}
                </p>

                <p>
                    <strong>Category Confidence:</strong>
                    ${formatConfidence(result.category_confidence)}
                </p>

                <p>
                    <strong>Priority:</strong>
                    ${escapeHTML(result.priority)}
                </p>

                <p>
                    <strong>Priority Confidence:</strong>
                    ${formatConfidence(result.priority_confidence)}
                </p>

                <p><strong>Summary:</strong></p>
                <p>${escapeHTML(result.summary)}</p>

                <p>
                    <strong>Verification:</strong>
                    ${escapeHTML(result.verification_status || "Pending Review")}
                </p>

                <p class="result-note">
                    Please save your Complaint ID. You can use it later
                    to track the complaint status.
                </p>
            </div>
        `;

        // Automatically fill the tracking box.
        if (trackComplaintId) {
            trackComplaintId.value = result.complaint_id;
        }

        form.reset();
        clearEvidencePreview();

        categorySelect.disabled = true;
        submitBtn.disabled = true;
        categorySelect.value = "";
        otherCrimeDiv.style.display = "none";
        otherCrimeInput.value = "";
        priorityInput.value = "";
        summaryInput.value = "";
        charCount.textContent = "0 characters";
        priorityChip.hidden = true;

        analysis = null;

        updateSteps();

    } catch (error) {
        console.error(error);

        resultDiv.innerHTML = `
            <div class="result-card error">
                <h2>Couldn't file this complaint</h2>
                <p>${escapeHTML(error.message)}</p>
            </div>
        `;

    } finally {
        submitBtn.disabled = !analysis;
        submitLabel.textContent = "File complaint";
    }
});

// =====================================
// TRACK COMPLAINT
// =====================================

if (trackBtn) {
    trackBtn.addEventListener("click", async () => {
        const complaintId =
            trackComplaintId.value.trim().toUpperCase();

        if (!complaintId) {
            trackingResult.innerHTML = `
                <div class="result-card error">
                    <h2>Complaint ID Required</h2>
                    <p>Please enter your Complaint ID.</p>
                </div>
            `;
            return;
        }

        try {
            trackBtn.disabled = true;
            trackBtn.textContent = "Tracking...";

            const response = await fetch(
                `${API_URL}/track/${encodeURIComponent(complaintId)}`
            );

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Complaint not found.");
            }

            const complaint = data.complaint;
            const status = String(complaint.status || "Pending");

            const statusClass = status
                .toLowerCase()
                .replace(/[^a-z0-9]+/g, "-")
                .replace(/^-|-$/g, "");

            let evidenceHTML = `
                <p><strong>Photo Evidence:</strong> No photo attached.</p>
            `;

            const evidencePath = complaint.evidence_url;

            // Accept only evidence paths served by this backend.
            if (
                typeof evidencePath === "string" &&
                /^\/evidence\/[A-Za-z0-9_-]+\.(jpg|png)$/i.test(evidencePath)
            ) {
                const imageURL = `${API_URL}${evidencePath}`;

                evidenceHTML = `
                    <div class="tracking-evidence">
                        <p><strong>Photo Evidence</strong></p>

                        <a href="${escapeHTML(imageURL)}"
                           target="_blank"
                           rel="noopener noreferrer">

                            <img
                                src="${escapeHTML(imageURL)}"
                                alt="Complaint evidence photo"
                                style="
                                    display: block;
                                    width: 100%;
                                    max-width: 420px;
                                    max-height: 350px;
                                    object-fit: contain;
                                    border-radius: 10px;
                                    border: 1px solid #ccc;
                                    margin-top: 10px;
                                "
                                onerror="this.style.display='none';"
                            >
                        </a>

                        <p class="result-note">
                            Select the photo to open its full-size version.
                        </p>
                    </div>
                `;
            }

            trackingResult.innerHTML = `
                <div class="result-card success tracking-card">
                    <h2>Complaint Status</h2>

                    <p>
                        <strong>Complaint ID:</strong>
                        ${escapeHTML(complaint.complaint_id)}
                    </p>

                    <p>
                        <strong>Current Status:</strong>
                        <span class="status-badge status-${escapeHTML(statusClass)}">
                            ${escapeHTML(status)}
                        </span>
                    </p>

                    <p>
                        <strong>Category:</strong>
                        ${escapeHTML(complaint.category || "Not available")}
                    </p>

                    <p>
                        <strong>Priority:</strong>
                        ${escapeHTML(complaint.priority || "Not available")}
                    </p>

                    <p><strong>Summary:</strong></p>
                    <p>${escapeHTML(complaint.summary || "Not available")}</p>

                    <p>
                        <strong>Incident Date:</strong>
                        ${escapeHTML(complaint.incident_date || "Not available")}
                    </p>

                    <p>
                        <strong>Incident Time:</strong>
                        ${escapeHTML(complaint.incident_time || "Not available")}
                    </p>

                    <p>
                        <strong>Location:</strong>
                        ${escapeHTML(complaint.location || "Not available")}
                    </p>

                    ${evidenceHTML}
                </div>
            `;

        } catch (error) {
            console.error("Tracking error:", error);

            trackingResult.innerHTML = `
                <div class="result-card error">
                    <h2>Unable to Track Complaint</h2>
                    <p>${escapeHTML(error.message || "Please try again.")}</p>
                </div>
            `;

        } finally {
            trackBtn.disabled = false;
            trackBtn.textContent = "Track Complaint";
        }
    });
}

// =====================================
// PHOTO EVIDENCE PREVIEW + VALIDATION
// =====================================

function showEvidenceError(message) {
    evidenceError.textContent = message;
    evidenceError.style.display = "block";
}

function clearEvidencePreview() {
    if (evidenceInput) evidenceInput.value = "";

    if (evidenceImage) evidenceImage.removeAttribute("src");
    if (evidenceFileName) evidenceFileName.textContent = "";
    if (evidencePreview) evidencePreview.style.display = "none";
    if (evidenceError) {
        evidenceError.textContent = "";
        evidenceError.style.display = "none";
    }
}

function readEvidenceAsDataURL(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();

        reader.onload = () => resolve(reader.result);

        reader.onerror = () => {
            reject(new Error("Could not read this image. Please try again."));
        };

        reader.readAsDataURL(file);
    });
}

if (evidenceInput) {
    evidenceInput.addEventListener("change", function () {
        const file = evidenceInput.files[0];

        evidenceError.textContent = "";
        evidenceError.style.display = "none";
        evidencePreview.style.display = "none";

        if (!file) return;

        const allowedTypes = ["image/jpeg", "image/png"];

        if (!allowedTypes.includes(file.type)) {
            showEvidenceError("Only JPG and PNG images are allowed.");
            evidenceInput.value = "";
            return;
        }

        if (file.size > MAX_EVIDENCE_SIZE) {
            showEvidenceError("Image must be 5 MB or smaller.");
            evidenceInput.value = "";
            return;
        }

        const reader = new FileReader();

        reader.onload = function (event) {
            evidenceImage.src = event.target.result;

            evidenceFileName.textContent =
                `${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;

            evidencePreview.style.display = "block";
        };

        reader.onerror = function () {
            showEvidenceError("Could not read this image. Please try again.");
            evidenceInput.value = "";
        };

        reader.readAsDataURL(file);
    });
}

if (removeEvidenceBtn) {
    removeEvidenceBtn.addEventListener("click", clearEvidencePreview);
}

// =====================================
// HELPER FUNCTIONS
// =====================================

function escapeHTML(value) {
    return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function formatConfidence(value) {
    if (value === null || value === undefined || value === "") {
        return "Unavailable";
    }

    const score = Number(value);

    if (!Number.isFinite(score)) {
        return "Unavailable";
    }

    return `${score.toFixed(2)}%`;
}

// =====================================
// INITIAL STATE
// =====================================

otherCrimeDiv.style.display = "none";
updateSteps();