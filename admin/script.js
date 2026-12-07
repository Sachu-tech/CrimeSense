
"use strict";

const API_URL = "http://127.0.0.1:8000";

let token = localStorage.getItem("adminToken");

if (!token) {
    const notice = document.createElement("div");
    notice.style.cssText = "position:fixed;inset:0;z-index:99999;display:flex;align-items:center;justify-content:center;padding:24px;background:#f4f6f9;color:#222;font:16px Arial,sans-serif;text-align:center";
    notice.innerHTML = '<div style="max-width:520px;background:white;padding:28px;border-radius:12px;box-shadow:0 4px 20px #0002"><h2>Admin login required</h2><p>No admin login token was found in this browser. Please open your login page and sign in first.</p><p>If login.html does not exist, open the correct login page or check that your login script saves the token as <code>adminToken</code>.</p><button id="goToLogin" type="button">Open login page</button></div>';
    document.body.appendChild(notice);
    document.getElementById("goToLogin").addEventListener("click", () => { window.location.href = "login.html"; });
} else {

let allComplaints = [];
let displayedComplaints = [];

let categoryChart = null;
let priorityChart = null;
let statusChart = null;

const complaintsTable = document.getElementById("complaintsTable");
const searchInput = document.getElementById("searchInput");
const statusFilter = document.getElementById("statusFilter");
const priorityFilter = document.getElementById("priorityFilter");
const verificationFilter = document.getElementById("verificationFilter");
const refreshBtn = document.getElementById("refreshBtn");
const archiveViewFilter = document.getElementById("archiveViewFilter");
const bulkArchiveBtn = document.getElementById("bulkArchiveBtn");
const archiveHistoryBtn = document.getElementById("archiveHistoryBtn");
const restoreSelectedBtn = document.getElementById("restoreSelectedBtn");
const selectAllComplaints = document.getElementById("selectAllComplaints");
const archiveHistorySection = document.getElementById("archiveHistorySection");
const archiveHistoryTable = document.getElementById("archiveHistoryTable");
const detailsModal = document.getElementById("detailsModal");
const complaintDetails = document.getElementById("complaintDetails");

// Escape values before inserting them into HTML.
function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[character]);
}

function getCurrentView() {
    return archiveViewFilter.value === "archived" ? "archived" : "active";
}

function getAuthHeaders() {
    return {
        Authorization: `Bearer ${token}`
    };
}

// Common API request function.
async function apiRequest(path, options = {}) {
    const response = await fetch(`${API_URL}${path}`, {
        ...options,
        headers: {
            ...getAuthHeaders(),
            ...(options.headers || {})
        }
    });

    if (response.status === 401 || response.status === 403) {
        localStorage.removeItem("adminToken");
        token = null;
        window.location.href = "login.html";
        throw new Error("Your session expired. Please log in again.");
    }

    const responseText = await response.text();
    let data = null;

    if (responseText) {
        try {
            data = JSON.parse(responseText);
        } catch {
            data = responseText;
        }
    }

    if (!response.ok) {
        throw new Error(
            (data && typeof data === "object" && (data.detail || data.message)) ||
            (typeof data === "string" && data) ||
            `Request failed (${response.status}).`
        );
    }

    return data;
}

function showError(message) {
    alert(message);
}

function formatDate(value) {
    if (!value) return "—";

    const date = new Date(value);

    return Number.isNaN(date.getTime())
        ? String(value)
        : date.toLocaleDateString();
}

function formatDateTime(value) {
    if (!value) return "—";

    const date = new Date(value);

    return Number.isNaN(date.getTime())
        ? String(value)
        : date.toLocaleString();
}

function normalizeStatus(value) {
    return String(value || "Pending").trim();
}

function normalizePriority(value) {
    const priority = String(value || "Medium").trim();

    return priority.charAt(0).toUpperCase() +
        priority.slice(1).toLowerCase();
}

function normalizeVerification(value) {
    return String(value || "Pending Review").trim();
}

function getComplaintId(complaint) {
    return complaint.complaint_id || complaint.id || "";
}

function formatConfidence(value) {
    if (value === null || value === undefined || value === "") {
        return "Unavailable";
    }

    const number = Number(value);

    if (!Number.isFinite(number) || number < 0 || number > 100) {
        return "Unavailable";
    }

    const className = number < 70
        ? "confidence-low"
        : "confidence-good";

    return `<span class="${className}">${number.toFixed(2)}%</span>`;
}

function formatConfidenceText(value) {
    if (value === null || value === undefined || value === "") {
        return "Unavailable";
    }

    const number = Number(value);

    return Number.isFinite(number) && number >= 0 && number <= 100
        ? `${number.toFixed(2)}%`
        : "Unavailable";
}

function getVerificationClass(value) {
    const status = normalizeVerification(value).toLowerCase();

    if (status === "verified") return "verification-verified";
    if (status === "corrected") return "verification-corrected";
    if (status === "needs review") return "verification-needs-review";

    return "verification-pending";
}

function statusClass(status) {
    return `status-${normalizeStatus(status).toLowerCase().replace(/\s+/g, "-")}`;
}

function getEvidence(complaint) {
    return complaint.evidence_url ||
        complaint.evidence_path ||
        complaint.evidence ||
        null;
}

function getEvidenceURL(path) {
    if (
        typeof path === "string" &&
        /^\/evidence\/[A-Za-z0-9_-]+\.(jpg|jpeg|png)$/i.test(path)
    ) {
        return `${API_URL}${path}`;
    }

    return null;
}

function selectedIds() {
    return Array.from(
        document.querySelectorAll(".complaint-select:checked")
    ).map(checkbox => checkbox.value);
}

function tableMessage(message, colspan = 12) {
    complaintsTable.innerHTML = `
        <tr>
            <td colspan="${colspan}">${escapeHTML(message)}</td>
        </tr>
    `;
}

function setText(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = String(value);
    }
}

function closeModal() {
    detailsModal.style.display = "none";
    detailsModal.setAttribute("aria-hidden", "true");
}

function closeArchiveHistory() {
    archiveHistorySection.hidden = true;
}

// Load complaints from the backend.
async function loadComplaints() {
    tableMessage("Loading complaints...");

    try {
        const endpoint = getCurrentView() === "archived"
            ? "/complaints/archived"
            : "/complaints";

        const data = await apiRequest(endpoint);

        allComplaints = Array.isArray(data)
            ? data
            : Array.isArray(data?.complaints)
                ? data.complaints
                : [];

        applyFilters();
        updateStats();
        updateCharts();
        updateArchiveControls();

    } catch (error) {
        console.error(error);

        allComplaints = [];
        displayedComplaints = [];

        tableMessage(`Could not load complaints: ${error.message}`);
        updateArchiveControls();
    }
}

// Search and filter complaints.
function applyFilters() {
    const query = (searchInput.value || "").trim().toLowerCase();
    const status = statusFilter.value;
    const priority = priorityFilter.value;
    const verification = verificationFilter.value;

    displayedComplaints = allComplaints.filter(complaint => {
        const fields = [
            getComplaintId(complaint),
            complaint.summary,
            complaint.category,
            complaint.location,
            complaint.complaint,
            complaint.name,
            complaint.phone
        ].map(value => String(value || "").toLowerCase());

        return (
            (!query || fields.some(value => value.includes(query))) &&
            (!status ||
                normalizeStatus(complaint.status).toLowerCase() === status.toLowerCase()) &&
            (!priority ||
                normalizePriority(complaint.priority).toLowerCase() === priority.toLowerCase()) &&
            (!verification ||
                normalizeVerification(complaint.verification_status).toLowerCase() === verification.toLowerCase())
        );
    });

    renderComplaints();
}

// Display complaints in the table.
function renderComplaints() {
    if (!displayedComplaints.length) {
        tableMessage(
            getCurrentView() === "archived"
                ? "No archived complaints found."
                : "No complaints match your filters."
        );

        selectAllComplaints.checked = false;
        updateArchiveControls();
        return;
    }

    const archived = getCurrentView() === "archived";

    complaintsTable.innerHTML = displayedComplaints.map(complaint => {
        const id = escapeHTML(getComplaintId(complaint));
        const priority = normalizePriority(complaint.priority);
        const status = normalizeStatus(complaint.status);
        const verification = normalizeVerification(
            complaint.verification_status
        );

        const evidenceURL = getEvidenceURL(getEvidence(complaint));

        const evidenceCell = evidenceURL
            ? `<a href="${escapeHTML(evidenceURL)}" target="_blank" rel="noopener noreferrer">View Evidence</a>`
            : "No evidence";

        const statusCell = archived
            ? escapeHTML(status)
            : `
                <select
                    class="status-select ${statusClass(status)}"
                    data-id="${id}"
                    aria-label="Update status for ${id}"
                >
                    ${["Pending", "In Progress", "Resolved", "Finished"]
                        .map(option => `
                            <option value="${option}"
                                ${status.toLowerCase() === option.toLowerCase() ? "selected" : ""}>
                                ${option}
                            </option>
                        `).join("")}
                </select>
            `;

        const action = archived
            ? `<button type="button" class="restore-one-btn" data-id="${id}">Restore</button>`
            : `<button type="button" class="archive-one-btn" data-id="${id}">Archive</button>`;

        return `
            <tr>
                <td>
                    <input
                        type="checkbox"
                        class="complaint-select"
                        value="${id}"
                        aria-label="Select complaint ${id}"
                    >
                </td>

                <td>${id}</td>
                <td>${escapeHTML(complaint.summary || "—")}</td>
                <td>${escapeHTML(complaint.category || "—")}</td>
                <td>${formatConfidence(complaint.category_confidence)}</td>

                <td>
                    <span class="priority-${escapeHTML(priority.toLowerCase())}">
                        ${escapeHTML(priority)}
                    </span>
                </td>

                <td>${formatConfidence(complaint.priority_confidence)}</td>

                <td>
                    <span class="verification-badge ${getVerificationClass(verification)}">
                        ${escapeHTML(verification)}
                    </span>
                </td>

                <td>${statusCell}</td>
                <td>${escapeHTML(complaint.location || "—")}</td>
                <td>${evidenceCell}</td>

                <td>
                    <button
                        type="button"
                        class="view-complaint-btn"
                        data-id="${id}"
                    >View</button>
                    ${action}
                </td>
            </tr>
        `;
    }).join("");

    selectAllComplaints.checked = false;
    updateArchiveControls();
}

// View complete complaint information.
function viewComplaint(id) {
    const complaint = allComplaints.find(
        item => String(getComplaintId(item)) === String(id)
    );

    if (!complaint) {
        return showError("Could not find that complaint.");
    }

    const evidenceURL = getEvidenceURL(getEvidence(complaint));

    const evidenceHTML = evidenceURL
        ? `
            <p><strong>Evidence:</strong></p>
            <a href="${escapeHTML(evidenceURL)}" target="_blank" rel="noopener noreferrer">
                <img
                    src="${escapeHTML(evidenceURL)}"
                    alt="Complaint evidence"
                    class="evidence-preview"
                >
            </a>
        `
        : "<p><strong>Evidence:</strong> None attached</p>";

    const fields = [
        ["Complaint ID", getComplaintId(complaint)],
        ["Name", complaint.name || "Not provided"],
        ["Phone", complaint.phone || "Not provided"],
        ["Incident Date", formatDate(complaint.incident_date)],
        ["Incident Time", complaint.incident_time || "—"],
        ["Location", complaint.location || "—"],
        ["Category", complaint.category || "—"],
        ["Category Confidence", formatConfidenceText(complaint.category_confidence)],
        ["Other Crime", complaint.other_crime || "—"],
        ["Priority", complaint.priority || "—"],
        ["Priority Confidence", formatConfidenceText(complaint.priority_confidence)],
        ["Verification Status", normalizeVerification(complaint.verification_status)],
        ["Status", complaint.status || "Pending"],
        ["Archived", complaint.is_deleted ? "Yes" : "No"],
        ["AI Summary", complaint.summary || "—"],
        ["Complaint Description", complaint.complaint || "—"],
        ["Submitted At", formatDateTime(complaint.created_at)]
    ];

    complaintDetails.innerHTML = fields.map(([label, value]) => `
        <p>
            <strong>${escapeHTML(label)}:</strong><br>
            ${escapeHTML(value)}
        </p>
    `).join("") + evidenceHTML;

    detailsModal.style.display = "block";
    detailsModal.setAttribute("aria-hidden", "false");
}

// Update complaint status.
async function changeStatus(id, status) {
    if (getCurrentView() === "archived") return;

    try {
        await apiRequest(
            `/complaints/${encodeURIComponent(id)}/status`,
            {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ status })
            }
        );

        const complaint = allComplaints.find(
            item => String(getComplaintId(item)) === String(id)
        );

        if (complaint) {
            complaint.status = status;
        }

        applyFilters();
        updateStats();
        updateCharts();

    } catch (error) {
        showError(`Could not update complaint status: ${error.message}`);
        await loadComplaints();
    }
}

// Archive one complaint.
async function archiveOne(id) {
    if (!confirm(`Archive complaint ${id}? It can be restored later.`)) {
        return;
    }

    try {
        await apiRequest(
            `/complaints/${encodeURIComponent(id)}/archive`,
            { method: "POST" }
        );

        alert(`Complaint ${id} archived.`);
        await loadComplaints();

    } catch (error) {
        showError(`Could not archive complaint: ${error.message}`);
    }
}

// Archive selected complaints.
async function archiveSelected() {
    const ids = selectedIds();

    if (!ids.length) {
        return showError("Select at least one complaint first.");
    }

    if (!confirm(`Archive ${ids.length} selected complaint(s)?`)) {
        return;
    }

    try {
        const result = await apiRequest("/complaints/archive-bulk", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ complaint_ids: ids })
        });

        alert(result?.message || `${ids.length} complaint(s) processed for archiving.`);
        await loadComplaints();

    } catch (error) {
        showError(`Could not archive selected complaints: ${error.message}`);
    }
}

// Restore one complaint.
async function restoreOne(id) {
    if (!confirm(`Restore complaint ${id} to the active list?`)) {
        return;
    }

    try {
        await apiRequest(
            `/complaints/${encodeURIComponent(id)}/restore`,
            { method: "POST" }
        );

        alert(`Complaint ${id} restored.`);
        await loadComplaints();

    } catch (error) {
        showError(`Could not restore complaint: ${error.message}`);
    }
}

// Restore multiple selected complaints.
async function restoreSelected() {
    const ids = selectedIds();

    if (!ids.length) {
        return showError("Select at least one archived complaint first.");
    }

    if (!confirm(`Restore ${ids.length} selected complaint(s)?`)) {
        return;
    }

    const failures = [];
    let count = 0;

    for (const id of ids) {
        try {
            await apiRequest(
                `/complaints/${encodeURIComponent(id)}/restore`,
                { method: "POST" }
            );

            count++;

        } catch (error) {
            failures.push(`${id}: ${error.message}`);
        }
    }

    alert(
        failures.length
            ? `${count} restored.\nCould not restore:\n${failures.join("\n")}`
            : `${count} complaint(s) restored successfully.`
    );

    await loadComplaints();
}

// Display archive history.
async function loadArchiveHistory() {
    archiveHistorySection.hidden = false;

    archiveHistoryTable.innerHTML =
        '<tr><td colspan="4">Loading archive history...</td></tr>';

    try {
        const response = await apiRequest("/complaints/archive-audit");

        const records = Array.isArray(response)
            ? response
            : Array.isArray(response?.records)
                ? response.records
                : [];

        archiveHistoryTable.innerHTML = records.length
            ? records.map(record => `
                <tr>
                    <td>${escapeHTML(record.complaint_id || "—")}</td>
                    <td>${escapeHTML(record.action || "ARCHIVED")}</td>
                    <td>${escapeHTML(record.deleted_by || "—")}</td>
                    <td>${escapeHTML(formatDateTime(record.deleted_at))}</td>
                </tr>
            `).join("")
            : '<tr><td colspan="4">No archive history found.</td></tr>';

    } catch (error) {
        archiveHistoryTable.innerHTML = `
            <tr>
                <td colspan="4">${escapeHTML(error.message)}</td>
            </tr>
        `;
    }
}

// Update dashboard statistics.
function updateStats() {
    if (getCurrentView() === "archived") {
        [
            "totalComplaints",
            "pendingComplaints",
            "inProgressComplaints",
            "resolvedComplaints",
            "highPriorityComplaints"
        ].forEach(id => setText(id, "—"));

        return;
    }

    const complaints = allComplaints.filter(
        complaint => !complaint.is_deleted
    );

    setText("totalComplaints", complaints.length);

    setText(
        "pendingComplaints",
        complaints.filter(
            complaint => normalizeStatus(complaint.status).toLowerCase() === "pending"
        ).length
    );

    setText(
        "inProgressComplaints",
        complaints.filter(
            complaint => normalizeStatus(complaint.status).toLowerCase() === "in progress"
        ).length
    );

    setText(
        "resolvedComplaints",
        complaints.filter(
            complaint => ["resolved", "finished"].includes(
                normalizeStatus(complaint.status).toLowerCase()
            )
        ).length
    );

    setText(
        "highPriorityComplaints",
        complaints.filter(
            complaint => normalizePriority(complaint.priority) === "High"
        ).length
    );
}

// Update dashboard charts using Chart.js.
function updateCharts() {
    if (typeof Chart === "undefined" || getCurrentView() === "archived") {
        return;
    }

    const categoryCanvas = document.getElementById("categoryChart");
    const priorityCanvas = document.getElementById("priorityChart");
    const statusCanvas = document.getElementById("statusChart");

    const categories = {};
    const priorities = { High: 0, Medium: 0, Low: 0 };
    const statuses = {
        Pending: 0,
        "In Progress": 0,
        Resolved: 0,
        Finished: 0
    };

    allComplaints.filter(complaint => !complaint.is_deleted).forEach(complaint => {
        const category = complaint.category || "Uncategorized";

        categories[category] = (categories[category] || 0) + 1;

        const priority = normalizePriority(complaint.priority);

        if (Object.hasOwn(priorities, priority)) {
            priorities[priority]++;
        }

        const status = normalizeStatus(complaint.status);

        if (Object.hasOwn(statuses, status)) {
            statuses[status]++;
        }
    });

    if (categoryCanvas) {
        if (categoryChart) categoryChart.destroy();

        categoryChart = new Chart(categoryCanvas, {
            type: "bar",
            data: {
                labels: Object.keys(categories),
                datasets: [{
                    label: "Complaints",
                    data: Object.values(categories)
                }]
            },
            options: {
                responsive: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: { precision: 0 }
                    }
                }
            }
        });
    }

    if (priorityCanvas) {
        if (priorityChart) priorityChart.destroy();

        priorityChart = new Chart(priorityCanvas, {
            type: "doughnut",
            data: {
                labels: Object.keys(priorities),
                datasets: [{
                    data: Object.values(priorities)
                }]
            },
            options: { responsive: true }
        });
    }

    if (statusCanvas) {
        if (statusChart) statusChart.destroy();

        statusChart = new Chart(statusCanvas, {
            type: "pie",
            data: {
                labels: Object.keys(statuses),
                datasets: [{
                    data: Object.values(statuses)
                }]
            },
            options: { responsive: true }
        });
    }
}

// Export complaint records as CSV.
function exportCSV() {
    if (!allComplaints.length) {
        return showError("There are no complaints to export.");
    }

    const columns = [
        ["Complaint ID", complaint => getComplaintId(complaint)],
        ["Name", complaint => complaint.name],
        ["Phone", complaint => complaint.phone],
        ["Incident Date", complaint => complaint.incident_date],
        ["Incident Time", complaint => complaint.incident_time],
        ["Location", complaint => complaint.location],
        ["Description", complaint => complaint.complaint],
        ["Summary", complaint => complaint.summary],
        ["Category", complaint => complaint.category],
        ["Category Confidence (%)", complaint => complaint.category_confidence],
        ["Priority", complaint => complaint.priority],
        ["Priority Confidence (%)", complaint => complaint.priority_confidence],
        ["Verification Status", complaint => complaint.verification_status],
        ["Status", complaint => complaint.status],
        ["Created At", complaint => complaint.created_at],
        ["Archived", complaint => complaint.is_deleted ? "Yes" : "No"]
    ];

    const csvCell = value => {
        let text = String(value ?? "");

        // Reduce the risk of CSV formula injection.
        if (/^[=+\-@\t\r]/.test(text)) {
            text = "'" + text;
        }

        return `"${text.replace(/"/g, '""')}"`;
    };

    const rows = [
        columns.map(([heading]) => csvCell(heading)).join(","),
        ...allComplaints.map(complaint =>
            columns.map(([, getter]) => csvCell(getter(complaint))).join(",")
        )
    ];

    const blob = new Blob(
        ["\uFEFF" + rows.join("\r\n")],
        { type: "text/csv;charset=utf-8;" }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = `crimesense-${getCurrentView()}-complaints.csv`;

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
}

// Update controls for active or archived complaints.
function updateArchiveControls() {
    const archived = getCurrentView() === "archived";

    bulkArchiveBtn.hidden = archived;
    restoreSelectedBtn.hidden = !archived;
    selectAllComplaints.checked = false;
}

// Event listeners.
searchInput.addEventListener("input", applyFilters);
statusFilter.addEventListener("change", applyFilters);
priorityFilter.addEventListener("change", applyFilters);
verificationFilter.addEventListener("change", applyFilters);

refreshBtn.addEventListener("click", loadComplaints);

document.getElementById("clearFiltersBtn").addEventListener("click", () => {
    searchInput.value = "";
    statusFilter.value = "";
    priorityFilter.value = "";
    verificationFilter.value = "";

    applyFilters();
});

archiveViewFilter.addEventListener("change", async () => {
    closeArchiveHistory();

    searchInput.value = "";
    statusFilter.value = "";
    priorityFilter.value = "";
    verificationFilter.value = "";

    await loadComplaints();
});

bulkArchiveBtn.addEventListener("click", archiveSelected);
restoreSelectedBtn.addEventListener("click", restoreSelected);

archiveHistoryBtn.addEventListener("click", loadArchiveHistory);

document.getElementById("closeArchiveHistoryBtn")
    .addEventListener("click", closeArchiveHistory);

selectAllComplaints.addEventListener("change", () => {
    document.querySelectorAll(".complaint-select").forEach(checkbox => {
        checkbox.checked = selectAllComplaints.checked;
    });
});

complaintsTable.addEventListener("change", event => {
    if (event.target.matches(".status-select")) {
        changeStatus(event.target.dataset.id, event.target.value);
    }
});

complaintsTable.addEventListener("click", event => {
    const viewButton = event.target.closest(".view-complaint-btn");
    const archiveButton = event.target.closest(".archive-one-btn");
    const restoreButton = event.target.closest(".restore-one-btn");

    if (viewButton) {
        viewComplaint(viewButton.dataset.id);
    } else if (archiveButton) {
        archiveOne(archiveButton.dataset.id);
    } else if (restoreButton) {
        restoreOne(restoreButton.dataset.id);
    }
});

document.getElementById("closeModalBtn")
    .addEventListener("click", closeModal);

detailsModal.addEventListener("click", event => {
    if (event.target === detailsModal) {
        closeModal();
    }
});

document.addEventListener("keydown", event => {
    if (event.key === "Escape") {
        closeModal();
        closeArchiveHistory();
    }
});

document.getElementById("exportCSVBtn")
    .addEventListener("click", exportCSV);

// Logout.
document.getElementById("logoutBtn").addEventListener("click", async () => {
    try {
        await fetch(`${API_URL}/admin/logout`, {
            method: "POST",
            headers: getAuthHeaders()
        });
    } catch (error) {
        console.warn("Logout request failed:", error);
    } finally {
        localStorage.removeItem("adminToken");
        token = null;
        window.location.href = "login.html";
    }
});

// Start loading complaints.
loadComplaints();

} // End authenticated dashboard code.
