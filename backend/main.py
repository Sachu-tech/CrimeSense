
from fastapi import FastAPI, HTTPException, Header
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import base64
import binascii
import math
import re
import secrets

from passlib.context import CryptContext

from pipeline import run_pipeline

from database import (
    save_complaint,
    get_complaint_by_id,
    get_all_complaints,
    update_complaint_status,
    archive_complaint,
    archive_complaints,
    get_complaint_deletion_audit,
    restore_complaint,
)


# ==========================================================
# CREATE FASTAPI APP
# ==========================================================

app = FastAPI(title="CrimeSense API")

EVIDENCE_DIR = Path(__file__).resolve().parent / "evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/evidence",
    StaticFiles(directory=str(EVIDENCE_DIR)),
    name="evidence",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================================
# ADMIN LOGIN SETTINGS
# ==========================================================

ADMIN_USERNAME = "Sachu"

pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
)

# Development password. Configure a secure secret before deployment.
ADMIN_PASSWORD_HASH = pwd_context.hash("123s")

# Tokens exist only while this backend process is running.
active_tokens = {}


# ==========================================================
# REQUEST MODELS
# ==========================================================

class AdminLogin(BaseModel):
    username: str
    password: str


class Complaint(BaseModel):
    name: str = ""
    phone: str = ""
    incident_date: str = ""
    incident_time: str = ""
    location: str = ""
    complaint: str


class SubmitComplaint(BaseModel):
    name: str = ""
    phone: str = ""
    incident_date: str = ""
    incident_time: str = ""
    location: str = ""

    complaint: str
    category: str
    other_crime: str = ""
    priority: str
    summary: str

    # AI confidence percentages: 0 to 100
    category_confidence: Optional[float] = None
    priority_confidence: Optional[float] = None

    # Optional evidence photo
    evidence_data_url: str = ""
    evidence_filename: str = ""


class StatusUpdate(BaseModel):
    status: str


class BulkArchiveRequest(BaseModel):
    complaint_ids: List[str]


# ==========================================================
# ADMIN AUTHENTICATION
# ==========================================================

def verify_admin_token(authorization: str = Header(None)):
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Admin login required. Please log in first.",
        )

    scheme, separator, token = authorization.partition(" ")

    if (
        scheme.lower() != "bearer"
        or not separator
        or not token.strip()
    ):
        raise HTTPException(
            status_code=401,
            detail=(
                "Invalid authorization header. "
                "Use Bearer followed by your token."
            ),
        )

    username = active_tokens.get(token.strip())

    if username is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired login token. Please log in again.",
        )

    return username


# ==========================================================
# CONFIDENCE SCORE VALIDATION
# ==========================================================

def validate_confidence_scores(category_confidence, priority_confidence):
    for field, score in (
        ("category_confidence", category_confidence),
        ("priority_confidence", priority_confidence),
    ):
        if score is None:
            continue

        if (
            not math.isfinite(score)
            or score < 0
            or score > 100
        ):
            raise HTTPException(
                status_code=400,
                detail=f"{field} must be a percentage between 0 and 100.",
            )


# ==========================================================
# HEALTH CHECK
# ==========================================================

@app.get("/")
def health():
    return {
        "status": "ok",
        "message": "CrimeSense backend is running.",
    }


# ==========================================================
# ADMIN LOGIN
# ==========================================================

@app.post("/admin/login")
def admin_login(data: AdminLogin):
    username_correct = data.username == ADMIN_USERNAME

    password_correct = pwd_context.verify(
        data.password,
        ADMIN_PASSWORD_HASH,
    )

    if not username_correct or not password_correct:
        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password",
        )

    token = secrets.token_urlsafe(32)
    active_tokens[token] = data.username

    return {
        "success": True,
        "message": "Login successful",
        "token": token,
    }


# ==========================================================
# ADMIN LOGOUT
# ==========================================================

@app.post("/admin/logout")
def admin_logout(authorization: str = Header(None)):
    verify_admin_token(authorization)

    token = authorization.partition(" ")[2].strip()
    active_tokens.pop(token, None)

    return {
        "success": True,
        "message": "Logged out successfully",
    }


# ==========================================================
# ANALYZE COMPLAINT
# ==========================================================

@app.post("/analyze")
def analyze(data: Complaint):
    try:
        result = run_pipeline(data.complaint)

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"AI pipeline failed: {e}",
        )

    for key in ("category", "priority", "summary"):
        if key not in result:
            raise HTTPException(
                status_code=500,
                detail=f"AI pipeline did not return '{key}'.",
            )

    category_confidence = result.get("category_confidence")
    priority_confidence = result.get("priority_confidence")

    if (
        category_confidence is not None
        and not isinstance(category_confidence, (int, float))
    ):
        raise HTTPException(
            status_code=500,
            detail="The AI pipeline returned an invalid category confidence score.",
        )

    if (
        priority_confidence is not None
        and not isinstance(priority_confidence, (int, float))
    ):
        raise HTTPException(
            status_code=500,
            detail="The AI pipeline returned an invalid priority confidence score.",
        )

    try:
        validate_confidence_scores(
            category_confidence,
            priority_confidence,
        )
    except HTTPException as e:
        raise HTTPException(
            status_code=500,
            detail=e.detail,
        )

    review_reasons = list(result.get("review_reasons") or [])

    if category_confidence is None:
        review_reasons.append("Category confidence unavailable")
    elif category_confidence < 70:
        review_reasons.append("Low category confidence")

    if priority_confidence is None:
        review_reasons.append("Priority confidence unavailable")
    elif priority_confidence < 70:
        review_reasons.append("Low priority confidence")

    review_reasons = list(dict.fromkeys(review_reasons))

    requires_manual_review = (
        bool(result.get("requires_manual_review", False))
        or bool(review_reasons)
    )

    return {
        "name": data.name,
        "phone": data.phone,
        "incident_date": data.incident_date,
        "incident_time": data.incident_time,
        "location": data.location,

        "category": result["category"],
        "category_confidence": category_confidence,

        "priority": result["priority"],
        "priority_confidence": priority_confidence,

        "summary": result["summary"],

        "requires_manual_review": requires_manual_review,
        "review_reasons": review_reasons,
        "verification_status": (
            "Needs Review"
            if requires_manual_review
            else "Pending Review"
        ),
    }


# ==========================================================
# SUBMIT COMPLAINT AND SAVE OPTIONAL PHOTO
# ==========================================================

@app.post("/submit")
def submit(data: SubmitComplaint):
    raw_time = (data.incident_time or "").strip()

    if not raw_time:
        raise HTTPException(
            status_code=400,
            detail="Please select the incident time before submitting.",
        )

    parsed_time = None

    for time_format in ("%H:%M", "%H:%M:%S"):
        try:
            parsed_time = datetime.strptime(raw_time, time_format)
            break
        except ValueError:
            continue

    if parsed_time is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid incident time.",
        )

    incident_time = parsed_time.strftime("%H:%M:%S")

    # Validate confidence scores.
    category_confidence = data.category_confidence
    priority_confidence = data.priority_confidence

    validate_confidence_scores(
        category_confidence,
        priority_confidence,
    )

    # Missing or low confidence scores require manual review.
    needs_review = (
        category_confidence is None
        or priority_confidence is None
        or category_confidence < 70
        or priority_confidence < 70
    )

    verification_status = (
        "Needs Review"
        if needs_review
        else "Pending Review"
    )

    # Validate evidence before saving the complaint.
    image_bytes = None
    extension = None

    if data.evidence_data_url:
        match = re.fullmatch(
            r"data:(image/(?:jpeg|png));base64,([A-Za-z0-9+/=]+)",
            data.evidence_data_url,
        )

        if not match:
            raise HTTPException(
                status_code=400,
                detail="Upload a valid JPG or PNG photo.",
            )

        mime_type, encoded_image = match.groups()

        try:
            image_bytes = base64.b64decode(
                encoded_image,
                validate=True,
            )
        except (binascii.Error, ValueError):
            raise HTTPException(
                status_code=400,
                detail="Invalid image encoding.",
            )

        if len(image_bytes) > 5 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be 5 MB or smaller.",
            )

        is_jpeg = image_bytes.startswith(b"\xff\xd8\xff")
        is_png = image_bytes.startswith(b"\x89PNG\r\n\x1a\n")

        if not (
            (mime_type == "image/jpeg" and is_jpeg)
            or (mime_type == "image/png" and is_png)
        ):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid JPG or PNG image.",
            )

        extension = ".jpg" if mime_type == "image/jpeg" else ".png"

    # Save the complaint and confidence information to MySQL.
    try:
        complaint_id = save_complaint(
            name=data.name,
            phone=data.phone,
            incident_date=data.incident_date,
            incident_time=incident_time,
            location=data.location,
            complaint=data.complaint,
            summary=data.summary,
            category=data.category,
            other_crime=data.other_crime,
            priority=data.priority,
            category_confidence=category_confidence,
            priority_confidence=priority_confidence,
            verification_status=verification_status,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Database save failed: {e}",
        )

    # Save evidence photo after the complaint is created.
    evidence_url = None

    if image_bytes is not None:
        safe_id = re.sub(
            r"[^A-Za-z0-9_-]",
            "",
            str(complaint_id),
        )

        evidence_path = EVIDENCE_DIR / f"{safe_id}{extension}"

        try:
            evidence_path.write_bytes(image_bytes)
            evidence_url = f"/evidence/{evidence_path.name}"

        except OSError:
            import traceback
            traceback.print_exc()

            raise HTTPException(
                status_code=500,
                detail=(
                    f"Complaint {complaint_id} was saved, "
                    "but its evidence photo could not be saved."
                ),
            )

    return {
        "success": True,
        "complaint_id": complaint_id,
        "name": data.name,
        "phone": data.phone,
        "incident_date": data.incident_date,
        "incident_time": incident_time,
        "location": data.location,
        "category": data.category,
        "other_crime": data.other_crime,
        "priority": data.priority,
        "summary": data.summary,
        "status": "Pending",
        "category_confidence": category_confidence,
        "priority_confidence": priority_confidence,
        "verification_status": verification_status,
        "requires_manual_review": needs_review,
        "evidence_url": evidence_url,
    }


# ==========================================================
# TRACK COMPLAINT
# ==========================================================

@app.get("/track/{complaint_id}")
def track_complaint(complaint_id: str):
    try:
        complaint = get_complaint_by_id(complaint_id)

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve complaint: {e}",
        )

    if complaint is None:
        raise HTTPException(
            status_code=404,
            detail="Complaint not found",
        )

    incident_time = complaint.get("incident_time")

    if incident_time:
        try:
            if hasattr(incident_time, "strftime"):
                complaint["incident_time"] = incident_time.strftime("%I:%M %p")
            else:
                time_string = str(incident_time).split(".")[0]
                parsed_time = None

                for time_format in ("%H:%M:%S", "%H:%M"):
                    try:
                        parsed_time = datetime.strptime(
                            time_string,
                            time_format,
                        )
                        break
                    except ValueError:
                        continue

                complaint["incident_time"] = (
                    parsed_time.strftime("%I:%M %p")
                    if parsed_time
                    else time_string
                )

        except Exception:
            complaint["incident_time"] = str(incident_time)

    safe_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "",
        str(complaint_id),
    )

    for ext in (".jpg", ".png"):
        if (EVIDENCE_DIR / f"{safe_id}{ext}").is_file():
            complaint["evidence_url"] = f"/evidence/{safe_id}{ext}"
            break

    return {
        "success": True,
        "complaint": complaint,
    }


# ==========================================================
# HELPER: FORMAT COMPLAINTS FOR API RESPONSES
# ==========================================================

def format_complaints(complaints):
    for complaint in complaints:
        if complaint.get("complaint_id"):
            safe_id = re.sub(
                r"[^A-Za-z0-9_-]",
                "",
                str(complaint["complaint_id"]),
            )

            for ext in (".jpg", ".png"):
                if (EVIDENCE_DIR / f"{safe_id}{ext}").is_file():
                    complaint["evidence_url"] = f"/evidence/{safe_id}{ext}"
                    break

        for field in ("incident_date", "incident_time", "created_at"):
            if complaint.get(field) is not None:
                complaint[field] = str(complaint[field])

    return complaints


# ==========================================================
# ADMIN: GET ACTIVE COMPLAINTS
# ==========================================================

@app.get("/complaints")
def get_complaints(authorization: str = Header(None)):
    verify_admin_token(authorization)

    try:
        complaints = get_all_complaints()
        return format_complaints(complaints)

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve complaints: {e}",
        )


# ==========================================================
# ADMIN: GET ARCHIVED COMPLAINTS
# ==========================================================

@app.get("/complaints/archived")
def get_archived_complaints(authorization: str = Header(None)):
    verify_admin_token(authorization)

    try:
        complaints = get_all_complaints(include_deleted=True)

        archived = [
            complaint
            for complaint in complaints
            if bool(complaint.get("is_deleted"))
        ]

        return format_complaints(archived)

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not retrieve archived complaints. "
                "Check get_all_complaints() in database.py. "
                f"Details: {e}"
            ),
        )


# ==========================================================
# ADMIN: UPDATE COMPLAINT STATUS
# ==========================================================

@app.put("/complaints/{complaint_id}/status")
def update_status(
    complaint_id: str,
    data: StatusUpdate,
    authorization: str = Header(None),
):
    verify_admin_token(authorization)

    allowed_statuses = ["Pending", "In Progress", "Resolved"]

    if data.status not in allowed_statuses:
        raise HTTPException(
            status_code=400,
            detail="Use Pending, In Progress, or Resolved.",
        )

    try:
        updated = update_complaint_status(
            complaint_id,
            data.status,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not update complaint status: {e}",
        )

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Active complaint not found",
        )

    return {
        "success": True,
        "message": "Complaint status updated successfully",
        "complaint_id": complaint_id,
        "status": data.status,
    }


# ==========================================================
# ADMIN: ARCHIVE ONE COMPLAINT
# ==========================================================

@app.post("/complaints/{complaint_id}/archive")
def archive_one_complaint(
    complaint_id: str,
    authorization: str = Header(None),
):
    admin_username = verify_admin_token(authorization)

    try:
        archived = archive_complaint(
            complaint_id,
            admin_username,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not archive complaint: {e}",
        )

    if not archived:
        raise HTTPException(
            status_code=404,
            detail="Active complaint not found or already archived.",
        )

    return {
        "success": True,
        "message": "Complaint archived successfully.",
        "complaint_id": complaint_id,
        "archived_by": admin_username,
    }


# ==========================================================
# ADMIN: BULK ARCHIVE COMPLAINTS
# ==========================================================

@app.post("/complaints/archive-bulk")
def archive_many_complaints(
    data: BulkArchiveRequest,
    authorization: str = Header(None),
):
    admin_username = verify_admin_token(authorization)

    if not data.complaint_ids:
        raise HTTPException(
            status_code=400,
            detail="Select at least one complaint to archive.",
        )

    if len(data.complaint_ids) > 100:
        raise HTTPException(
            status_code=400,
            detail="Archive at most 100 complaints per request.",
        )

    try:
        archived_count = archive_complaints(
            data.complaint_ids,
            admin_username,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not archive complaints: {e}",
        )

    return {
        "success": True,
        "message": f"{archived_count} complaint(s) archived.",
        "archived_count": archived_count,
        "archived_by": admin_username,
    }


# ==========================================================
# ADMIN: VIEW ARCHIVE HISTORY
# ==========================================================

@app.get("/complaints/archive-audit")
def archive_audit(authorization: str = Header(None)):
    verify_admin_token(authorization)

    try:
        records = get_complaint_deletion_audit()

        for record in records:
            if record.get("deleted_at") is not None:
                record["deleted_at"] = str(record["deleted_at"])

        return {
            "success": True,
            "records": records,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve archive history: {e}",
        )


# ==========================================================
# ADMIN: RESTORE ARCHIVED COMPLAINT
# ==========================================================

@app.post("/complaints/{complaint_id}/restore")
def restore_archived_complaint(
    complaint_id: str,
    authorization: str = Header(None),
):
    admin_username = verify_admin_token(authorization)

    try:
        restored = restore_complaint(
            complaint_id,
            admin_username,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not restore complaint: {e}",
        )

    if not restored:
        raise HTTPException(
            status_code=404,
            detail="Archived complaint not found.",
        )

    return {
        "success": True,
        "message": "Complaint restored successfully.",
        "complaint_id": complaint_id,
        "restored_by": admin_username,
    }