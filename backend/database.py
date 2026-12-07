
import uuid
import mysql.connector
from mysql.connector import Error


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():
    """Create and return a MySQL database connection."""
    try:
        connection = mysql.connector.connect(
            host="localhost",
            user="crimesense",
            password="crimesense123",
            database="crimesense"
        )

        if connection.is_connected():
            return connection

        raise RuntimeError("Could not connect to the CrimeSense database.")

    except Error as error:
        raise RuntimeError(
            f"CrimeSense database connection failed: {error}"
        ) from error


# =========================================================
# GENERATE COMPLAINT ID
# =========================================================

def generate_complaint_id():
    """Generate a complaint ID such as CR123456."""
    return "CR" + str(uuid.uuid4().int)[:6]


# =========================================================
# SAVE A NEW COMPLAINT
# =========================================================

def save_complaint(
    name,
    phone,
    incident_date,
    incident_time,
    location,
    complaint,
    summary,
    category,
    priority,
    other_crime=None,
    category_confidence=None,
    priority_confidence=None,
    verification_status="Pending Review"
):
    """
    Save a complaint and its AI confidence and verification values.

    Confidence scores are percentages from 0 to 100.
    """

    allowed_verification_statuses = {
        "Pending Review",
        "Needs Review",
        "Verified",
        "Corrected"
    }

    if verification_status not in allowed_verification_statuses:
        raise ValueError("Invalid verification status.")

    for field_name, score in (
        ("category_confidence", category_confidence),
        ("priority_confidence", priority_confidence),
    ):
        if score is not None and not 0 <= score <= 100:
            raise ValueError(
                f"{field_name} must be between 0 and 100."
            )

    conn = get_connection()
    cursor = conn.cursor()

    try:
        complaint_id = None

        # Retry if the generated ID already exists.
        for _ in range(10):
            candidate_id = generate_complaint_id()

            cursor.execute(
                """
                SELECT complaint_id
                FROM complaints
                WHERE complaint_id = %s
                """,
                (candidate_id,)
            )

            if cursor.fetchone() is None:
                complaint_id = candidate_id
                break

        if complaint_id is None:
            raise RuntimeError(
                "Could not generate a unique complaint ID."
            )

        cursor.execute(
            """
            INSERT INTO complaints (
                complaint_id,
                name,
                phone,
                incident_date,
                incident_time,
                location,
                complaint,
                summary,
                category,
                other_crime,
                priority,
                status,
                is_deleted,
                category_confidence,
                priority_confidence,
                verification_status
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                'Pending', 0, %s, %s, %s
            )
            """,
            (
                complaint_id,
                name,
                phone,
                incident_date,
                incident_time,
                location,
                complaint,
                summary,
                category,
                other_crime,
                priority,
                category_confidence,
                priority_confidence,
                verification_status
            )
        )

        conn.commit()
        return complaint_id

    except Exception:
        conn.rollback()
        raise

    finally:
        cursor.close()
        conn.close()


# =========================================================
# GET ONE COMPLAINT FOR CITIZEN TRACKING
# =========================================================

def get_complaint_by_id(complaint_id):
    """Get an active complaint using its complaint ID."""

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            SELECT
                complaint_id,
                summary,
                category,
                priority,
                status,
                incident_date,
                incident_time,
                location,
                created_at,
                category_confidence,
                priority_confidence,
                verification_status
            FROM complaints
            WHERE complaint_id = %s
              AND is_deleted = 0
            """,
            (complaint_id,)
        )

        return cursor.fetchone()

    finally:
        cursor.close()
        conn.close()


# =========================================================
# GET COMPLAINTS FOR THE ADMIN DASHBOARD
# =========================================================

def get_all_complaints(include_deleted=False):
    """
    Return complaints for the admin dashboard.

    Archived complaints are excluded by default.
    Set include_deleted=True to include archived records.
    """

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        query = """
            SELECT
                id,
                complaint_id,
                name,
                phone,
                incident_date,
                incident_time,
                location,
                complaint,
                summary,
                category,
                other_crime,
                priority,
                status,
                created_at,
                is_deleted,
                deleted_at,
                deleted_by,
                category_confidence,
                priority_confidence,
                verification_status
            FROM complaints
        """

        if not include_deleted:
            query += " WHERE is_deleted = 0"

        query += " ORDER BY created_at DESC"

        cursor.execute(query)
        return cursor.fetchall()

    finally:
        cursor.close()
        conn.close()


# =========================================================
# UPDATE COMPLAINT STATUS
# =========================================================

def update_complaint_status(complaint_id, status):
    """Update the status of an active complaint."""

    allowed_statuses = {
        "Pending",
        "In Progress",
        "Resolved",
        "Finished"
    }

    if status not in allowed_statuses:
        raise ValueError("Invalid complaint status.")

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            """
            UPDATE complaints
            SET status = %s
            WHERE complaint_id = %s
              AND is_deleted = 0
            """,
            (status, complaint_id)
        )

        updated = cursor.rowcount > 0
        conn.commit()
        return updated

    except Exception:
        conn.rollback()
        raise

    finally:
        cursor.close()
        conn.close()


# =========================================================
# ARCHIVE ONE COMPLAINT
# =========================================================

def archive_complaint(complaint_id, deleted_by):
    """Archive a complaint without permanently deleting it."""

    if not deleted_by or not deleted_by.strip():
        raise ValueError("The admin username is required.")

    conn = get_connection()
    cursor = conn.cursor()

    try:
        conn.start_transaction()

        cursor.execute(
            """
            UPDATE complaints
            SET
                is_deleted = 1,
                deleted_at = NOW(),
                deleted_by = %s
            WHERE complaint_id = %s
              AND is_deleted = 0
            """,
            (deleted_by.strip(), complaint_id)
        )

        if cursor.rowcount == 0:
            conn.rollback()
            return False

        cursor.execute(
            """
            INSERT INTO complaint_deletion_audit (
                complaint_id,
                deleted_by,
                action
            )
            VALUES (%s, %s, 'ARCHIVED')
            """,
            (complaint_id, deleted_by.strip())
        )

        conn.commit()
        return True

    except Exception:
        conn.rollback()
        raise

    finally:
        cursor.close()
        conn.close()


# =========================================================
# ARCHIVE MULTIPLE COMPLAINTS
# =========================================================

def archive_complaints(complaint_ids, deleted_by):
    """Archive multiple complaints in one transaction."""

    if not deleted_by or not deleted_by.strip():
        raise ValueError("The admin username is required.")

    if not complaint_ids:
        return 0

    complaint_ids = list({
        str(cid).strip()
        for cid in complaint_ids
        if cid and str(cid).strip()
    })

    conn = get_connection()
    cursor = conn.cursor()
    archived_count = 0

    try:
        conn.start_transaction()

        for complaint_id in complaint_ids:
            cursor.execute(
                """
                UPDATE complaints
                SET
                    is_deleted = 1,
                    deleted_at = NOW(),
                    deleted_by = %s
                WHERE complaint_id = %s
                  AND is_deleted = 0
                """,
                (deleted_by.strip(), complaint_id)
            )

            if cursor.rowcount > 0:
                cursor.execute(
                    """
                    INSERT INTO complaint_deletion_audit (
                        complaint_id,
                        deleted_by,
                        action
                    )
                    VALUES (%s, %s, 'ARCHIVED')
                    """,
                    (complaint_id, deleted_by.strip())
                )

                archived_count += 1

        conn.commit()
        return archived_count

    except Exception:
        conn.rollback()
        raise

    finally:
        cursor.close()
        conn.close()


# =========================================================
# VIEW ARCHIVE AUDIT HISTORY
# =========================================================

def get_complaint_deletion_audit():
    """Return the audit history for archived complaints."""

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            SELECT
                id,
                complaint_id,
                deleted_by,
                deleted_at,
                action
            FROM complaint_deletion_audit
            ORDER BY deleted_at DESC, id DESC
            """
        )

        return cursor.fetchall()

    finally:
        cursor.close()
        conn.close()


# =========================================================
# RESTORE AN ARCHIVED COMPLAINT
# =========================================================

def restore_complaint(complaint_id, restored_by):
    """Restore an archived complaint and retain its audit history."""

    if not restored_by or not restored_by.strip():
        raise ValueError("The admin username is required.")

    conn = get_connection()
    cursor = conn.cursor()

    try:
        conn.start_transaction()

        cursor.execute(
            """
            UPDATE complaints
            SET
                is_deleted = 0,
                deleted_at = NULL,
                deleted_by = NULL
            WHERE complaint_id = %s
              AND is_deleted = 1
            """,
            (complaint_id,)
        )

        if cursor.rowcount == 0:
            conn.rollback()
            return False

        cursor.execute(
            """
            INSERT INTO complaint_deletion_audit (
                complaint_id,
                deleted_by,
                action
            )
            VALUES (%s, %s, 'RESTORED')
            """,
            (complaint_id, restored_by.strip())
        )

        conn.commit()
        return True

    except Exception:
        conn.rollback()
        raise

    finally:
        cursor.close()
        conn.close()
