from pathlib import Path

# 1. Create SQLite database module
Path("src/api/database.py").write_text('''import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(os.getenv(
    "TICKET_DB_PATH",
    str(Path(__file__).resolve().parents[2] / "ticket_db.db")
))

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                ticket_text TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                explanation TEXT,
                customer_reply TEXT,
                review_status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tickets_review_status
            ON tickets(review_status)
        """)

def save_ticket(ticket_id, ticket_text, category, confidence,
                explanation, customer_reply):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        conn.execute("""
            INSERT INTO tickets (
                ticket_id, ticket_text, category, confidence,
                explanation, customer_reply, review_status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (ticket_id, ticket_text, category, confidence,
              explanation, customer_reply, now, now))

def update_review(ticket_id, decision, customer_reply):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        cursor = conn.execute("""
            UPDATE tickets
            SET review_status = ?, customer_reply = ?, updated_at = ?
            WHERE ticket_id = ?
        """, (decision, customer_reply, now, ticket_id))
        return cursor.rowcount > 0

def get_tickets():
    with connect() as conn:
        rows = conn.execute("""
            SELECT * FROM tickets ORDER BY created_at DESC
        """).fetchall()
        return [dict(row) for row in rows]
''', encoding="utf-8")

# 2. Connect database to FastAPI
routes_path = Path("src/api/routes.py")
routes = routes_path.read_text(encoding="utf-8")

if "from src.api.database import save_ticket" not in routes:
    routes = routes.replace(
        "from fastapi import APIRouter, HTTPException, status",
        "from fastapi import APIRouter, HTTPException, status, Body\n"
        "from src.api.database import save_ticket, update_review, get_tickets"
    )

anchor = '        response_data = {\n            "selected_model": str(selected_model),'
if anchor not in routes:
    raise RuntimeError("Could not find RAG response_data block. No route changes applied.")

routes = routes.replace(
    anchor,
    '''        ticket_id = str(uuid.uuid4())

        response_data = {
            "ticket_id": ticket_id,
            "selected_model": str(selected_model),''',
    1
)

anchor = "        return response_data\n    except Exception as e:"
if anchor not in routes:
    raise RuntimeError("Could not find RAG return block.")

routes = routes.replace(
    anchor,
    '''        save_ticket(
            ticket_id=ticket_id,
            ticket_text=request.text,
            category=category,
            confidence=confidence,
            explanation=response_data["explanation"],
            customer_reply=response_data["customer_reply"],
        )
        return response_data
    except Exception as e:''',
    1
)

marker = '@router.get("/metrics")'
if marker not in routes:
    raise RuntimeError("Could not find metrics section.")

if '@router.post("/tickets/{ticket_id}/review")' not in routes:
    routes = routes.replace(
        marker,
        '''@router.post("/tickets/{ticket_id}/review")
async def review_ticket(ticket_id: str, payload: dict = Body(...)):
    decision = str(payload.get("decision", "")).lower().strip()
    reply = str(payload.get("customer_reply", "")).strip()

    if decision not in ("approved", "rejected"):
        raise HTTPException(status_code=400, detail="Invalid review decision.")

    if decision == "approved" and not reply:
        raise HTTPException(status_code=400, detail="Approved reply cannot be empty.")

    if not update_review(ticket_id, decision, reply):
        raise HTTPException(status_code=404, detail="Ticket not found.")

    return {
        "ticket_id": ticket_id,
        "review_status": decision,
        "message": "Review decision saved successfully."
    }


@router.get("/tickets")
async def list_tickets():
    return {"tickets": get_tickets()}


''' + marker,
        1
    )

routes_path.write_text(routes, encoding="utf-8")

# 3. Initialize database at FastAPI startup
main_path = Path("src/api/main.py")
main = main_path.read_text(encoding="utf-8")

if "from src.api.database import init_db" not in main:
    main = main.replace(
        "from src.api.routes import router, init_models",
        "from src.api.routes import router, init_models\n"
        "from src.api.database import init_db"
    )

if "    init_db()" not in main:
    main = main.replace(
        '    logger.info("Starting application – loading models...")',
        '    logger.info("Starting application – initializing database...")\n'
        '    init_db()\n'
        '    logger.info("Database initialized")\n'
        '    logger.info("Starting application – loading models...")'
    )

main_path.write_text(main, encoding="utf-8")

# 4. Connect approval/rejection buttons to backend
template_path = Path("flask_app/templates/rag.html")
template = template_path.read_text(encoding="utf-8")

start = template.find('<script>')
end = template.find('</script>', start)

if start == -1 or end == -1:
    raise RuntimeError("Could not locate RAG template script.")

new_script = '''<script>
    const ticketId = {{ result.get('ticket_id', '')|tojson }};
    const apiBase = {{ api_base|tojson }};

    async function saveReview(decision) {
        const reply = document.getElementById('customerReply').value.trim();
        const status = document.getElementById('approvalStatus');

        if (!ticketId) {
            status.className = "mt-3 alert alert-warning";
            status.textContent = "Ticket ID is missing. Please generate the explanation again.";
            return;
        }

        if (decision === "approved" && !reply) {
            status.className = "mt-3 alert alert-warning";
            status.textContent = "Please enter a reply before approving.";
            return;
        }

        const buttons = document.querySelectorAll(
            'button[onclick="approveReply()"], button[onclick="rejectReply()"]'
        );
        buttons.forEach(button => button.disabled = true);

        try {
            const response = await fetch(
                `${apiBase}/tickets/${encodeURIComponent(ticketId)}/review`,
                {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({
                        decision: decision,
                        customer_reply: reply
                    })
                }
            );

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Could not save review.");
            }

            status.className = decision === "approved"
                ? "mt-3 alert alert-success"
                : "mt-3 alert alert-danger";

            status.textContent = decision === "approved"
                ? "Reply approved and saved. It has not been sent to the customer."
                : "Reply rejected and saved.";
        } catch (error) {
            status.className = "mt-3 alert alert-warning";
            status.textContent = "Save failed: " + error.message;
        } finally {
            buttons.forEach(button => button.disabled = false);
        }
    }

    function approveReply() {
        saveReview("approved");
    }

    function rejectReply() {
        saveReview("rejected");
    }

    document.getElementById('ragForm').addEventListener('submit', function() {
        document.getElementById('explainBtn').disabled = true;
        document.getElementById('loadingSpinner').style.display = 'inline-block';
    });
</script>'''

template = template[:start] + new_script + template[end + len('</script>'):]
template_path.write_text(template, encoding="utf-8")

print("SUCCESS: SQLite persistence and review API connected.")
