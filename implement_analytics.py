from pathlib import Path

# 1. Database analytics
p = Path("src/api/database.py")
s = p.read_text(encoding="utf-8")

if "def get_analytics(" not in s:
    s += '''

def get_analytics():
    from datetime import date, timedelta

    today = date.today()
    start = today - timedelta(days=6)

    with connect() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM tickets"
        ).fetchone()[0]

        rows = conn.execute("""
            SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS total
            FROM tickets
            WHERE substr(created_at, 1, 10) >= ?
            GROUP BY day
        """, (start.isoformat(),)).fetchall()

    counts = {row["day"]: row["total"] for row in rows}

    return {
        "total_tickets": total,
        "daily_trends": [
            {
                "date": (start + timedelta(days=i)).isoformat(),
                "tickets": counts.get(
                    (start + timedelta(days=i)).isoformat(), 0
                )
            }
            for i in range(7)
        ]
    }
'''
    p.write_text(s, encoding="utf-8")

# 2. FastAPI analytics endpoint
p = Path("src/api/routes.py")
s = p.read_text(encoding="utf-8")

if "get_analytics" not in s:
    s = s.replace(
        "from src.api.database import save_ticket, update_review, get_tickets",
        "from src.api.database import save_ticket, update_review, get_tickets, get_analytics"
    )

if '@router.get("/analytics")' not in s:
    marker = '@router.get("/metrics")'
    if marker not in s:
        raise RuntimeError("Could not find metrics route in routes.py")

    s = s.replace(marker, '''@router.get("/analytics")
async def ticket_analytics():
    return get_analytics()


''' + marker, 1)

p.write_text(s, encoding="utf-8")

# 3. Flask analytics page
p = Path("flask_app/app.py")
s = p.read_text(encoding="utf-8")

if "@app.route('/analytics')" not in s:
    marker = "@app.route('/health')"
    if marker not in s:
        raise RuntimeError("Could not find Flask health route")

    s = s.replace(marker, '''@app.route('/analytics')
def analytics():
    try:
        response = requests.get(f"{API_BASE}/analytics", timeout=10)
        response.raise_for_status()
        data = response.json()
        return render_template("analytics.html", analytics=data)
    except Exception as e:
        flash(f"Could not load analytics: {e}", "danger")
        return render_template(
            "analytics.html",
            analytics={"total_tickets": 0, "daily_trends": []}
        )


''' + marker, 1)

p.write_text(s, encoding="utf-8")

# 4. Analytics dashboard template
Path("flask_app/templates/analytics.html").write_text("""{% extends "base.html" %}

{% block content %}
<div class="container mt-4">
    <h2>Support Analytics</h2>
    <p class="text-muted">Ticket volume and creation trends</p>

    <div class="card shadow-sm mb-4" style="max-width:350px;">
        <div class="card-body">
            <h6 class="text-muted">Total Tickets</h6>
            <h2>{{ analytics.total_tickets }}</h2>
        </div>
    </div>

    <div class="card shadow-sm">
        <div class="card-body">
            <h5>Daily Ticket Trends (Last 7 Days)</h5>
            <canvas id="ticketTrendChart"></canvas>
        </div>
    </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<script>
const trends = {{ analytics.daily_trends | tojson }};

new Chart(document.getElementById('ticketTrendChart'), {
    type: 'line',
    data: {
        labels: trends.map(item => item.date),
        datasets: [{
            label: 'Tickets Created',
            data: trends.map(item => item.tickets),
            borderWidth: 2,
            tension: 0.3,
            fill: false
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
</script>
{% endblock %}
""", encoding="utf-8")

print("SUCCESS: Total Tickets and Ticket Trends implemented.")
print("Open http://127.0.0.1:5000/analytics")
