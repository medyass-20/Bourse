"""Apply the Azure session banner to a runtime copy of the published dashboard."""
from pathlib import Path
import sys

body = Path(sys.argv[1]).read_text(encoding="utf-8")
start = body.index("@st.cache_data(ttl=15, show_spinner=False)\ndef scheduled_cycle():")
end = body.index("\n\nmode = navigation()", start)
body = body[:start] + '''from session_banner import show_banner, show_next_systemd_run


@st.cache_data(ttl=2, show_spinner=False)
def scheduled_cycle():
    return read_task_schedule()


@st.fragment(run_every=1)
def show_cycle_countdown(batch):
    schedule = scheduled_cycle()
    since = schedule.last_run if schedule else None
    show_banner(
        batch,
        schedule,
        lambda: cycle_feedback(BOURSE_ROOT / "reports/qpai-local-followup", schedule, since=since),
        comparison_daily_archive().with_name('daily_status.json'),
    )
''' + body[end:]
for name in ("Traçabilité", "Traçabilité des signaux comparés"):
    line = f'    with st.expander("{name}"):\n'
    assert body.count(line) == 1, name
    body = body.replace(line, line + "        show_next_systemd_run(scheduled_cycle)\n")
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
from comparison_overlay import rewrite

body = rewrite(body)
from live_view import adapt
body = adapt(body)
compile(body, sys.argv[1], "exec")
Path(sys.argv[2]).write_text(body, encoding="utf-8")
