import matplotlib.pyplot as plt
import datetime as dt
import matplotlib.dates as mdates

# -----------------------------
# Define project tasks
# -----------------------------
tasks = [
    ("Topic Ideation & Reading", "2025-12-01", "2026-01-15"),
    ("Conceptual Framework & Research Design", "2026-01-01", "2026-02-15"),
    ("Proposal Submission (Milestone)", "2026-02-15", "2026-02-16"),
    ("Data Collection & Dataset Construction", "2026-02-15", "2026-03-20"),
    ("Sentiment Indicator Construction", "2026-03-01", "2026-03-25"),
    ("Domestic Market Validation (US)", "2026-03-20", "2026-04-10"),
    ("International Transmission Model", "2026-04-01", "2026-04-20"),
    ("Asymmetry & Amplification Analysis", "2026-04-15", "2026-04-30"),
    ("Robustness Checks", "2026-04-20", "2026-05-05"),
    ("Final Writing & Revisions", "2026-04-01", "2026-05-15"),
    ("Final Submission & Defense (Milestone)", "2026-05-20", "2026-05-21"),
]

def to_date(date_str: str) -> dt.datetime:
    return dt.datetime.strptime(date_str, "%Y-%m-%d")

tasks = [(name, to_date(start), to_date(end)) for name, start, end in tasks]

# -----------------------------
# Create portrait figure (thesis-friendly)
# -----------------------------
fig, ax = plt.subplots(figsize=(8.5, 11))  # letter-ish portrait
ax.set_facecolor("white")
fig.patch.set_facecolor("white")

# -----------------------------
# Plot tasks
# -----------------------------
y_positions = list(range(len(tasks)))
bar_height = 0.55

for y, (name, start, end) in zip(y_positions, tasks):
    duration_days = (end - start).days

    # Milestones: show as diamond marker centered on the row
    if duration_days <= 1:
        ax.scatter(
            start, y,
            marker="D", s=55, zorder=3
        )
    else:
        ax.barh(
            y=y,
            width=duration_days,
            left=start,
            height=bar_height,
            align="center"
        )

# Y labels
ax.set_yticks(y_positions)
ax.set_yticklabels([t[0] for t in tasks], fontsize=10)

# Invert so first task is on top
ax.invert_yaxis()

# -----------------------------
# X-axis formatting (ALL MONTHS)
# -----------------------------
start_date = dt.datetime(2025, 12, 1)
end_date   = dt.datetime(2026, 5, 31)
ax.set_xlim(start_date, end_date)

ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=45, ha="right", fontsize=10)

# -----------------------------
# Clean thesis look (no blue grid / no vertical lines)
# -----------------------------
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Small padding so labels breathe
ax.margins(y=0.08)

# -----------------------------
# Title + label
# -----------------------------
ax.set_xlabel("Timeline", fontsize=11)
ax.set_title("Thesis Work Schedule (Dec 2025 – May 2026)", fontsize=13, pad=12)

plt.tight_layout()

# -----------------------------
# Save high-quality outputs
# -----------------------------
plt.savefig("thesis_gantt_chart.pdf", bbox_inches="tight")       # best for LaTeX
plt.savefig("thesis_gantt_chart.png", dpi=300, bbox_inches="tight")

plt.show()
