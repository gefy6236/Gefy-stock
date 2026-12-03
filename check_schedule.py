#!/usr/bin/env python3
"""
Lightweight zero-dependency schedule gate for GitHub Actions.
Reads watchlist.json["schedule"] and LAST_UPDATED_TW from index.html to decide
whether the current scheduled cron tick should run update_dashboard.py.
Non-schedule events (push / workflow_dispatch) always run.
"""

import json
import os
import re
from datetime import datetime, timedelta, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WATCHLIST_PATH = os.path.join(BASE_DIR, "watchlist.json")
INDEX_HTML = os.path.join(BASE_DIR, "index.html")

DEFAULT_SCHEDULE = {
    "open_0900": True,
    "intraday_interval_min": 60,
    "post_market_tw": True,
    "post_market_us": True,
}


def load_schedule() -> dict:
    cfg = dict(DEFAULT_SCHEDULE)
    try:
        with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("schedule"), dict):
            cfg.update(data["schedule"])
    except Exception as exc:
        print(f"[SCHEDULE] Warning reading watchlist.json ({exc}); using defaults")
    return cfg


def load_last_updated_tw() -> datetime | None:
    try:
        with open(INDEX_HTML, "r", encoding="utf-8") as f:
            html = f.read()
        m = re.search(r'const LAST_UPDATED_TW = "(\d{4}-\d{2}-\d{2} \d{2}:\d{2})";', html)
        if not m:
            return None
        return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M").replace(
            tzinfo=timezone(timedelta(hours=8))
        )
    except Exception:
        return None


def should_run_now(event_name: str, now: datetime, cfg: dict, last_dt: datetime | None) -> tuple[bool, str]:
    if event_name != "schedule":
        return True, f"non-schedule event ({event_name or 'local'})"

    open_0900 = bool(cfg.get("open_0900", True))
    try:
        interval = int(cfg.get("intraday_interval_min", 60))
    except Exception:
        interval = 60
    post_tw = bool(cfg.get("post_market_tw", True))
    post_us = bool(cfg.get("post_market_us", True))

    mins = now.hour * 60 + now.minute
    same_day = last_dt is not None and last_dt.date() == now.date()
    last_mins = (last_dt.hour * 60 + last_dt.minute) if same_day else -1

    # 1. US post-market close window: 05:50 - 06:50 TST (Tue-Sat)
    if 5 * 60 + 50 <= mins <= 6 * 60 + 50:
        if not post_us:
            return False, "post_market_us disabled"
        if same_day and 5 * 60 + 50 <= last_mins <= 6 * 60 + 50:
            return False, f"already updated in US post-market window ({last_dt.strftime('%H:%M')})"
        return True, "US post-market close window (06:00 TST)"

    # 2. TW market open window: 08:55 - 09:14 TST (Mon-Fri)
    if 8 * 60 + 55 <= mins <= 9 * 60 + 14:
        if not open_0900:
            return False, "open_0900 disabled"
        if same_day and 8 * 60 + 55 <= last_mins <= 9 * 60 + 14:
            return False, f"already updated at 09:00 open ({last_dt.strftime('%H:%M')})"
        return True, "TW market open 09:00 window"

    # 3. TW intraday window: 09:15 - 13:55 TST (Mon-Fri)
    if 9 * 60 + 15 <= mins <= 13 * 60 + 55:
        if interval <= 0:
            return False, "intraday updates disabled (interval=0)"
        interval = max(15, interval)
        curr_slot = (mins - 9 * 60) // interval
        # If open_0900 is disabled, skip slot 0 (09:00..09:00+interval-1)
        if not open_0900 and curr_slot == 0:
            return False, f"waiting for first post-open slot (open_0900=false, interval={interval}m)"
        if same_day and last_mins >= 8 * 60 + 55:
            last_slot = max(0, (last_mins - 9 * 60) // interval)
            if last_slot >= curr_slot:
                return False, (
                    f"already updated in intraday slot {curr_slot} "
                    f"(interval={interval}m, last={last_dt.strftime('%H:%M')})"
                )
        return True, f"TW intraday slot {curr_slot} (interval={interval}m)"

    # 4. TW post-market close window: 14:20 - 15:15 TST (Mon-Fri)
    if 14 * 60 + 20 <= mins <= 15 * 60 + 15:
        if not post_tw:
            return False, "post_market_tw disabled"
        if same_day and 14 * 60 + 20 <= last_mins <= 15 * 60 + 15:
            return False, f"already updated in TW post-market window ({last_dt.strftime('%H:%M')})"
        return True, "TW post-market close window (14:30 TST)"

    return False, f"outside configured update windows (now={now.strftime('%H:%M')} TST)"


def main() -> None:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    tw_now = datetime.now(timezone(timedelta(hours=8)))
    cfg = load_schedule()
    last_dt = load_last_updated_tw()

    ok, reason = should_run_now(event_name, tw_now, cfg, last_dt)
    status = "RUN" if ok else "SKIP"
    print(f"[SCHEDULE] {status}: {reason} (now={tw_now.strftime('%Y-%m-%d %H:%M')} TST)")

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"should_run={'true' if ok else 'false'}\n")


if __name__ == "__main__":
    main()
