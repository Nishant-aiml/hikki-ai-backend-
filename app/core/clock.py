from datetime import datetime, timedelta, timezone

# India has no daylight saving time, so a fixed offset is exact and avoids depending on a system
# tz database (zoneinfo's Asia/Kolkata isn't available on this Windows machine without tzdata).
APP_TIMEZONE = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    return datetime.now(APP_TIMEZONE)
