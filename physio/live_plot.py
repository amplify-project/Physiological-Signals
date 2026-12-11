# ===============================================================
# LIVE EMOTIBIT VIEWER -- scrolling plots of what the publisher
# (multiemotibit_UDP_SD_RFv2.py) sends to Redis.
# ---------------------------------------------------------------
# Reads the Redis Streams the publisher writes (~1 sample/s each):
#     device:<serial>:physio_metrics   z-scores, SDs, calibration state
#     device:<serial>:valence_cont     valence
#     device:<serial>:arousal_cont     arousal
#     device:<serial>:raw_sensors      latest temp / accel / battery
#
# Because it reads streams (not pub/sub), it back-fills the last
# --window seconds on start-up, so you can open it at any time.
#
# Note: Redis only carries ~1 Hz summaries. Full-rate waveforms
# (PPG at 25 Hz, EDA at 15 Hz) are in the CSV recordings, not Redis.
#
# Usage (inside the venv, with Redis + the publisher running):
#     python live_plot.py                       # localhost, 120 s window
#     python live_plot.py --window 300
#     python live_plot.py --redis-host 192.168.1.50
#     python live_plot.py --device MD-V5-0000123
# Keys in the plot window:  <- / -> (or p / n) switch device.
# ===============================================================

import argparse
import math
import os
import threading
import time
from collections import defaultdict, deque

import redis
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

STREAMS = ("physio_metrics", "valence_cont", "arousal_cont", "raw_sensors")

# (title, unit, [(field, label), ...])
PANELS = [
    ("Z-scores vs. own baseline", "z", [
        ("hr_z", "Heart rate"), ("eda_z", "EDA"), ("ibi_z", "IBI"),
        ("temperature_roc_z", "Temp rate of change"), ("scr_frequency_z", "SCR frequency"),
    ]),
    ("Valence / arousal", "", [("valence", "Valence"), ("arousal", "Arousal")]),
    ("Temperature", "°C", [("Thermopile", "Skin (thermopile)"), ("Temperature1", "Board (die)")]),
    ("Accelerometer", "g", [
        ("AccelerometerX", "X"), ("AccelerometerY", "Y"), ("AccelerometerZ", "Z"),
    ]),
]
# z fields go missing while off-wrist / calibrating; record NaN so the line breaks.
Z_FIELDS = [f for f, _ in PANELS[0][2]]
Z_SOFT, Z_HARD = 1.5, 2.0  # same thresholds as the publisher


class StreamReader(threading.Thread):
    """Polls all device streams with XREAD and keeps a rolling buffer per field."""

    def __init__(self, r, window_s):
        super().__init__(daemon=True)
        self.r = r
        self.window_s = window_s
        self.lock = threading.Lock()
        # data[device][field] -> deque of (server_time_s, value)
        self.data = defaultdict(lambda: defaultdict(deque))
        self.status = defaultdict(dict)  # latest off_wrist / calibrating / battery
        self.last_ids = {}
        sec, usec = self.r.time()
        self.clock_offset = (sec + usec / 1e6) - time.time()
        self.error = None

    def server_now(self):
        return time.time() + self.clock_offset

    def _discover(self):
        start_ms = int((self.server_now() - self.window_s) * 1000)
        for name in STREAMS:
            for key in self.r.scan_iter(match=f"device:*:{name}", count=200):
                key = key.decode() if isinstance(key, bytes) else key
                if key not in self.last_ids and self.r.type(key) in (b"stream", "stream"):
                    self.last_ids[key] = f"{start_ms}-0"  # back-fill the window

    def _ingest(self, key, entry_id, fields):
        device = key.split(":")[1]
        stream = key.split(":")[-1]
        t = int(entry_id.split("-")[0]) / 1000.0
        dev = self.data[device]
        st = self.status[device]
        for k, v in fields.items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            if k in ("timestamp",):
                continue
            dev[k].append((t, val))
            if k in ("off_wrist", "calibrating", "calibration_remaining_s", "BatteryPercent"):
                st[k] = val
        if stream == "physio_metrics":
            for k in Z_FIELDS:
                if k not in fields:
                    dev[k].append((t, math.nan))
        cutoff = self.server_now() - self.window_s - 5
        for dq in dev.values():
            while dq and dq[0][0] < cutoff:
                dq.popleft()

    def run(self):
        last_scan = 0.0
        while True:
            try:
                if time.time() - last_scan > 2.0:
                    self._discover()
                    last_scan = time.time()
                if not self.last_ids:
                    time.sleep(0.5)
                    continue
                resp = self.r.xread(dict(self.last_ids), block=500, count=500)
                with self.lock:
                    for key, entries in resp or []:
                        key = key.decode() if isinstance(key, bytes) else key
                        for entry_id, fields in entries:
                            entry_id = entry_id.decode() if isinstance(entry_id, bytes) else entry_id
                            fields = {
                                (k.decode() if isinstance(k, bytes) else k):
                                (v.decode() if isinstance(v, bytes) else v)
                                for k, v in fields.items()
                            }
                            self._ingest(key, entry_id, fields)
                            self.last_ids[key] = entry_id
                self.error = None
            except redis.exceptions.ConnectionError as e:
                self.error = f"Redis connection lost ({e}); retrying..."
                time.sleep(2.0)

    def snapshot(self, device):
        with self.lock:
            series = {k: list(v) for k, v in self.data.get(device, {}).items()}
            status = dict(self.status.get(device, {}))
            devices = sorted(self.data.keys())
        return devices, series, status


def main():
    ap = argparse.ArgumentParser(description="Live plots of EmotiBit data from Redis")
    ap.add_argument("--redis-host", default=os.environ.get("REDIS_HOST", "localhost"))
    ap.add_argument("--redis-port", type=int, default=int(os.environ.get("REDIS_PORT", 6379)))
    ap.add_argument("--window", type=float, default=120.0, help="seconds of history shown")
    ap.add_argument("--device", default=None, help="serial to show first (default: first found)")
    args = ap.parse_args()

    r = redis.Redis(host=args.redis_host, port=args.redis_port, db=0, socket_timeout=5)
    try:
        r.ping()
    except redis.exceptions.ConnectionError:
        raise SystemExit(f"Could not reach Redis at {args.redis_host}:{args.redis_port}. "
                         "Is 1_START_REDIS.bat running?")
    print(f"Connected to Redis at {args.redis_host}:{args.redis_port}. Waiting for EmotiBit data...")

    reader = StreamReader(r, args.window)
    reader.start()

    fig, axes = plt.subplots(len(PANELS), 1, sharex=True, figsize=(11, 9))
    fig.canvas.manager.set_window_title("EmotiBit live viewer")
    lines = []
    for ax, (title, unit, fields) in zip(axes, PANELS):
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel(unit)
        ax.grid(True, alpha=0.3)
        panel_lines = {f: ax.plot([], [], lw=1.6, label=lbl)[0] for f, lbl in fields}
        ax.legend(loc="upper left", fontsize=8, ncol=len(fields))
        lines.append(panel_lines)
    z_ax = axes[0]
    for y, a in ((Z_HARD, 0.10), (Z_SOFT, 0.08)):
        z_ax.axhspan(y, 4, color="red" if y == Z_HARD else "orange", alpha=a, lw=0)
        z_ax.axhspan(-4, -y, color="red" if y == Z_HARD else "orange", alpha=a, lw=0)
    z_ax.axhline(0, color="grey", lw=0.8)
    axes[-1].set_xlabel("seconds (0 = now)")
    axes[-1].set_xlim(-args.window, 0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    header = fig.text(0.01, 0.975, "", fontsize=11, fontweight="bold", va="center")

    state = {"device": args.device, "devices": []}

    def on_key(event):
        devs = state["devices"]
        if not devs:
            return
        i = devs.index(state["device"]) if state["device"] in devs else 0
        if event.key in ("right", "n"):
            state["device"] = devs[(i + 1) % len(devs)]
        elif event.key in ("left", "p"):
            state["device"] = devs[(i - 1) % len(devs)]

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_frame):
        devices, series, status = reader.snapshot(state["device"])
        state["devices"] = devices
        if devices and state["device"] not in devices:
            state["device"] = devices[0]
            devices, series, status = reader.snapshot(state["device"])
        now = reader.server_now()

        for ax, panel_lines in zip(axes, lines):
            lo, hi = math.inf, -math.inf
            for field, line in panel_lines.items():
                pts = series.get(field, [])
                xs = [t - now for t, _ in pts]
                ys = [v for _, v in pts]
                line.set_data(xs, ys)
                for x, y in zip(xs, ys):
                    if x >= -args.window and not math.isnan(y):
                        lo, hi = min(lo, y), max(hi, y)
            if ax is z_ax:
                lim = max(3.0, abs(lo) if lo != math.inf else 0, abs(hi) if hi != -math.inf else 0)
                ax.set_ylim(-lim * 1.05, lim * 1.05)
            elif lo != math.inf:
                pad = max((hi - lo) * 0.1, 0.05)
                ax.set_ylim(lo - pad, hi + pad)

        if reader.error:
            text, color = reader.error, "red"
        elif not devices:
            text, color = "Waiting for EmotiBit data in Redis... (is 2_START_EMOTIBIT running?)", "grey"
        else:
            parts = [f"Device {state['device']}  ({devices.index(state['device']) + 1}/{len(devices)}"
                     + (", <-/-> to switch)" if len(devices) > 1 else ")")]
            if status.get("off_wrist"):
                parts.append("OFF-WRIST")
                color = "red"
            elif status.get("calibrating"):
                parts.append(f"calibrating ({status.get('calibration_remaining_s', 0):.0f} s left)")
                color = "darkorange"
            else:
                color = "black"
            if "BatteryPercent" in status:
                parts.append(f"battery {status['BatteryPercent']:.0f}%")
            text = "   |   ".join(parts)
        header.set_text(text)
        header.set_color(color)
        return []

    _anim = FuncAnimation(fig, update, interval=500, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    main()
