import serial
import serial.tools.list_ports
import threading
import time
import os
import csv
import sys
from datetime import datetime
from collections import deque
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

# ─────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────
BAUD_RATE     = 115200
BUFFER_LEN    = 200
SAVE_INTERVAL = 30
DESKTOP       = os.path.join(os.path.expanduser("~"), "Desktop")

COLOR_RL       = '#2196F3'
COLOR_BASELINE = '#F44336'
COLOR_BG       = '#1a1a2e'
COLOR_PANEL    = '#16213e'
COLOR_TEXT     = '#e0e0e0'
COLOR_GRID     = '#2a2a4e'

# ─────────────────────────────────────────────────
# FIX 2: matplotlib version-safe legend helper
# labelcolor= was added in matplotlib 3.5.
# Instead we manually colour each text object —
# works on ALL matplotlib versions (3.x onwards).
# FIX 3: only draw legend when labelled artists exist.
# ─────────────────────────────────────────────────
def safe_legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    if not handles:          # nothing labelled → skip (no UserWarning)
        return
    label_color = kwargs.pop('labelcolor', COLOR_TEXT)
    leg = ax.legend(handles=handles, labels=labels, **kwargs)
    for text in leg.get_texts():
        text.set_color(label_color)


# ─────────────────────────────────────────────────
# DATA STORAGE
# ─────────────────────────────────────────────────
rl_data = {
    'time':          deque(maxlen=BUFFER_LEN),
    'avg_latency':   deque(maxlen=BUFFER_LEN),
    'buds_latency':  deque(maxlen=BUFFER_LEN),
    'mouse_latency': deque(maxlen=BUFFER_LEN),
    'kbd_latency':   deque(maxlen=BUFFER_LEN),
    'throughput':    deque(maxlen=BUFFER_LEN),
    'packet_loss':   deque(maxlen=BUFFER_LEN),
    'reward':        deque(maxlen=BUFFER_LEN),
    'action':        deque(maxlen=BUFFER_LEN),
    'epsilon':       deque(maxlen=BUFFER_LEN),
}

baseline_data = {
    'time':          deque(maxlen=BUFFER_LEN),
    'avg_latency':   deque(maxlen=BUFFER_LEN),
    'buds_latency':  deque(maxlen=BUFFER_LEN),
    'mouse_latency': deque(maxlen=BUFFER_LEN),
    'kbd_latency':   deque(maxlen=BUFFER_LEN),
    'throughput':    deque(maxlen=BUFFER_LEN),
    'packet_loss':   deque(maxlen=BUFFER_LEN),
    'reward':        deque(maxlen=BUFFER_LEN),
}

all_records  = []
data_lock    = threading.Lock()
current_mode = 'CONNECTING'


# ─────────────────────────────────────────────────
# FIX 1: Port selection + retry on Errno 16
# ─────────────────────────────────────────────────
def find_esp32_port():
    for p in serial.tools.list_ports.comports():
        desc = (p.description or '').lower()
        if any(x in desc for x in ['cp210', 'ch340', 'ftdi', 'esp32', 'uart', 'silabs']):
            return p.device
        if (p.device.startswith('/dev/cu.usbserial') or
                p.device.startswith('/dev/cu.SLAB')):
            return p.device
    return None


def choose_port():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("❌  No serial ports found. Is the ESP32 plugged in?")
        sys.exit(1)

    auto = find_esp32_port()
    if auto:
        print(f"✅  Auto-detected ESP32 on: {auto}")
        return auto

    print("\nAvailable serial ports:")
    for i, p in enumerate(ports):
        print(f"  [{i}]  {p.device}   —   {p.description}")
    idx = int(input("\nSelect port number: "))
    return ports[idx].device


def open_serial_with_retry(port):
    """
    Open serial port.
    If busy (Errno 16 = Arduino Serial Monitor still open):
      - Print clear instructions
      - Auto-retry every 3 s (up to 20 attempts = 60 s)
      - User can also press Ctrl-C to exit
    """
    attempt = 0
    max_attempts = 20

    while attempt < max_attempts:
        try:
            ser = serial.Serial(port, BAUD_RATE, timeout=1)
            print(f"✅  Serial opened on {port}\n")
            return ser
        except serial.SerialException as exc:
            if 'errno 16' in str(exc).lower() or 'busy' in str(exc).lower():
                if attempt == 0:
                    # Print instructions once
                    print()
                    print("=" * 58)
                    print("  ⚠️   PORT BUSY  —  [Errno 16]")
                    print("=" * 58)
                    print("  Cause: Arduino IDE Serial Monitor is open.")
                    print()
                    print("  Fix:")
                    print("  1. Switch to Arduino IDE")
                    print("  2. Close the Serial Monitor window")
                    print("     (top-right 🔌 button, or just close the panel)")
                    print()
                    print("  Retrying automatically every 3 seconds...")
                    print("  Press Ctrl-C to quit.")
                    print("=" * 58)
                attempt += 1
                print(f"  Attempt {attempt}/{max_attempts} — retrying in 3 s...",
                      end='\r', flush=True)
                time.sleep(3)
            else:
                print(f"\n❌  Serial error: {exc}")
                sys.exit(1)

    print(f"\n❌  Could not open {port} after {max_attempts} attempts.")
    print("    Make sure Arduino Serial Monitor is fully closed, then restart.")
    sys.exit(1)


# ─────────────────────────────────────────────────
# CSV PARSER
# ─────────────────────────────────────────────────
def parse_csv_line(line):
    try:
        parts = line.strip().split(',')
        if len(parts) < 12 or parts[0] != 'CSV':
            return None
        return {
            'mode':          parts[1],
            'time_ms':       float(parts[2]),
            'avg_latency':   float(parts[3]),
            'buds_latency':  float(parts[4]),
            'mouse_latency': float(parts[5]),
            'kbd_latency':   float(parts[6]),
            'throughput':    float(parts[7]),
            'packet_loss':   float(parts[8]),
            'reward':        float(parts[9]),
            'action':        int(parts[10]),
            'epsilon':       float(parts[11]),
        }
    except (ValueError, IndexError):
        return None


# ─────────────────────────────────────────────────
# SERIAL READER THREAD
# ─────────────────────────────────────────────────
def serial_reader(port):
    global current_mode
    ser = open_serial_with_retry(port)

    while True:
        try:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode('utf-8', errors='ignore').strip()

            if not line.startswith('CSV,'):
                if line:
                    print(f"[ESP32]  {line}")
                continue

            record = parse_csv_line(line)
            if record is None:
                continue

            current_mode = record['mode']

            with data_lock:
                all_records.append(record)
                target = rl_data if record['mode'] == 'RL' else baseline_data
                target['time'].append(record['time_ms'] / 1000.0)
                target['avg_latency'].append(record['avg_latency'])
                target['buds_latency'].append(record['buds_latency'])
                target['mouse_latency'].append(record['mouse_latency'])
                target['kbd_latency'].append(record['kbd_latency'])
                target['throughput'].append(record['throughput'])
                target['packet_loss'].append(record['packet_loss'])
                target['reward'].append(record['reward'])
                if record['mode'] == 'RL':
                    target['action'].append(record['action'])
                    target['epsilon'].append(record['epsilon'])

        except serial.SerialException:
            print("⚠️   Serial disconnected — retrying in 2 s...")
            time.sleep(2)
            ser = open_serial_with_retry(port)
        except Exception as exc:
            print(f"⚠️   Parse error: {exc}")


# ─────────────────────────────────────────────────
# CSV SAVER THREAD
# ─────────────────────────────────────────────────
def csv_saver():
    ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
    path  = os.path.join(DESKTOP, f'ble_rl_results_{ts}.csv')
    fields = ['mode', 'time_ms', 'avg_latency', 'buds_latency',
              'mouse_latency', 'kbd_latency', 'throughput',
              'packet_loss', 'reward', 'action', 'epsilon']
    print(f"💾  Results will be saved to:\n    {path}\n")

    while True:
        time.sleep(SAVE_INTERVAL)
        with data_lock:
            snap = list(all_records)
        if not snap:
            continue
        with open(path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
            csv.DictWriter(f, fieldnames=fields).writerows(snap)
        print(f"💾  Auto-saved {len(snap)} records → {os.path.basename(path)}")


# ─────────────────────────────────────────────────
# STATS HELPERS
# ─────────────────────────────────────────────────
def stats(arr):
    if not arr:
        return 0.0, 0.0
    a = np.array(list(arr), dtype=float)
    return float(np.mean(a)), float(np.std(a))


def improvement(rl_val, base_val, lower_is_better=True):
    if base_val == 0:
        return 0.0
    return ((base_val - rl_val) / base_val * 100.0) if lower_is_better \
           else ((rl_val - base_val) / base_val * 100.0)


# ─────────────────────────────────────────────────
# FIGURE SETUP
# ─────────────────────────────────────────────────
def setup_figure():
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(18, 11))
    fig.patch.set_facecolor(COLOR_BG)
    fig.suptitle(
        'BLE Multi-Device Scheduler  |  RL vs Baseline  |  Real-Time',
        color='white', fontsize=16, fontweight='bold', y=0.98
    )
    gs = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.38,
                  left=0.06, right=0.97, top=0.93, bottom=0.07)
    axes = {
        'latency':    fig.add_subplot(gs[0, :2]),
        'throughput': fig.add_subplot(gs[0, 2:]),
        'pkt_loss':   fig.add_subplot(gs[1, :2]),
        'reward':     fig.add_subplot(gs[1, 2:]),
        'per_device': fig.add_subplot(gs[2, :2]),
        'stats':      fig.add_subplot(gs[2, 2:]),
    }
    for ax in axes.values():
        ax.set_facecolor(COLOR_PANEL)
        ax.tick_params(colors=COLOR_TEXT, labelsize=8)
        ax.xaxis.label.set_color(COLOR_TEXT)
        ax.yaxis.label.set_color(COLOR_TEXT)
        ax.title.set_color(COLOR_TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(COLOR_GRID)
        ax.grid(True, color=COLOR_GRID, linewidth=0.5, alpha=0.7)
    return fig, axes


# ─────────────────────────────────────────────────
# PLOT UPDATE
# ─────────────────────────────────────────────────
def update_plot(frame, axes, mode_text):
    with data_lock:
        rl_t   = list(rl_data['time'])
        rl_lat = list(rl_data['avg_latency'])
        rl_thr = list(rl_data['throughput'])
        rl_pkt = list(rl_data['packet_loss'])
        rl_rew = list(rl_data['reward'])
        rl_bud = list(rl_data['buds_latency'])
        rl_mou = list(rl_data['mouse_latency'])
        rl_kbd = list(rl_data['kbd_latency'])
        rl_eps = list(rl_data['epsilon'])
        bs_t   = list(baseline_data['time'])
        bs_lat = list(baseline_data['avg_latency'])
        bs_thr = list(baseline_data['throughput'])
        bs_pkt = list(baseline_data['packet_loss'])
        bs_bud = list(baseline_data['buds_latency'])
        bs_mou = list(baseline_data['mouse_latency'])
        bs_kbd = list(baseline_data['kbd_latency'])
        total  = len(all_records)

    leg_kw = dict(fontsize=8, facecolor=COLOR_PANEL, edgecolor=COLOR_GRID)

    # ── 1. Average Latency ──────────────────────────────────────
    ax = axes['latency']
    ax.cla(); ax.set_facecolor(COLOR_PANEL)
    ax.grid(True, color=COLOR_GRID, linewidth=0.5, alpha=0.7)
    if rl_lat:
        ax.plot(rl_t, rl_lat, color=COLOR_RL, lw=1.8,
                label=f'RL   μ={np.mean(rl_lat):.1f} ms')
    if bs_lat:
        ax.plot(bs_t, bs_lat, color=COLOR_BASELINE, lw=1.8, ls='--',
                label=f'Base μ={np.mean(bs_lat):.1f} ms')
    ax.set_title('Average Latency (ms)  ↓ lower = better',
                 fontsize=10, fontweight='bold', color=COLOR_TEXT)
    ax.set_ylabel('ms', color=COLOR_TEXT, fontsize=8)
    safe_legend(ax, **leg_kw)

    # ── 2. Throughput ────────────────────────────────────────────
    ax = axes['throughput']
    ax.cla(); ax.set_facecolor(COLOR_PANEL)
    ax.grid(True, color=COLOR_GRID, linewidth=0.5, alpha=0.7)
    if rl_thr:
        ax.plot(rl_t, rl_thr, color=COLOR_RL, lw=1.8,
                label=f'RL   μ={np.mean(rl_thr):.1f} pkt/s')
    if bs_thr:
        ax.plot(bs_t, bs_thr, color=COLOR_BASELINE, lw=1.8, ls='--',
                label=f'Base μ={np.mean(bs_thr):.1f} pkt/s')
    ax.set_title('Throughput (pkts/sec)  ↑ higher = better',
                 fontsize=10, fontweight='bold', color=COLOR_TEXT)
    ax.set_ylabel('pkt/s', color=COLOR_TEXT, fontsize=8)
    safe_legend(ax, **leg_kw)

    # ── 3. Packet Loss ───────────────────────────────────────────
    ax = axes['pkt_loss']
    ax.cla(); ax.set_facecolor(COLOR_PANEL)
    ax.grid(True, color=COLOR_GRID, linewidth=0.5, alpha=0.7)
    if rl_pkt:
        ax.plot(rl_t, rl_pkt, color=COLOR_RL, lw=1.8,
                label=f'RL   μ={np.mean(rl_pkt):.1f}%')
    if bs_pkt:
        ax.plot(bs_t, bs_pkt, color=COLOR_BASELINE, lw=1.8, ls='--',
                label=f'Base μ={np.mean(bs_pkt):.1f}%')
    ax.set_title('Packet Loss Rate (%)  ↓ lower = better',
                 fontsize=10, fontweight='bold', color=COLOR_TEXT)
    ax.set_ylabel('%', color=COLOR_TEXT, fontsize=8)
    safe_legend(ax, **leg_kw)

    # ── 4. RL Reward & Epsilon ───────────────────────────────────
    ax = axes['reward']
    ax.cla(); ax.set_facecolor(COLOR_PANEL)
    ax.grid(True, color=COLOR_GRID, linewidth=0.5, alpha=0.7)
    if rl_rew:
        ax.plot(rl_t, rl_rew, color=COLOR_RL, lw=1.8, label='RL Reward')
        if len(rl_rew) > 10:
            ma = pd.Series(rl_rew).rolling(10).mean().tolist()
            ax.plot(rl_t, ma, color='#FFD700', lw=2.2, label='10-pt MA')
    if rl_eps:
        ax2 = ax.twinx()
        ax2.plot(rl_t, rl_eps, color='#FF9800',
                 lw=1.2, ls=':', alpha=0.7, label='ε')
        ax2.set_ylabel('ε', color='#FF9800', fontsize=8)
        ax2.tick_params(colors='#FF9800')
        ax2.set_ylim(0, 0.25)
        ax2.spines['right'].set_edgecolor('#FF9800')
    ax.set_title('RL Reward & Exploration (ε)',
                 fontsize=10, fontweight='bold', color=COLOR_TEXT)
    ax.set_ylabel('Reward', color=COLOR_TEXT, fontsize=8)
    safe_legend(ax, **leg_kw)

    # ── 5. Per-Device Latency ────────────────────────────────────
    ax = axes['per_device']
    ax.cla(); ax.set_facecolor(COLOR_PANEL)
    ax.grid(True, color=COLOR_GRID, linewidth=0.5, alpha=0.7)
    devs     = ['Buds', 'Mouse', 'Keyboard']
    has_rl   = bool(rl_bud and rl_mou and rl_kbd)
    has_base = bool(bs_bud and bs_mou and bs_kbd)
    if has_rl or has_base:
        x = np.arange(len(devs))
        w = 0.35
        if has_rl:
            rl_means = [np.mean(rl_bud), np.mean(rl_mou), np.mean(rl_kbd)]
            bars = ax.bar(x - w/2, rl_means, w,
                          color=COLOR_RL, alpha=0.85, label='RL')
            for b in bars:
                ax.text(b.get_x() + b.get_width()/2,
                        b.get_height() + 0.3,
                        f'{b.get_height():.1f}',
                        ha='center', va='bottom',
                        color=COLOR_TEXT, fontsize=7)
        if has_base:
            base_means = [np.mean(bs_bud), np.mean(bs_mou), np.mean(bs_kbd)]
            bars = ax.bar(x + w/2, base_means, w,
                          color=COLOR_BASELINE, alpha=0.85, label='Baseline')
            for b in bars:
                ax.text(b.get_x() + b.get_width()/2,
                        b.get_height() + 0.3,
                        f'{b.get_height():.1f}',
                        ha='center', va='bottom',
                        color=COLOR_TEXT, fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(devs, color=COLOR_TEXT, fontsize=9)
        safe_legend(ax, **leg_kw)
    ax.set_title('Per-Device Latency (ms)',
                 fontsize=10, fontweight='bold', color=COLOR_TEXT)
    ax.set_ylabel('ms', color=COLOR_TEXT, fontsize=8)

    # ── 6. Summary Stats ─────────────────────────────────────────
    ax = axes['stats']
    ax.cla(); ax.set_facecolor(COLOR_PANEL); ax.axis('off')
    ax.set_title('Summary Statistics',
                 fontsize=10, fontweight='bold', color=COLOR_TEXT)

    rl_lat_m,  _ = stats(rl_data['avg_latency'])
    bs_lat_m,  _ = stats(baseline_data['avg_latency'])
    rl_thr_m,  _ = stats(rl_data['throughput'])
    bs_thr_m,  _ = stats(baseline_data['throughput'])
    rl_pkt_m,  _ = stats(rl_data['packet_loss'])
    bs_pkt_m,  _ = stats(baseline_data['packet_loss'])
    rl_rew_m,  _ = stats(rl_data['reward'])
    bs_rew_m,  _ = stats(baseline_data['reward'])

    lat_imp = improvement(rl_lat_m, bs_lat_m, lower_is_better=True)
    thr_imp = improvement(rl_thr_m, bs_thr_m, lower_is_better=False)
    pkt_imp = improvement(rl_pkt_m, bs_pkt_m, lower_is_better=True)
    rew_imp = improvement(rl_rew_m, bs_rew_m, lower_is_better=False)

    rows = [
        ['Metric',       'RL',              'Baseline',        'Δ Improvement'],
        ['Latency (ms)', f'{rl_lat_m:.1f}', f'{bs_lat_m:.1f}', f'{lat_imp:+.1f}%'],
        ['Throughput',   f'{rl_thr_m:.1f}', f'{bs_thr_m:.1f}', f'{thr_imp:+.1f}%'],
        ['Pkt Loss (%)', f'{rl_pkt_m:.1f}', f'{bs_pkt_m:.1f}', f'{pkt_imp:+.1f}%'],
        ['Reward',       f'{rl_rew_m:.1f}', f'{bs_rew_m:.1f}', f'{rew_imp:+.1f}%'],
        ['Samples',
         str(len(rl_data['time'])),
         str(len(baseline_data['time'])), ''],
    ]
    n_rows = len(rows)
    col_x  = [0.02, 0.30, 0.58, 0.80]

    for r, row in enumerate(rows):
        bg = '#2a2a4e' if r == 0 else (COLOR_PANEL if r % 2 == 0 else '#1f1f3a')
        ax.axhspan(1 - (r + 1) / n_rows, 1 - r / n_rows,
                   color=bg, alpha=0.6)
        for c, (cx, val) in enumerate(zip(col_x, row)):
            color  = COLOR_TEXT
            weight = 'bold' if r == 0 else 'normal'
            if r > 0 and c == 3 and val:
                try:
                    v = float(val.replace('%', '').replace('+', ''))
                    color = '#4CAF50' if v > 0 else \
                            ('#F44336' if v < 0 else COLOR_TEXT)
                except ValueError:
                    pass
            ax.text(cx, 1 - (r + 0.5) / n_rows, val,
                    transform=ax.transAxes,
                    ha='left', va='center',
                    color=color, fontsize=8.5, fontweight=weight)

    badge_col = (COLOR_RL if current_mode == 'RL'
                 else COLOR_BASELINE if current_mode == 'BASELINE'
                 else '#555555')
    ax.text(0.97, 0.03, f'MODE: {current_mode}',
            transform=ax.transAxes, ha='right', va='bottom',
            color='white', fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3',
                      facecolor=badge_col, alpha=0.9))
    ax.text(0.97, 0.97, f'Total samples: {total}',
            transform=ax.transAxes, ha='right', va='top',
            color=COLOR_TEXT, fontsize=7)

    mode_text.set_text(
        f'Mode: {current_mode}  |  '
        f'RL samples: {len(rl_data["time"])}  |  '
        f'Baseline samples: {len(baseline_data["time"])}'
    )


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────
def main():
    print()
    print("=" * 60)
    print("  BLE RL SCHEDULER — PYTHON DASHBOARD")
    print("=" * 60)
    print(f"  Matplotlib : {matplotlib.__version__}")
    print(f"  Save dir   : {DESKTOP}")
    print("=" * 60)
    print()
    print("  ⚠️   BEFORE RUNNING:")
    print("  Close the Arduino IDE Serial Monitor for the Central ESP32.")
    print("  (Port must not be open elsewhere — [Errno 16] = port busy)")
    print()

    port = choose_port()

    threading.Thread(target=serial_reader, args=(port,), daemon=True).start()
    threading.Thread(target=csv_saver,                   daemon=True).start()
    time.sleep(1)

    fig, axes = setup_figure()
    mode_text = fig.text(
        0.5, 0.005,
        'Waiting for ESP32 data...',
        ha='center', color='#aaaaaa', fontsize=9
    )
    # Must assign to a variable — without this Python's garbage collector
    # destroys the animation object immediately and nothing animates.
    # plt.show() takes no arguments — anim stays alive because it's a
    # local variable that persists until show() returns.
    anim = animation.FuncAnimation(  # noqa: F841
        fig, update_plot, fargs=(axes, mode_text),
        interval=1000, blit=False, cache_frame_data=False
    )
    fig.anim = anim          # also attach to fig so GC cannot collect it
    plt.show()
    print("\n✅  Dashboard closed. Results saved to Desktop.")


if __name__ == '__main__':
    main()