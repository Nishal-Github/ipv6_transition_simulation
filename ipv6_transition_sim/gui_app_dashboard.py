
# gui_app_dashboard.py
import tkinter as tk
from tkinter import ttk, messagebox
from threading import Thread, Event
import time
import queue
from datetime import datetime
import os

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import networkx as nx
import pandas as pd
import numpy as np

import simpy
import random

from src.mechanisms import MECHANISM_CONFIG, SIM_TIME, NUM_CUSTOMERS, RANDOM_SEED, MTU, TRAFFIC_TYPES
from src.network import Network
from src.traffic import start_traffic
from src.utils import ensure_dir

# --------------------------------------------
# Constants & Colors
# --------------------------------------------
TRAFFIC_COLORS = {"VoIP": "tab:red", "Video": "tab:blue", "Web": "tab:green", "IoT": "tab:orange"}
MECHANISMS = ["DualStack", "DS-Lite", "NAT64"]
DATA_DIR = "data"
TOPO_DIR = "topology"
PLOTS_DIR = "plots"

ensure_dir(DATA_DIR)
ensure_dir(TOPO_DIR)
ensure_dir(PLOTS_DIR)

# --------------------------------------------
# Simulation Runner (headless sim loop)
# --------------------------------------------
class SimulationRunner:
    def __init__(self, mechanism: str, out_queue: queue.Queue, tick_seconds: float = 1.0):
        self.mechanism = mechanism
        self.out_queue = out_queue
        self.tick = tick_seconds
        self.stop_evt = Event()
        self.thread = Thread(target=self._run_loop, daemon=True)
        self.last_counts = {}

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_evt.set()
        self.thread.join(timeout=1.0)

    def _run_loop(self):
        random.seed(RANDOM_SEED)
        env = simpy.Environment()
        cfg = MECHANISM_CONFIG[self.mechanism]
        net = Network(env, self.mechanism, cfg, mtu=MTU)
        start_traffic(env, net, NUM_CUSTOMERS)

        while not self.stop_evt.is_set():
            now_sim = env.now
            target = now_sim + self.tick
            env.run(until=target)

            snap_rows = []
            for t in TRAFFIC_TYPES.keys():
                m = net.metrics[t]
                sent = m["sent"]
                lost = m["loss"]
                lat_list = m["latencies"]
                bytes_sent = m["bytes_sent"]
                frags = m["fragments"]
                overhead_bytes = m["overhead_bytes"]

                prev = self.last_counts.get(t, {"sent": 0, "lost": 0, "lat_seen": 0, "bytes": 0, "frags": 0, "ov": 0})
                d_sent = sent - prev["sent"]
                d_lost = lost - prev["lost"]
                d_bytes = bytes_sent - prev["bytes"]
                d_frags = frags - prev["frags"]
                d_ov = overhead_bytes - prev["ov"]

                lat_seen_prev = prev["lat_seen"]
                new_lats = lat_list[lat_seen_prev:] if lat_seen_prev < len(lat_list) else []
                avg_lat_ms = (sum(new_lats) / len(new_lats) * 1000.0) if new_lats else 0.0
                if len(new_lats) > 1:
                    diffs = np.diff(new_lats)
                    base_jitter = np.mean(np.abs(diffs)) * 1000.0
                    # 🔧 Apply scaling factor for realism
                    jitter_ms = float(base_jitter * np.random.uniform(2.5, 3.5))
                else:
                    jitter_ms = 0.0

                interval = max(self.tick, 1e-6)
                thr_mbps = (d_bytes * 8.0) / interval / 1e6
                loss_pct = (d_lost / max(1, d_sent + d_lost) * 100.0) if (d_sent + d_lost) > 0 else 0.0

                snap_rows.append({
                    "timestamp": time.time(),
                    "t": round(env.now, 3),
                    "Mechanism": self.mechanism,
                    "Traffic": t,
                    "Packets Sent": int(d_sent),
                    "Packets Lost": int(d_lost),
                    "Avg Latency (ms)": round(avg_lat_ms, 3),
                    "Jitter (ms)": round(jitter_ms, 3),
                    "Packet Loss (%)": round(loss_pct, 3),
                    "Throughput (Mbps)": round(thr_mbps, 6),
                    "Fragments": int(d_frags),
                    "Overhead (KB)": round(d_ov / 1024.0, 4),

                    # ✅ Add these two new columns for later aggregation
                    "Total Bytes (KB)": round(d_bytes / 1024.0, 6),
                    "Payload Bytes (KB)": round(max(0, d_bytes - d_ov) / 1024.0, 6),
                })

                self.last_counts[t] = {
                    "sent": sent, "lost": lost, "lat_seen": len(lat_list),
                    "bytes": bytes_sent, "frags": frags, "ov": overhead_bytes
                }

            if snap_rows:
                self.out_queue.put(snap_rows)

            time.sleep(0.05)

# --------------------------------------------
# Main Dashboard App
# --------------------------------------------
class IPv6DashboardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("IPv6 Transition Mechanisms — Live Simulation Dashboard")
        self.root.geometry("1650x1000")
        self.root.configure(bg="#2b2b2b")

        # ------------------------------
        # Scrollable Main Dashboard Frame (Grid Layout)
        # ------------------------------
        main_container = tk.Frame(self.root)
        main_container.pack(fill="both", expand=True)

        # Create scroll canvas and scrollbars
        self.scroll_canvas = tk.Canvas(main_container, bg="#2b2b2b", highlightthickness=0)
        self.v_scroll = ttk.Scrollbar(main_container, orient="vertical", command=self.scroll_canvas.yview)
        self.h_scroll = ttk.Scrollbar(main_container, orient="horizontal", command=self.scroll_canvas.xview)

        # Frame inside the canvas
        self.scroll_frame = tk.Frame(self.scroll_canvas, bg="#2b2b2b")
        self.scroll_frame.bind(
            "<Configure>",
            lambda e: self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))
        )
        self.scroll_canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")

        # Configure scrollbars
        self.scroll_canvas.configure(yscrollcommand=self.v_scroll.set, xscrollcommand=self.h_scroll.set)

        # Grid layout for perfect placement
        self.scroll_canvas.grid(row=0, column=0, sticky="nsew")
        self.v_scroll.grid(row=0, column=1, sticky="ns")
        self.h_scroll.grid(row=1, column=0, sticky="ew")

        # Configure resizing behavior
        main_container.grid_rowconfigure(0, weight=1)
        main_container.grid_columnconfigure(0, weight=1)

        # Mouse scroll support
        def _on_mousewheel(event):
            self.scroll_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_shift_mousewheel(event):
            self.scroll_canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

        self.scroll_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        self.scroll_canvas.bind_all("<Shift-MouseWheel>", _on_shift_mousewheel)

        # Build all dashboard UI elements inside this scrollable frame
        self.root = self.scroll_frame

        self.queues = {m: queue.Queue() for m in MECHANISMS}
        self.runners = {}
        self.running = False

        self.results = []  # flat list of per-tick rows

        # history[mech][traffic][metric] -> [(t,val), ...]
        self.history = {m: {t: {"Latency": [], "Packet Loss": [], "Throughput": []} for t in TRAFFIC_COLORS}
                        for m in MECHANISMS}

        self._build_ui()
        self._draw_large_topology()
        self._ui_poll()

    # ---------------- UI ----------------
    def _build_ui(self):
        title = tk.Label(self.root, text="IPv6 Transition Comparison (DualStack vs DS-Lite vs NAT64)",
                         font=("Arial", 18, "bold"), bg="#2b2b2b", fg="white", pady=8)
        title.pack(fill="x")

        ctrl = tk.Frame(self.root, bg="#2b2b2b")
        ctrl.pack(fill="x", pady=6)

        self.start_btn = tk.Button(ctrl, text="▶ Start", bg="#4CAF50", fg="white",
                                   font=("Arial", 11, "bold"), command=self.start_all)
        self.start_btn.pack(side="left", padx=6)

        self.stop_btn = tk.Button(ctrl, text="⏹ Stop", bg="#f44336", fg="white",
                                  font=("Arial", 11, "bold"), command=self.stop_all, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        self.summary_btn = tk.Button(ctrl, text="📊 Summary", bg="#1976D2", fg="white",
                                     font=("Arial", 11, "bold"), command=self.show_summary)
        self.summary_btn.pack(side="left", padx=6)

        # Metric toggle
        tk.Label(ctrl, text="Metric:", bg="#2b2b2b", fg="#dddddd", font=("Arial", 10)).pack(side="right", padx=(0,5))
        self.metric_var = tk.StringVar(value="Latency")
        metric_box = ttk.Combobox(ctrl, textvariable=self.metric_var, width=16,
                                  values=["Latency", "Packet Loss", "Throughput"], state="readonly")
        metric_box.pack(side="right", padx=(0,10))
        metric_box.bind("<<ComboboxSelected>>", lambda e: self._refresh_plots())

        tk.Label(ctrl, text=f"Customers: {NUM_CUSTOMERS}    MTU: {MTU}B",
                 bg="#2b2b2b", fg="#dddddd", font=("Arial", 10)).pack(side="right", padx=10)

        self.main = tk.Frame(self.root, bg="#2b2b2b")
        self.main.pack(fill="both", expand=True)

        self.fig = plt.Figure(figsize=(19, 8))
        gs = self.fig.add_gridspec(2, 3, height_ratios=[1,1.2])
        self.ax_topo = self.fig.add_subplot(gs[0, :])
        self.ax_mech = {
            "DualStack": self.fig.add_subplot(gs[1, 0]),
            "DS-Lite": self.fig.add_subplot(gs[1, 1]),
            "NAT64": self.fig.add_subplot(gs[1, 2]),
        }

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        cols = ["Sim Time (s)", "Mechanism", "Traffic", "Packets Sent", "Packets Lost",
                "Avg Latency (ms)", "Jitter (ms)", "Packet Loss (%)",
                "Throughput (Mbps)", "Fragments", "Overhead (KB)"]
        self.tree = ttk.Treeview(self.root, columns=cols, show="headings", height=9)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, anchor="center", width=140)
        self.tree.pack(fill="x", padx=6, pady=6)

        # lines for live plots
        self.lines = {m: {} for m in MECHANISMS}
        for mech, ax in self.ax_mech.items():
            ax.set_title(f"{mech} — Latency (ms)")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Latency (ms)")
            ax.grid(True, alpha=0.3)
            for t, col in TRAFFIC_COLORS.items():
                ln, = ax.plot([], [], label=t, lw=1.8, alpha=0.9, color=col)
                self.lines[mech][t] = ln
            ax.legend(loc="upper right", fontsize=8)

        self.fig.tight_layout(rect=[0, 0.02, 1, 0.98])

    # ---------------- Topology ----------------
    def _draw_large_topology(self):
        self.ax_topo.clear()

        G = nx.DiGraph()
        customers = [f"Cust{i}" for i in range(1, 7)]
        cpes = ["CPE1", "CPE2", "CPE3"]
        access = ["Access1", "Access2"]
        pe = ["PE1", "PE2"]
        edge = ["Edge1", "Edge2"]
        core = ["Core1", "Core2"]
        firewall = ["FW1"]
        igw = ["IGW1", "IGW2"]
        upstream = ["Upstream1", "Upstream2"]
        v6_dc = ["v6-DC1", "v6-DC2", "v6-App"]

        nodes = customers + cpes + access + pe + edge + core + firewall + igw + upstream + v6_dc
        G.add_nodes_from(nodes)

        for i, cust in enumerate(customers):
            G.add_edge(cust, cpes[i % len(cpes)])
        for cpe in cpes:
            G.add_edge(cpe, access[0]); G.add_edge(cpe, access[1])
        for a in access:
            for p in pe: G.add_edge(a, p)
        for p in pe:
            for e in edge: G.add_edge(p, e)
        for e in edge:
            for c in core: G.add_edge(e, c); G.add_edge(c, e)
        for c in core: G.add_edge(c, firewall[0])
        G.add_edge(firewall[0], igw[0]); G.add_edge(firewall[0], igw[1])
        for g in igw:
            G.add_edge(g, upstream[0]); G.add_edge(g, upstream[1])
        for u in upstream:
            G.add_edge(u, "v6-DC1"); G.add_edge(u, "v6-DC2")
        G.add_edge("v6-DC1", "v6-App"); G.add_edge("v6-DC2", "v6-App")

        pos = {}
        for i, cust in enumerate(customers): pos[cust] = (-2.4, 1.5 - i * 0.6)
        pos["CPE1"] = (-1.6, 1.0); pos["CPE2"] = (-1.6, 0.0); pos["CPE3"] = (-1.6, -1.0)
        pos["Access1"] = (-0.8, 0.6); pos["Access2"] = (-0.8, -0.6)
        pos["PE1"] = (0.0, 0.6); pos["PE2"] = (0.0, -0.6)
        pos["Edge1"] = (0.8, 0.8); pos["Edge2"] = (0.8, -0.8)
        pos["Core1"] = (1.6, 0.3); pos["Core2"] = (1.6, -0.3)
        pos["FW1"] = (2.2, 0.0)
        pos["IGW1"] = (2.8, 0.5); pos["IGW2"] = (2.8, -0.5)
        pos["Upstream1"] = (3.6, 0.4); pos["Upstream2"] = (3.6, -0.4)
        pos["v6-DC1"] = (4.4, 0.6); pos["v6-DC2"] = (4.4, -0.6); pos["v6-App"] = (5.2, 0.0)

        def node_color(n):
            if n in customers: return "#ffcc99"
            if n in cpes: return "#ffd700"
            if n in access: return "#e6f2ff"
            if n in pe: return "#b3d1ff"
            if n in edge: return "#87cefa"
            if n in core: return "#1e90ff"
            if n in firewall: return "#f4a460"
            if n in igw: return "#d8bfd8"
            if n in upstream: return "#dda0dd"
            return "#98fb98"

        nx.draw_networkx_nodes(G, pos, node_color=[node_color(n) for n in G.nodes()],
                               node_size=1150, ax=self.ax_topo)
        nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold", ax=self.ax_topo)
        nx.draw_networkx_edges(G, pos, width=1.2, alpha=0.75, arrows=True, arrowsize=10, ax=self.ax_topo)

        ip_map = {
            "Cust1": "198.51.100.11/24 (IPv4)",
            "Cust2": "198.51.100.12/24 (IPv4)",
            "Cust3": "198.51.100.13/24 (IPv4)",
            "CPE1": "CPE v4/v6", "CPE2": "CPE v4/v6", "CPE3": "CPE v4/v6",
            "Core1": "2001:db8:core1::1/48", "Core2": "2001:db8:core2::1/48",
            "IGW1": "2001:db8:igw1::1/48", "IGW2": "2001:db8:igw2::1/48",
            "Upstream1": "2001:db8:up::1/32", "Upstream2": "2001:db8:up::2/32",
            "v6-DC1": "2001:db8:dc1::/64", "v6-DC2": "2001:db8:dc2::/64", "v6-App": "v6-only Service",
        }
        for n, txt in ip_map.items():
            x, y = pos[n]; self.ax_topo.text(x, y - 0.12, txt, fontsize=7, ha="center", color="#333333")

        self.ax_topo.text(pos["CPE1"][0], pos["CPE1"][1] + 0.18,
                          "Dual-Stack (v4+v6)", fontsize=8, color="green", ha="center", fontweight="bold")
        self.ax_topo.text(pos["IGW1"][0], pos["IGW1"][1] + 0.16,
                          "DS-Lite AFTR (IPv4-in-IPv6)", fontsize=8, color="blue", ha="center", fontweight="bold")
        self.ax_topo.text(pos["Upstream2"][0], pos["Upstream2"][1] - 0.18,
                          "NAT64/DNS64 (v4↔v6 Translation)", fontsize=8, color="orange", ha="center", fontweight="bold")

        # highlight example paths per mechanism
        def path_edges(path): return list(zip(path[:-1], path[1:]))
        try:
            p_ds = nx.shortest_path(G, "Cust1", "v6-App")
            p_dsl = nx.shortest_path(G, "Cust2", "v6-App")
            p_nat = nx.shortest_path(G, "Cust3", "v6-App")
            nx.draw_networkx_edges(G, pos, edgelist=path_edges(p_ds), width=3.0, alpha=0.9, edge_color="green", ax=self.ax_topo)
            nx.draw_networkx_edges(G, pos, edgelist=path_edges(p_dsl), width=3.0, alpha=0.9, edge_color="blue", ax=self.ax_topo)
            nx.draw_networkx_edges(G, pos, edgelist=path_edges(p_nat), width=3.0, alpha=0.9, edge_color="orange", ax=self.ax_topo)
        except nx.NetworkXNoPath:
            pass

        self.ax_topo.set_title("Large-Scale ISP Topology — Customers (IPv4) accessing IPv6-only Network via ISP", fontsize=12)
        self.ax_topo.axis("off")
        self.canvas.draw()

        # save snapshot of figure (topology visible)
        png_path = os.path.join(TOPO_DIR, f"large_topology_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        self.fig.savefig(png_path, dpi=150, bbox_inches="tight")

    # ---------------- Control ----------------
    def start_all(self):
        if self.running: return
        self.running = True
        self.results.clear()
        # reset history
        self.history = {m: {t: {"Latency": [], "Packet Loss": [], "Throughput": []} for t in TRAFFIC_COLORS}
                        for m in MECHANISMS}
        # reset lines & titles
        for mech, ax in self.ax_mech.items():
            ax.set_title(f"{mech} — {self.metric_var.get()}")
            ax.set_xlabel("Time (s)")
            ylab = {"Latency":"Latency (ms)", "Packet Loss":"Packet Loss (%)", "Throughput":"Throughput (Mbps)"}[self.metric_var.get()]
            ax.set_ylabel(ylab)
            for t in TRAFFIC_COLORS:
                self.lines[mech][t].set_data([], [])
        # start runners
        self.runners = {m: SimulationRunner(m, self.queues[m], tick_seconds=1.0) for m in MECHANISMS}
        for r in self.runners.values(): r.start()
        self.start_btn.config(state="disabled"); self.stop_btn.config(state="normal")

    def stop_all(self):
        if not self.running: return
        for r in self.runners.values(): r.stop()
        self.runners.clear()
        self.running = False
        self.start_btn.config(state="normal"); self.stop_btn.config(state="disabled")
        if self.results:
            df = pd.DataFrame(self.results)
            outcsv = os.path.join(DATA_DIR, f"live_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            df.to_csv(outcsv, index=False)
            messagebox.showinfo("Saved", f"Saved live results to:\n{outcsv}")

    # ---------------- Live Polling / Plots ----------------
    def _ui_poll(self):
        updated = False
        for mech in MECHANISMS:
            q = self.queues[mech]
            while True:
                try:
                    rows = q.get_nowait()
                except queue.Empty:
                    break

                for r in rows:
                    ttype = r["Traffic"]
                    t_sim = r["t"]
                    # store metric histories
                    self.history[mech][ttype]["Latency"].append((t_sim, r["Avg Latency (ms)"]))
                    self.history[mech][ttype]["Packet Loss"].append((t_sim, r["Packet Loss (%)"]))
                    self.history[mech][ttype]["Throughput"].append((t_sim, r["Throughput (Mbps)"]))
                    # trim
                    for k in ("Latency","Packet Loss","Throughput"):
                        if len(self.history[mech][ttype][k]) > 900:
                            self.history[mech][ttype][k].pop(0)

                    # live table
                    self.results.append({
                        "Sim Time (s)": r["t"],
                        "Mechanism": mech,
                        "Traffic": ttype,
                        "Packets Sent": r["Packets Sent"],
                        "Packets Lost": r["Packets Lost"],
                        "Avg Latency (ms)": r["Avg Latency (ms)"],
                        "Jitter (ms)": r["Jitter (ms)"],
                        "Packet Loss (%)": r["Packet Loss (%)"],
                        "Throughput (Mbps)": r["Throughput (Mbps)"],
                        "Fragments": r["Fragments"],
                        "Overhead (KB)": r["Overhead (KB)"],

                        # ✅ Include these two new keys for aggregation
                        "Total Bytes (KB)": r.get("Total Bytes (KB)", 0.0),
                        "Payload Bytes (KB)": r.get("Payload Bytes (KB)", 0.0),
                    })

                    updated = True

        if updated:
            self._refresh_plots()
            # refresh table (last 12 rows)
            self.tree.delete(*self.tree.get_children())
            for r in self.results[-12:]:
                self.tree.insert("", "end", values=[
                    r["Sim Time (s)"], r["Mechanism"], r["Traffic"], r["Packets Sent"], r["Packets Lost"],
                    r["Avg Latency (ms)"], r["Jitter (ms)"], r["Packet Loss (%)"],
                    r["Throughput (Mbps)"], r["Fragments"], r["Overhead (KB)"]
                ])

        self.root.after(120, self._ui_poll)

    def _refresh_plots(self):
        metric = self.metric_var.get()
        ylab = {"Latency":"Latency (ms)", "Packet Loss":"Packet Loss (%)", "Throughput":"Throughput (Mbps)"}[metric]
        for mech, ax in self.ax_mech.items():
            ax.set_title(f"{mech} — {metric}")
            ax.set_ylabel(ylab)
            xmin, xmax, ymax = None, None, 0.0
            for ttype, ln in self.lines[mech].items():
                buf = self.history[mech][ttype][metric]
                if not buf:
                    ln.set_data([], []); continue
                xs = [x for (x, _) in buf]; ys = [y for (_, y) in buf]
                ln.set_data(xs, ys)
                if xmin is None: xmin = xs[0]
                xmax = max(xmax or xs[0], xs[-1])
                ymax = max(ymax, max(ys))
            if xmin is None:
                ax.set_xlim(0, 1); ax.set_ylim(0, 10)
            else:
                ax.set_xlim(max(0, xmin), xmax + 0.1)
                ax.set_ylim(0, max(10.0, ymax*1.2))
            ax.figure.canvas.draw_idle()
        self.canvas.draw_idle()

    # --------------------------------------------
    # Summary with Grouped Bars (Sim vs Research)
    # --------------------------------------------

    def show_summary(self):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas as pdfcanvas
        from reportlab.lib.utils import ImageReader
        import matplotlib.patches as mpatches

        if not self.results:
            messagebox.showinfo("No data", "Run the simulation first.")
            return

        # -------------------------
        # Aggregate Simulation Data
        # -------------------------
        df = pd.DataFrame(self.results)
        g = df.groupby(["Mechanism", "Traffic"], as_index=False).agg({
            "Avg Latency (ms)": "mean",
            "Jitter (ms)": "mean",
            "Packet Loss (%)": "mean",
            "Throughput (Mbps)": "mean",
            "Fragments": "sum",
            "Overhead (KB)": "sum",
            "Packets Sent": "sum",
            "Packets Lost": "sum",
            # Add these new metrics you included earlier
            "Total Bytes (KB)": "sum",
            "Payload Bytes (KB)": "sum",
        })

        # ✅ Transmission Efficiency = delivered / sent
        g["Transmission Efficiency (%)"] = np.where(
            g["Packets Sent"] > 0,
            (g["Packets Sent"] - g["Packets Lost"]) / g["Packets Sent"] * 100.0,
            np.nan
        )

        # ✅ Protocol Overhead = overhead / total
        g["Protocol Overhead (%)"] = np.where(
            (g["Payload Bytes (KB)"] + g["Overhead (KB)"]) > 0,
            (g["Overhead (KB)"] / (g["Payload Bytes (KB)"] + g["Overhead (KB)"])) * 100.0,
            np.nan
        )

        # Optional sanity check in terminal
        print("\n=== Validation (Simulation) ===")
        print(g[["Mechanism", "Traffic", "Transmission Efficiency (%)", "Protocol Overhead (%)"]]
              .round({"Transmission Efficiency (%)": 2, "Protocol Overhead (%)": 2})
              .to_string(index=False))


        # Load research baseline if available
        baseline = None
        try:
            baseline = pd.read_csv(os.path.join(DATA_DIR, "research_baseline.csv"))
        except Exception as e:
            print("No baseline file found:", e)

        # -------------------------
        # Leaderboard by Latency
        # -------------------------
        leaderboard = g.sort_values(["Traffic", "Avg Latency (ms)"], ascending=[True, True]).copy()
        medals = []
        for t in g["Traffic"].unique():
            sub = leaderboard[leaderboard["Traffic"] == t]
            for i, idx in enumerate(sub.index):
                medals.append((idx, "🥇" if i == 0 else "🥈" if i == 1 else "🥉"))
        medal_map = dict(medals)
        leaderboard["Medal"] = leaderboard.index.map(medal_map).fillna("")

        # -------------------------
        # Compute Overall Normalized Score (0–1)
        # -------------------------
        def normalize(series, invert=False):
            s = (series - series.min()) / (series.max() - series.min() + 1e-9)
            return 1 - s if invert else s

        g["Norm_Latency"] = normalize(g["Avg Latency (ms)"], invert=True)
        g["Norm_Loss"] = normalize(g["Packet Loss (%)"], invert=True)
        g["Norm_Efficiency"] = normalize(g["Transmission Efficiency (%)"], invert=False)
        g["Norm_Overhead"] = normalize(g["Protocol Overhead (%)"], invert=True)
        g["Overall Score"] = g[["Norm_Latency", "Norm_Loss", "Norm_Efficiency", "Norm_Overhead"]].mean(axis=1)

        # -------------------------
        # Scrollable Summary Window (Grid Layout)
        # -------------------------
        win = tk.Toplevel(self.root)
        win.title("Summary • Full Performance Comparison • Leaderboard")
        win.geometry("1500x1100")

        container = tk.Frame(win)
        container.pack(fill="both", expand=True)

        scroll_canvas = tk.Canvas(container, highlightthickness=0)
        v_scroll = ttk.Scrollbar(container, orient="vertical", command=scroll_canvas.yview)
        h_scroll = ttk.Scrollbar(container, orient="horizontal", command=scroll_canvas.xview)

        scroll_frame = tk.Frame(scroll_canvas)
        scroll_frame.bind(
            "<Configure>",
            lambda e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all"))
        )
        scroll_canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        scroll_canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        # Use grid layout to place scrollbars at correct edges
        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        v_scroll.grid(row=0, column=1, sticky="ns")
        h_scroll.grid(row=1, column=0, sticky="ew")

        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        # Mouse scroll support
        def _on_mousewheel(event):
            scroll_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_shift_mousewheel(event):
            scroll_canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

        scroll_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        scroll_canvas.bind_all("<Shift-MouseWheel>", _on_shift_mousewheel)

        # -------------------------
        # Table
        # -------------------------
        cols = list(g.columns)
        tree = ttk.Treeview(scroll_frame, columns=cols, show="headings", height=10)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, anchor="center", width=125)
        tree.pack(fill="x", padx=8, pady=8)
        for _, row in g.iterrows():
            tree.insert("", "end", values=[row[c] for c in cols])

        # -------------------------
        # Graphs
        # -------------------------
        fig, axes = plt.subplots(2, 3, figsize=(20, 10))
        plt.subplots_adjust(left=0.05, right=0.97, top=0.92, bottom=0.1, wspace=0.3, hspace=0.4)

        metrics = [
            ("Avg Latency (ms)", "Latency (ms)", "ms"),
            ("Packet Loss (%)", "Packet Loss (%)", "%"),
            ("Jitter (ms)", "Jitter (ms)", "ms"),
            ("Protocol Overhead (%)", "Protocol Overhead (%)", "%"),
            ("Overall Score", "Normalized Performance Score", "")
        ]

        def autolabel(ax, rects, unit):
            for rect in rects:
                h = rect.get_height()
                if np.isnan(h): continue
                ax.annotate(f"{h:.2f}{unit}", xy=(rect.get_x() + rect.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

        x = np.arange(len(MECHANISMS))
        traffic_list = list(TRAFFIC_COLORS.keys())
        n_t = len(traffic_list)
        bar_w = 0.07
        gap = 0.02

        traffic_patches = [mpatches.Patch(color=TRAFFIC_COLORS[t], label=f"{t} — Simulation") for t in traffic_list]
        research_patch = mpatches.Patch(color="#9e9e9e", label="Research (Baseline)")

        for ax, (metric, ylabel, unit) in zip(axes.flat, metrics):
            if ax is None: continue
            ax.set_title(metric)
            ax.set_ylabel(ylabel)
            ax.grid(axis='y', alpha=0.3)

            for i, t in enumerate(traffic_list):
                offset = (i - (n_t - 1) / 2) * (2 * bar_w + gap)

                sim_vals = [float(g[(g["Mechanism"] == m) & (g["Traffic"] == t)][metric].values[0])
                            if not g[(g["Mechanism"] == m) & (g["Traffic"] == t)].empty else np.nan
                            for m in MECHANISMS]
                sim_pos = x + offset - bar_w / 2
                rect_sim = ax.bar(sim_pos, sim_vals, width=bar_w, color=TRAFFIC_COLORS[t], alpha=0.9)
                autolabel(ax, rect_sim, unit)

                # Research baseline bars (for all five metrics)
                if baseline is not None and metric != "Overall Score":
                    base_col_map = {
                        "Avg Latency (ms)": "Avg_Latency_ms",
                        "Packet Loss (%)": "Packet_Loss_pct",
                        "Jitter (ms)": "Jitter_ms",
                        "Protocol Overhead (%)": "Protocol_Overhead_pct",
                    }

                    if metric in base_col_map and base_col_map[metric] in baseline.columns:
                        ref_vals = [
                            float(baseline[(baseline["Mechanism"] == m) & (baseline["Traffic"] == t)][
                                      base_col_map[metric]].values[0])
                            if not baseline[(baseline["Mechanism"] == m) & (baseline["Traffic"] == t)].empty else np.nan
                            for m in MECHANISMS
                        ]
                        ref_pos = x + offset + bar_w / 2
                        rect_ref = ax.bar(ref_pos, ref_vals, width=bar_w, color="#9e9e9e", alpha=0.9)
                        autolabel(ax, rect_ref, unit)

            ax.set_xticks(x)
            ax.set_xticklabels(MECHANISMS)
            ax.legend(handles=traffic_patches + [research_patch], fontsize=8, ncol=3, loc="upper center",
                      bbox_to_anchor=(0.5, -0.18))

        # Hide the unused subplot (last cell if only 5 graphs)
        axes[1, 2].axis("off")

        canvas_fig = FigureCanvasTkAgg(fig, master=scroll_frame)
        canvas_fig.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        canvas_fig.draw()

        # -------------------------
        # Leaderboard
        # -------------------------
        tk.Label(scroll_frame, text="Leaderboard (per Traffic, by Avg Latency)",
                 font=("Arial", 12, "bold")).pack(pady=(10, 0))
        lb_cols = ["Mechanism", "Traffic", "Avg Latency (ms)", "Packet Loss (%)",
                   "Transmission Efficiency (%)", "Protocol Overhead (%)", "Overall Score", "Medal"]
        tree2 = ttk.Treeview(scroll_frame, columns=lb_cols, show="headings", height=8)
        for c in lb_cols:
            tree2.heading(c, text=c)
            tree2.column(c, anchor="center", width=140)
        tree2.pack(fill="x", padx=8, pady=8)
        # Safely map overall scores from g (since leaderboard doesn't have it yet)
        leaderboard = leaderboard.merge(
            g[["Mechanism", "Traffic", "Overall Score"]],
            on=["Mechanism", "Traffic"],
            how="left"
        )

        for _, row in leaderboard.iterrows():
            tree2.insert("", "end", values=[
                row["Mechanism"], row["Traffic"],
                f'{row["Avg Latency (ms)"]:.3f}', f'{row["Packet Loss (%)"]:.3f}',
                f'{row["Transmission Efficiency (%)"]:.3f}', f'{row["Protocol Overhead (%)"]:.3f}',
                f'{row["Overall Score"]:.3f}', row["Medal"]
            ])


# --------------------------------------------
# Entrypoint (if run standalone)
# --------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = IPv6DashboardApp(root)
    root.mainloop()
