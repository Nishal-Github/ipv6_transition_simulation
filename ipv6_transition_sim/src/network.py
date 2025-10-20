# src/network.py
import simpy
import random
import math
import numpy as np
import pandas as pd
from .mechanisms import TRAFFIC_TYPES

class Network:
    def __init__(self, env: simpy.Environment, mechanism_name: str, config: dict, mtu: int = 1500):
        self.env = env
        self.mechanism = mechanism_name
        self.config = config
        self.store = simpy.Store(env)
        self.proc = env.process(self.run())
        self.mtu = mtu
        self.metrics = {
            t: {"latencies": [], "sent": 0, "loss": 0, "fragments": 0,
                "overhead_bytes": 0, "bytes_sent": 0}
            for t in TRAFFIC_TYPES
        }

    def run(self):
        while True:
            pkt = yield self.store.get()
            t_type = pkt["type"]
            yield self.env.timeout(self.config["proc_delay"] / 1000.0)
            if random.random() < self.config.get("loss_prob", 0.0):
                self.metrics[t_type]["loss"] += 1
                continue
            payload = pkt["size"]
            overhead = self.config.get("overhead", 0)
            total_size = payload + overhead

            # accumulate both payload and overhead separately
            self.metrics[t_type]["overhead_bytes"] += overhead
            self.metrics[t_type]["payload_bytes"] = self.metrics[t_type].get("payload_bytes", 0) + payload
            self.metrics[t_type]["bytes_sent"] += total_size

            # fragmentation count (unchanged)
            frags = max(0, math.ceil(total_size / self.mtu) - 1)
            self.metrics[t_type]["fragments"] += frags

            # --- Jitter model: traffic + mechanism bias + occasional bursts ---
            base_j = TRAFFIC_TYPES[t_type].get("jitter_base_ms", 0.5)
            bias_j = self.config.get("jitter_bias_ms", 0.0)

            # Gaussian variation around (base + bias); stdev proportional to mean
            mu = base_j + bias_j  # typical center ~ DS-Lite > NAT64 > DualStack
            sigma = max(0.15, 0.35 * mu)  # variability scale
            jitter_ms = max(0.0, random.gauss(mu, sigma))  # never negative

            # occasional burst jitter (queueing/AFTR contention)
            if random.random() < self.config.get("jitter_spike_prob", 0.0):
                jitter_ms += random.uniform(0.6 * mu, 1.4 * mu)

            delay_s = (self.config.get("base_delay", 0) +
                       self.config.get("proc_delay", 0) +
                       TRAFFIC_TYPES[t_type]["base_latency"] +
                       jitter_ms) / 1000.0

            self.metrics[t_type]["latencies"].append(delay_s)
            self.metrics[t_type]["sent"] += 1

            yield self.env.timeout(delay_s)

    def send_packet(self, pkt: dict):
        self.store.put(pkt)

    def to_dataframe(self):
        rows = []
        sim_time = self.env.now if hasattr(self.env, "now") else None
        for t, d in self.metrics.items():
            total_packets = d["sent"] + d["loss"]
            if total_packets == 0:
                continue
            avg_lat = float(np.mean(d["latencies"])) if d["latencies"] else 0.0
            jitter = float(np.std(d["latencies"])) if d["latencies"] else 0.0
            loss_pct = 100.0 * d["loss"] / max(1, total_packets)
            throughput_mbps = (d["bytes_sent"] * 8.0 / (sim_time if sim_time and sim_time>0 else 1.0)) / 1e6
            rows.append({
                "Mechanism": self.mechanism,
                "Traffic": t,
                "Packets Sent": d["sent"],
                "Packets Lost": d["loss"],
                "Avg Latency (ms)": round(avg_lat * 1000.0, 3),
                "Jitter (ms)": round(jitter * 1000.0, 3),
                "Packet Loss (%)": round(loss_pct, 4),
                "Throughput (Mbps)": round(throughput_mbps, 6),
                "Fragments": int(d["fragments"]),
                "Overhead (KB)": round(d["overhead_bytes"] / 1024.0, 4)
            })
        return pd.DataFrame(rows)
