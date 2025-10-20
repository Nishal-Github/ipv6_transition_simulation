# src/mechanisms.py

RANDOM_SEED = 42
SIM_TIME = 800.0
NUM_CUSTOMERS = 20
MTU = 1500

TRAFFIC_TYPES = {
    "VoIP":  {"rate": 50.0, "base_latency": 10, "size": 60,   "jitter_base_ms": 0.9},
    "Video": {"rate": 200.0,"base_latency": 20, "size": 1200, "jitter_base_ms": 0.7},
    "Web":   {"rate": 5.0,  "base_latency": 50, "size": 1000, "jitter_base_ms": 0.5},
    "IoT":   {"rate": 5.0,  "base_latency": 15, "size": 100,  "jitter_base_ms": 0.6},
}

MECHANISM_CONFIG = {
    "DualStack": {"base_delay": 5,  "proc_delay": 1, "loss_prob": 0.001, "overhead": 0,
                  "jitter_bias_ms": 0.5, "jitter_spike_prob": 0.01},
    "DS-Lite":   {"base_delay": 15, "proc_delay": 4, "loss_prob": 0.006, "overhead": 40,
                  "jitter_bias_ms": 1.6, "jitter_spike_prob": 0.05},
    "NAT64":     {"base_delay": 12, "proc_delay": 3, "loss_prob": 0.003, "overhead": 20,
                  "jitter_bias_ms": 1.2, "jitter_spike_prob": 0.02},
}

