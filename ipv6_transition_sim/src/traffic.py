
# src/traffic.py
import random
import simpy
import numpy as np
from .mechanisms import TRAFFIC_TYPES

def pareto_size(scale=800, alpha=1.4, min_size=200, max_size=20000):
    s = (np.random.pareto(alpha) + 1) * scale
    s = np.clip(s, min_size, max_size)
    return int(s)

def voip_process(env, cid, network):
    cfg = TRAFFIC_TYPES["VoIP"]
    rate = cfg["rate"]; size = cfg["size"]
    while True:
        inter = random.expovariate(rate)
        yield env.timeout(inter)
        network.send_packet({"src": cid, "type": "VoIP", "time": env.now, "size": size})

def video_process(env, cid, network):
    avg_rate = TRAFFIC_TYPES["Video"]["rate"]
    size = TRAFFIC_TYPES["Video"]["size"]
    segment_duration = random.uniform(0.5, 1.5)
    off_duration = random.uniform(1.0, 3.0)
    while True:
        on_start = env.now
        on_end = on_start + segment_duration
        while env.now < on_end:
            inter = random.expovariate(avg_rate)
            yield env.timeout(inter)
            network.send_packet({"src": cid, "type": "Video", "time": env.now, "size": size})
        yield env.timeout(off_duration)
        segment_duration = random.uniform(0.5, 1.5)
        off_duration = random.uniform(1.0, 3.0)

def web_process(env, cid, network):
    base_rate = TRAFFIC_TYPES["Web"]["rate"]
    mtu = 1500
    while True:
        inter = random.expovariate(base_rate)
        yield env.timeout(inter)
        obj_size = pareto_size()
        pkt_count = max(1, int(np.ceil(obj_size / mtu)))
        for _ in range(pkt_count):
            network.send_packet({"src": cid, "type": "Web", "time": env.now, "size": mtu})
            yield env.timeout(random.uniform(0.002, 0.01))

def iot_process(env, cid, network):
    cfg = TRAFFIC_TYPES["IoT"]
    rate = cfg["rate"]; size = cfg["size"]
    base_interval = 1.0 / rate
    while True:
        jitter = random.uniform(-0.2, 0.2) * base_interval
        yield env.timeout(max(0.1, base_interval + jitter))
        network.send_packet({"src": cid, "type": "IoT", "time": env.now, "size": size})
        if random.random() < 0.05:
            for _ in range(random.randint(3, 6)):
                yield env.timeout(0.02)
                network.send_packet({"src": cid, "type": "IoT", "time": env.now, "size": size})

def start_traffic(env: simpy.Environment, network, num_customers: int):
    for cid in range(num_customers):
        env.process(voip_process(env, cid, network))
        env.process(video_process(env, cid, network))
        env.process(web_process(env, cid, network))
        env.process(iot_process(env, cid, network))
