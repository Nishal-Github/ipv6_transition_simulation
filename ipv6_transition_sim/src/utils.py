# src/utils.py
import os
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def draw_topology_with_traffic(G, pos, traffic_flows, mechanism):
    ensure_dir("topology")
    plt.figure(figsize=(10, 6))
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=1800,
            font_size=9, font_weight='bold', arrows=True, arrowstyle='-|>', arrowsize=20)
    traffic_colors = {"VoIP": "red", "Video": "blue", "Web": "green", "IoT": "orange"}
    for t_type, edges in traffic_flows.items():
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=2.5,
                               edge_color=traffic_colors.get(t_type, "black"), alpha=0.7, label=t_type)
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        plt.legend(by_label.values(), by_label.keys(), title="Traffic Type", loc='upper right')
    plt.title(f"Topology with Active Traffic – {mechanism}", fontsize=12)
    save_path = f"topology/{mechanism}_topology.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"✅ Saved topology with traffic to {save_path}")

def plot_results(csv_file, output_dir="plots"):
    ensure_dir(output_dir)
    df = pd.read_csv(csv_file)
    metrics = ["Packets Sent", "Packets Lost", "Avg Latency (ms)", "Packet Loss (%)"]
    for metric in metrics:
        plt.figure(figsize=(8, 5))
        for traffic_type in df["Traffic"].unique():
            subset = df[df["Traffic"] == traffic_type]
            plt.bar(subset["Mechanism"], subset[metric], label=traffic_type)
        plt.title(metric); plt.ylabel(metric); plt.xlabel("Transition Mechanism")
        plt.legend(title="Traffic Type")
        save_path = f"{output_dir}/{metric.replace(' ', '_')}.png"
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"📊 Saved {metric} plot to {save_path}")
