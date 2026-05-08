#!/usr/bin/env python3
"""
Analytical communication cost model for distributed MAS experiments.

Computes communication time from message size, bandwidth, and latency
without requiring actual network measurement.

Profiles based on real hardware specifications:
  - local/NVLink: 200 GB/s, 0.5us one-way (intra-node baseline)
  - 10GbE: 1.25 GB/s, 40us one-way (typical Ethernet cluster)
  - IB EDR 100G: 12.5 GB/s, 2us one-way (InfiniBand cluster)
  - IB HDR 200G: 25 GB/s, 1us one-way (modern InfiniBand)
"""

PROFILES = {
    "local": {
        "bandwidth_bps": 200e9,    # NVLink 4.0: ~200 GB/s
        "latency_s": 0.5e-6,       # NVLink: ~0.5us one-way
        "desc": "NVLink (intra-node)",
    },
    "10gbe": {
        "bandwidth_bps": 1.25e9,   # 10 Gbps = 1.25 GB/s
        "latency_s": 40e-6,        # ~40us one-way (80us RTT)
        "desc": "10GbE Ethernet",
    },
    "ib100g": {
        "bandwidth_bps": 12.5e9,   # 100 Gbps = 12.5 GB/s
        "latency_s": 2e-6,         # ~2us one-way (4us RTT)
        "desc": "InfiniBand EDR 100Gbps",
    },
    "ib200g": {
        "bandwidth_bps": 25e9,     # 200 Gbps = 25 GB/s
        "latency_s": 1e-6,         # ~1us one-way (2us RTT)
        "desc": "InfiniBand HDR 200Gbps",
    },
}


def comm_cost(msg_size_bytes, profile, n_hops=1):
    """
    Compute communication time analytically.

    Args:
        msg_size_bytes: Size of message in bytes
        profile: Network profile name (local, 10gbe, ib100g, ib200g)
        n_hops: Number of network hops (1 for direct, 2 for through switch)

    Returns:
        Communication time in seconds
    """
    p = PROFILES[profile]
    return n_hops * (msg_size_bytes / p["bandwidth_bps"] + p["latency_s"])


def comm_cost_r2_exchange(n_agents_per_node, n_tasks, avg_output_bytes,
                          profile, n_nodes, n_hops=1):
    """
    Compute total communication cost for R2 output exchange phase.

    In the coordinator pattern:
    - Each worker sends its R2 outputs to coordinator (n_nodes-1 messages)
    - Coordinator sends neighbor outputs back to each worker (n_nodes-1 messages)
    - Total messages = 2 * (n_nodes - 1)

    Args:
        n_agents_per_node: Number of agents on each node
        n_tasks: Number of tasks
        avg_output_bytes: Average R2 output size per agent per task
        profile: Network profile name
        n_nodes: Total number of nodes
        n_hops: Number of network hops

    Returns:
        Total communication time in seconds for the R2 exchange
    """
    if n_nodes <= 1:
        return 0.0

    # Size of one node's R2 outputs: agents × tasks × avg_output
    msg_size = n_agents_per_node * n_tasks * avg_output_bytes

    # Coordinator pattern: 2 * (n_nodes - 1) messages
    # But they can overlap: send and receive happen concurrently
    # Conservative: serialize all messages
    total_messages = 2 * (n_nodes - 1)
    return total_messages * comm_cost(msg_size, profile, n_hops)


def comm_decomposition(compute_time_s, wall_time_s, comm_time_s):
    """
    Decompose wall time into compute, sync, and communication.

    sync_time = wall_time - compute_time - comm_time
    (sync = time waiting for other nodes to finish their computation)
    """
    sync_time_s = max(0, wall_time_s - compute_time_s - comm_time_s)
    return {
        "compute_s": compute_time_s,
        "sync_s": sync_time_s,
        "comm_s": comm_time_s,
        "wall_s": wall_time_s,
        "compute_frac": compute_time_s / wall_time_s if wall_time_s > 0 else 0,
        "sync_frac": sync_time_s / wall_time_s if wall_time_s > 0 else 0,
        "comm_frac": comm_time_s / wall_time_s if wall_time_s > 0 else 0,
    }


if __name__ == "__main__":
    # Demo: compare communication costs across profiles
    print("Communication Cost Model Demo")
    print("=" * 60)

    # Typical R2 exchange: 2 agents/node × 100 tasks × 300 bytes/output
    msg_size = 2 * 100 * 300  # 60,000 bytes = 60 KB

    print(f"\nMessage size: {msg_size:,} bytes ({msg_size/1024:.1f} KB)")
    print(f"\n{'Profile':<12} {'Latency':<12} {'Bandwidth':<15} {'Comm Time':<15}")
    print("-" * 54)

    for name, p in PROFILES.items():
        cost = comm_cost(msg_size, name)
        print(f"{name:<12} {p['latency_s']*1e6:.1f}us{'':<7} "
              f"{p['bandwidth_bps']/1e9:.1f} GB/s{'':<7} "
              f"{cost*1e6:.1f} us")

    # Scaling: comm cost for R2 exchange at different node counts
    print(f"\n\nR2 Exchange Cost (2 agents/node, 100 tasks, 300B/output)")
    print(f"{'Nodes':<8} {'local':<12} {'10gbe':<12} {'ib100g':<12} {'ib200g':<12}")
    print("-" * 56)

    for n_nodes in [1, 2, 4, 8]:
        row = f"{n_nodes:<8}"
        for profile in ["local", "10gbe", "ib100g", "ib200g"]:
            cost = comm_cost_r2_exchange(2, 100, 300, profile, n_nodes)
            row += f" {cost*1e3:.2f}ms{'':<6}"
        print(row)
