"""Independent maximum-flow reference for auditing greedy allocations.

This is an offline service upper bound, not an online scheduling policy. It
maximizes served demand without changing the simulator's allocation rule.
"""
import networkx as nx
import numpy as np


def maximum_flow_allocation(network, demand, active):
    active = np.asarray(active, dtype=bool)
    grouped = np.bincount(network.group_index, weights=demand, minlength=len(network.group_coverage))
    graph = nx.DiGraph()
    source, sink = "source", "sink"
    graph.add_nodes_from((source, sink))
    for station in np.flatnonzero(active):
        graph.add_edge(("station", int(station)), sink, capacity=float(network.config["capacity_mbps"]))
    for group, amount in enumerate(grouped):
        if amount <= 0:
            continue
        graph.add_edge(source, ("group", group), capacity=float(amount))
        for station in np.flatnonzero(network.group_coverage[group] & active):
            graph.add_edge(("group", group), ("station", int(station)), capacity=float(amount))
    value, flow = nx.maximum_flow(graph, source, sink, flow_func=nx.algorithms.flow.edmonds_karp)
    loads = np.zeros(7)
    for station in np.flatnonzero(active):
        loads[station] = flow[("station", int(station))][sink]
    served_group = np.array([sum(flow.get(("group", group), {}).values()) for group in range(len(grouped))])
    fraction = np.divide(served_group, grouped, out=np.zeros_like(grouped), where=grouped > 0)
    return float(value), loads, demand * fraction[network.group_index]
