"""
Task 5: Multi-Asset Connectivity Analysis
Build asset hierarchy/dependency graph, analyze connectivity, simulate failure propagation,
and run data quality checks (orphans, duplicates, invalid mappings).
"""
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = "data/raw"
OUT_FIG = "outputs/figures"

print("="*70)
print("TASK 5: MULTI-ASSET CONNECTIVITY ANALYSIS")
print("="*70)

assets = pd.read_csv(f"{RAW}/asset_metadata.csv")
conn = pd.read_csv(f"{RAW}/asset_connectivity.csv")

# ---------------------------------------------------------------------
# Build directed graph: nodes = assets, edges = connections (+ parent/child from metadata)
# ---------------------------------------------------------------------
G = nx.DiGraph()
for _, a in assets.iterrows():
    G.add_node(a.asset_id, asset_type=a.asset_type, site_id=a.site_id, building_id=a.building_id,
               asset_name=a.asset_name)

# parent-child edges from asset_metadata (hierarchy)
for _, a in assets.iterrows():
    if pd.notna(a.parent_asset_id):
        G.add_edge(a.parent_asset_id, a.asset_id, connection_type="Hierarchy")

# explicit connectivity edges
for _, c in conn.iterrows():
    if c.source_asset_id in G.nodes and c.target_asset_id in G.nodes:
        G.add_edge(c.source_asset_id, c.target_asset_id, connection_type=c.connection_type,
                    strength=c.relationship_strength)

print(f"\nGraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ---------------------------------------------------------------------
# Data quality checks
# ---------------------------------------------------------------------
print("\n--- Data Quality Assessment ---")

# 1. Duplicate connections
dupes = conn[conn.duplicated(subset=["source_asset_id","target_asset_id","connection_type"], keep=False)]
print(f"Duplicate connections found: {len(dupes)}")
if len(dupes):
    print(dupes[["source_asset_id","target_asset_id","connection_type"]].drop_duplicates())

# 2. Orphan assets (no parent, no incoming/outgoing edges)
orphans = [n for n in G.nodes if G.in_degree(n) == 0 and G.out_degree(n) == 0]
print(f"\nOrphan assets (fully isolated): {len(orphans)} -> {orphans}")

# 3. Invalid parent-child mappings (parent_asset_id referencing non-existent asset)
valid_ids = set(assets.asset_id)
invalid_parents = assets[assets.parent_asset_id.notna() & ~assets.parent_asset_id.isin(valid_ids)]
print(f"\nInvalid parent references: {len(invalid_parents)}")

# 4. Missing relationships: mechanical assets (Chiller/Pump) with zero downstream connections
mechanical = assets[assets.asset_type.isin(["Chiller","Pump"])]
missing_rel = [a for a in mechanical.asset_id if G.out_degree(a) == 0]
print(f"Mechanical assets with no downstream connections: {len(missing_rel)} -> {missing_rel}")

# ---------------------------------------------------------------------
# Connectivity analysis
# ---------------------------------------------------------------------
print("\n--- Connectivity Analysis ---")
isolated = [n for n in G.nodes if G.degree(n) == 0]
print(f"Isolated assets (no connections at all): {isolated}")

# example query: all assets connected to a chiller
example_chiller = assets[assets.asset_type == "Chiller"].asset_id.iloc[0]
downstream = list(nx.descendants(G, example_chiller))
print(f"\nExample query - assets connected to {example_chiller}: {downstream}")

# example query: assets under a site
example_site = assets.site_id.iloc[0]
site_assets = assets[assets.site_id == example_site].asset_id.tolist()
print(f"\nExample query - all assets under {example_site}: {len(site_assets)} assets")

# ---------------------------------------------------------------------
# Failure impact / propagation analysis
# ---------------------------------------------------------------------
print("\n--- Failure Impact Analysis ---")

def failure_impact(asset_id):
    impacted = list(nx.descendants(G, asset_id))
    return impacted

for asset_type in ["Chiller", "Pump"]:
    example = assets[assets.asset_type == asset_type].asset_id.iloc[0]
    impacted = failure_impact(example)
    impacted_types = assets[assets.asset_id.isin(impacted)].asset_type.value_counts().to_dict()
    print(f"\nIf {example} ({asset_type}) fails:")
    print(f"  Downstream assets impacted: {len(impacted)}")
    print(f"  Breakdown by type: {impacted_types}")
    print(f"  Recommendation: {'Immediate failover / redundant unit required - climate control for whole building affected' if asset_type=='Chiller' else 'Check redundant pump availability - flow monitoring and energy metering affected'}")

# ---------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------
# Hierarchy for one site
site_nodes = [n for n, d in G.nodes(data=True) if d.get("site_id") == example_site]
subG = G.subgraph(site_nodes)

fig, ax = plt.subplots(figsize=(13, 9))
pos = nx.spring_layout(subG, seed=42, k=0.9)
type_colors = {"Chiller":"#e74c3c","Pump":"#3498db","AHU":"#2ecc71","EnergyMeter":"#f39c12",
               "FlowSensor":"#9b59b6","EnvSensor":"#95a5a6"}
node_colors = [type_colors.get(subG.nodes[n]["asset_type"], "gray") for n in subG.nodes]
nx.draw_networkx_nodes(subG, pos, node_color=node_colors, node_size=900, ax=ax, alpha=0.9)
nx.draw_networkx_edges(subG, pos, ax=ax, arrows=True, arrowsize=15, edge_color="gray")
nx.draw_networkx_labels(subG, pos, {n: subG.nodes[n]["asset_name"] for n in subG.nodes},
                         font_size=7, ax=ax)
ax.set_title(f"Asset Dependency Graph - {example_site}")
ax.axis("off")
handles = [plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=c, markersize=10, label=t)
           for t, c in type_colors.items()]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1,1))
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/14_asset_connectivity_graph.png", dpi=110, bbox_inches="tight")
plt.close()

# Failure propagation highlight
example_chiller_site = assets[assets.asset_id == example_chiller].site_id.iloc[0]
site_nodes2 = [n for n, d in G.nodes(data=True) if d.get("site_id") == example_chiller_site]
subG2 = G.subgraph(site_nodes2)
impacted_set = set(failure_impact(example_chiller))

fig, ax = plt.subplots(figsize=(13, 9))
pos2 = nx.spring_layout(subG2, seed=42, k=0.9)
colors2 = ["#e74c3c" if n == example_chiller else ("#ff9999" if n in impacted_set else "#bdc3c7")
           for n in subG2.nodes]
nx.draw_networkx_nodes(subG2, pos2, node_color=colors2, node_size=900, ax=ax)
nx.draw_networkx_edges(subG2, pos2, ax=ax, arrows=True, arrowsize=15, edge_color="gray")
nx.draw_networkx_labels(subG2, pos2, {n: subG2.nodes[n]["asset_name"] for n in subG2.nodes}, font_size=7, ax=ax)
ax.set_title(f"Failure Propagation: if {example_chiller} fails (red=source, pink=impacted, gray=unaffected)")
ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/15_failure_propagation.png", dpi=110, bbox_inches="tight")
plt.close()

print("\nFigures saved to outputs/figures/")
