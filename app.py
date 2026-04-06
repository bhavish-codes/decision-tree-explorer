import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.datasets import make_moons, make_blobs, make_circles
from graphviz import Digraph
import time

# ═══════════════════════════════════════════════
# PAGE CONFIG — must be the first Streamlit call
# ═══════════════════════════════════════════════
st.set_page_config(
    page_title="Decision Tree Explorer",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════
# CUSTOM CSS — premium dark theme
# ═══════════════════════════════════════════════
st.markdown("""
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Root Variables ── */
    :root {
        --bg-primary: #0a0e1a;
        --bg-card: rgba(17, 25, 40, 0.75);
        --bg-card-hover: rgba(17, 25, 40, 0.9);
        --border-glass: rgba(255, 255, 255, 0.08);
        --accent-1: #6366f1;
        --accent-2: #8b5cf6;
        --accent-3: #a78bfa;
        --accent-gradient: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --success: #34d399;
        --warning: #fbbf24;
        --danger: #f87171;
    }

    /* ── Global ── */
    .stApp {
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Main area ── */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%) !important;
        border-right: 1px solid var(--border-glass);
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] label {
        color: var(--text-secondary) !important;
    }

    /* ── Tab styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: var(--bg-card);
        border-radius: 16px;
        padding: 6px;
        border: 1px solid var(--border-glass);
        backdrop-filter: blur(12px);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        padding: 10px 20px;
        font-weight: 600;
        font-size: 0.85rem;
        color: var(--text-secondary);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .stTabs [aria-selected="true"] {
        background: var(--accent-gradient) !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }

    /* ── Glass card ── */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border-glass);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        margin-bottom: 16px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.15);
    }

    /* ── Hero banner ── */
    .hero-banner {
        background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.1), rgba(167,139,250,0.05));
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 20px;
        padding: 32px 40px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #c7d2fe, #a78bfa, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: var(--text-secondary);
        font-weight: 400;
        line-height: 1.6;
    }

    /* ── Metric cards ── */
    .metric-row {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 16px;
        margin: 20px 0;
    }
    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border-glass);
        border-radius: 14px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: var(--accent-1);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.15);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        background: var(--accent-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.8rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
        font-weight: 600;
    }

    /* ── Info pill ── */
    .info-pill {
        display: inline-block;
        background: rgba(99,102,241,0.12);
        border: 1px solid rgba(99,102,241,0.25);
        border-radius: 999px;
        padding: 6px 16px;
        font-size: 0.8rem;
        color: var(--accent-3);
        font-weight: 500;
        margin: 4px 4px 4px 0;
    }

    /* ── Section heading ── */
    .section-head {
        font-size: 1.3rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* ── Explanation block ── */
    .explain-block {
        background: rgba(52, 211, 153, 0.06);
        border-left: 3px solid var(--success);
        border-radius: 0 12px 12px 0;
        padding: 16px 20px;
        margin: 12px 0;
        font-size: 0.88rem;
        color: var(--text-secondary);
        line-height: 1.7;
    }

    /* ── Decision path ── */
    .decision-path {
        background: var(--bg-card);
        border: 1px solid var(--border-glass);
        border-radius: 14px;
        padding: 20px;
        font-family: 'JetBrains Mono', monospace;
    }
    .path-step {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 0;
        border-bottom: 1px solid rgba(255,255,255,0.04);
        font-size: 0.9rem;
    }
    .path-step:last-child {
        border-bottom: none;
    }
    .path-arrow {
        color: var(--accent-2);
        font-size: 1.1rem;
    }
    .path-node {
        color: var(--text-primary);
    }
    .path-result {
        background: var(--accent-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 1rem;
    }

    /* ── Sidebar brand ── */
    .sidebar-brand {
        text-align: center;
        padding: 16px 0 24px 0;
        border-bottom: 1px solid var(--border-glass);
        margin-bottom: 20px;
    }
    .sidebar-brand .logo {
        font-size: 2.4rem;
        margin-bottom: 4px;
    }
    .sidebar-brand .name {
        font-size: 1.1rem;
        font-weight: 700;
        background: var(--accent-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sidebar-brand .tag {
        font-size: 0.72rem;
        color: var(--text-muted);
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    /* ── Hide Streamlit defaults ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(16px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .animate-in {
        animation: fadeInUp 0.5s ease-out forwards;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# DATA GENERATION
# ═══════════════════════════════════════════════
@st.cache_data
def generate_data(dataset, noise, n_samples):
    if dataset == "Moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    elif dataset == "Circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
    else:
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=noise * 5 + 0.5, random_state=42)
    return X, y


# ═══════════════════════════════════════════════
# IMPURITY FUNCTIONS
# ═══════════════════════════════════════════════
def gini(y):
    if len(y) == 0:
        return 0
    probs = np.bincount(y, minlength=2) / len(y)
    return 1 - np.sum(probs ** 2)

def entropy(y):
    if len(y) == 0:
        return 0
    probs = np.bincount(y, minlength=2) / len(y)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


# ═══════════════════════════════════════════════
# BEST SPLIT
# ═══════════════════════════════════════════════
def best_split(X, y, criterion="gini"):
    best_feature, best_thresh, best_gain = None, None, -1
    impurity_func = gini if criterion == "gini" else entropy
    parent_impurity = impurity_func(y)

    for feature in range(X.shape[1]):
        thresholds = np.unique(X[:, feature])
        for t in thresholds:
            left = y[X[:, feature] <= t]
            right = y[X[:, feature] > t]
            if len(left) == 0 or len(right) == 0:
                continue

            child_impurity = (
                len(left) / len(y) * impurity_func(left) +
                len(right) / len(y) * impurity_func(right)
            )
            gain = parent_impurity - child_impurity
            if gain > best_gain:
                best_feature, best_thresh, best_gain = feature, t, gain

    return best_feature, best_thresh, best_gain


# ═══════════════════════════════════════════════
# TREE NODE
# ═══════════════════════════════════════════════
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None,
                 value=None, depth=0, n_samples=0, impurity=0.0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.depth = depth
        self.n_samples = n_samples
        self.impurity = impurity


# ═══════════════════════════════════════════════
# BUILD TREE
# ═══════════════════════════════════════════════
def build_tree(X, y, depth, max_depth, criterion):
    impurity_func = gini if criterion == "gini" else entropy
    current_impurity = impurity_func(y)

    if depth >= max_depth or len(set(y)) == 1:
        return Node(value=int(np.bincount(y).argmax()), depth=depth,
                    n_samples=len(y), impurity=current_impurity)

    feature, thresh, gain = best_split(X, y, criterion)
    if feature is None:
        return Node(value=int(np.bincount(y).argmax()), depth=depth,
                    n_samples=len(y), impurity=current_impurity)

    left_idx = X[:, feature] <= thresh
    right_idx = X[:, feature] > thresh

    left = build_tree(X[left_idx], y[left_idx], depth + 1, max_depth, criterion)
    right = build_tree(X[right_idx], y[right_idx], depth + 1, max_depth, criterion)

    return Node(feature, thresh, left, right, depth=depth,
                n_samples=len(y), impurity=current_impurity)


# ═══════════════════════════════════════════════
# COUNT NODES
# ═══════════════════════════════════════════════
def count_nodes(node):
    if node is None:
        return 0, 0
    if node.value is not None:
        return 0, 1
    internal, leaves = 1, 0
    li, ll = count_nodes(node.left)
    ri, rl = count_nodes(node.right)
    return internal + li + ri, leaves + ll + rl


def tree_depth(node):
    if node is None or node.value is not None:
        return 0
    return 1 + max(tree_depth(node.left), tree_depth(node.right))


# ═══════════════════════════════════════════════
# PREDICTION + ACCURACY
# ═══════════════════════════════════════════════
def predict_single(node, x):
    if node.value is not None:
        return node.value
    if x[node.feature] <= node.threshold:
        return predict_single(node.left, x)
    return predict_single(node.right, x)


def accuracy(tree, X, y):
    preds = np.array([predict_single(tree, x) for x in X])
    return np.mean(preds == y)


def predict_path_steps(node, x):
    """Return a list of (description, direction) tuples."""
    steps = []
    while node.value is None:
        feat = f"X{node.feature + 1}"
        t = round(node.threshold, 3)
        if x[node.feature] <= node.threshold:
            steps.append((f"{feat} = {round(x[node.feature], 3)}  ≤  {t}", "left"))
            node = node.left
        else:
            steps.append((f"{feat} = {round(x[node.feature], 3)}  >  {t}", "right"))
            node = node.right
    steps.append((f"Predicted Class: {node.value}", "result"))
    return steps


# ═══════════════════════════════════════════════
# PLOT HELPERS
# ═══════════════════════════════════════════════
PALETTE = {
    0: "#6366f1",  # indigo
    1: "#f472b6",  # pink
}
BG_COLOR = "#0f172a"
GRID_COLOR = "#1e293b"


def styled_figure(width=8, height=5):
    fig, ax = plt.subplots(figsize=(width, height), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.5, alpha=0.5)
    return fig, ax


def plot_data_styled(X, y, feature=None, threshold=None, highlight_point=None):
    fig, ax = styled_figure()
    for cls in np.unique(y):
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1],
                   c=PALETTE.get(cls, "#94a3b8"), s=30, alpha=0.7,
                   edgecolors="white", linewidths=0.3,
                   label=f"Class {cls}", zorder=3)

    if feature is not None and threshold is not None:
        if feature == 0:
            ax.axvline(x=threshold, color="#fbbf24", linewidth=2,
                       linestyle="--", alpha=0.85, zorder=4, label=f"Split: X1 = {round(threshold, 3)}")
        else:
            ax.axhline(y=threshold, color="#fbbf24", linewidth=2,
                       linestyle="--", alpha=0.85, zorder=4, label=f"Split: X2 = {round(threshold, 3)}")

    if highlight_point is not None:
        ax.scatter([highlight_point[0]], [highlight_point[1]],
                   c="#34d399", s=200, marker="*", edgecolors="white",
                   linewidths=1.5, zorder=5, label="Query Point")

    ax.set_xlabel("Feature X1", color="#94a3b8", fontsize=10, fontweight="bold")
    ax.set_ylabel("Feature X2", color="#94a3b8", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155",
              labelcolor="#e2e8f0", loc="upper right")
    fig.tight_layout()
    return fig


def plot_decision_boundary(X, y, tree, resolution=200):
    fig, ax = styled_figure()
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = np.array([predict_single(tree, pt) for pt in grid]).reshape(xx.shape)

    cmap_bg = mcolors.LinearSegmentedColormap.from_list(
        "custom", ["#312e81", "#831843"], N=256
    )
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_bg, levels=1)
    ax.contour(xx, yy, Z, colors=["#fbbf24"], linewidths=1.5, levels=1, alpha=0.8)

    for cls in np.unique(y):
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1],
                   c=PALETTE.get(cls, "#94a3b8"), s=30, alpha=0.8,
                   edgecolors="white", linewidths=0.3,
                   label=f"Class {cls}", zorder=3)

    ax.set_xlabel("Feature X1", color="#94a3b8", fontsize=10, fontweight="bold")
    ax.set_ylabel("Feature X2", color="#94a3b8", fontsize=10, fontweight="bold")
    ax.set_title("Decision Boundary", color="#e2e8f0", fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155",
              labelcolor="#e2e8f0", loc="upper right")
    fig.tight_layout()
    return fig


def plot_feature_importance(X, y, criterion):
    """Bar chart of info gain per feature."""
    impurity_func = gini if criterion == "gini" else entropy
    gains = []
    for f in range(X.shape[1]):
        _, _, g = best_split(X[:, f:f+1], y, criterion)
        gains.append(g if g > 0 else 0)

    fig, ax = styled_figure(width=6, height=3.5)
    bars = ax.bar(
        [f"X{i+1}" for i in range(len(gains))],
        gains,
        color=["#6366f1", "#8b5cf6"],
        edgecolor="white",
        linewidth=0.5,
        width=0.5,
        zorder=3,
    )
    for bar, val in zip(bars, gains):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", color="#e2e8f0",
                fontsize=10, fontweight="bold")
    ax.set_ylabel("Information Gain", color="#94a3b8", fontsize=10)
    ax.set_title("Feature Importance", color="#e2e8f0", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════
# TREE VISUALIZATION (Graphviz)
# ═══════════════════════════════════════════════
def visualize_tree(node, graph=None, parent=None, edge_label=""):
    if graph is None:
        graph = Digraph()
        graph.attr(bgcolor="transparent")
        graph.attr("node",
                   shape="box",
                   style="filled,rounded",
                   fontname="Inter",
                   fontsize="10",
                   margin="0.15,0.08")
        graph.attr("edge",
                   fontname="Inter",
                   fontsize="9",
                   color="#475569",
                   fontcolor="#94a3b8")

    node_id = str(id(node))

    if node.value is not None:
        color = "#6366f1" if node.value == 0 else "#db2777"
        graph.node(node_id,
                   label=f"Class {node.value}\nn={node.n_samples}",
                   fillcolor=color,
                   fontcolor="white",
                   penwidth="0")
    else:
        graph.node(node_id,
                   label=f"X{node.feature+1} ≤ {round(node.threshold, 3)}\n"
                         f"n={node.n_samples}  |  imp={round(node.impurity, 3)}",
                   fillcolor="#1e293b",
                   fontcolor="#e2e8f0",
                   penwidth="0.5",
                   color="#334155")

    if parent:
        graph.edge(parent, node_id, label=f" {edge_label} ")

    if node.left:
        visualize_tree(node.left, graph, node_id, "True")
    if node.right:
        visualize_tree(node.right, graph, node_id, "False")

    return graph


# ═══════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="logo">🌲</div>
        <div class="name">Decision Tree Explorer</div>
        <div class="tag">Interactive ML Visualizer</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 📊 Dataset")
    dataset = st.selectbox("Shape", ["Moons", "Circles", "Blobs"],
                           help="Choose the underlying data distribution")
    n_samples = st.slider("Samples", 100, 500, 200, step=50,
                          help="Number of data points to generate")
    noise = st.slider("Noise Level", 0.0, 0.5, 0.2, step=0.05,
                      help="Amount of random noise added to data")

    st.markdown("---")
    st.markdown("#### 🧠 Model")
    max_depth = st.slider("Max Depth", 1, 8, 3,
                          help="Maximum depth of the decision tree")
    criterion = st.selectbox("Split Criterion", ["gini", "entropy"],
                             help="Impurity measure used to evaluate splits")

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; padding:12px 0;">
        <span style="font-size:0.72rem; color:#64748b; letter-spacing:1px;">
            BUILT WITH STREAMLIT & SCIKIT-LEARN
        </span>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# GENERATE DATA + BUILD TREE
# ═══════════════════════════════════════════════
X, y = generate_data(dataset, noise, n_samples)
tree = build_tree(X, y, 0, max_depth, criterion)
internal_nodes, leaf_nodes = count_nodes(tree)
actual_depth = tree_depth(tree)
train_acc = accuracy(tree, X, y)


# ═══════════════════════════════════════════════
# HERO BANNER
# ═══════════════════════════════════════════════
st.markdown("""
<div class="hero-banner animate-in">
    <div class="hero-title">Decision Tree Explorer</div>
    <div class="hero-subtitle">
        Interactively build, visualize, and understand decision trees.
        Adjust the controls in the sidebar to watch the tree adapt in real-time.
    </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# METRICS ROW
# ═══════════════════════════════════════════════
st.markdown(f"""
<div class="metric-row animate-in">
    <div class="metric-card">
        <div class="metric-value">{train_acc*100:.1f}%</div>
        <div class="metric-label">Training Accuracy</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{actual_depth}</div>
        <div class="metric-label">Tree Depth</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{internal_nodes}</div>
        <div class="metric-label">Decision Nodes</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{leaf_nodes}</div>
        <div class="metric-label">Leaf Nodes</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{n_samples}</div>
        <div class="metric-label">Samples</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈  Data & Splits",
    "📊  Impurity Analysis",
    "🌳  Tree Structure",
    "🗺️  Decision Boundary",
    "🔍  Predict & Trace",
])


# ─── TAB 1: DATA & SPLITS ────────────────────
with tab1:
    st.markdown('<div class="section-head">📈 Dataset & Best Split</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explain-block">
        The decision tree finds the <strong>best feature</strong> and <strong>threshold</strong>
        that maximizes the information gain at each step. The yellow dashed line shows the
        first split chosen by the algorithm.
    </div>
    """, unsafe_allow_html=True)

    f, t, g = best_split(X, y, criterion)

    col1, col2 = st.columns([3, 1])
    with col1:
        fig = plot_data_styled(X, y, f, t)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:
        st.markdown(f"""
        <div class="glass-card" style="margin-top: 8px;">
            <div class="metric-label" style="margin-bottom:8px;">BEST SPLIT</div>
            <div style="margin-bottom:12px;">
                <span class="info-pill">Feature: X{f+1 if f is not None else '?'}</span>
            </div>
            <div style="margin-bottom:12px;">
                <span class="info-pill">Threshold: {round(t, 4) if t is not None else 'N/A'}</span>
            </div>
            <div>
                <span class="info-pill">Gain: {round(g, 4) if g is not None else 'N/A'}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="glass-card">
            <div class="metric-label" style="margin-bottom:8px;">DATASET INFO</div>
            <div style="margin-bottom:6px;">
                <span class="info-pill">Shape: {dataset}</span>
            </div>
            <div style="margin-bottom:6px;">
                <span class="info-pill">Noise: {noise}</span>
            </div>
            <div>
                <span class="info-pill">Criterion: {criterion}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─── TAB 2: IMPURITY ANALYSIS ────────────────
with tab2:
    st.markdown('<div class="section-head">📊 Impurity Measures</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explain-block">
        <strong>Gini Impurity</strong> measures the probability of misclassifying a randomly
        chosen sample. <strong>Entropy</strong> measures the disorder/uncertainty in the data.
        Both reach <strong>0</strong> for a perfectly pure node and their <strong>maximum</strong>
        at a 50/50 split.
    </div>
    """, unsafe_allow_html=True)

    g_val = gini(y)
    e_val = entropy(y)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center;">
            <div class="metric-value">{g_val:.4f}</div>
            <div class="metric-label">Gini Impurity (Root)</div>
            <div style="margin-top:12px; font-size:0.8rem; color:#94a3b8;">
                Max possible = 0.5 for binary classification
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center;">
            <div class="metric-value">{e_val:.4f}</div>
            <div class="metric-label">Entropy (Root)</div>
            <div style="margin-top:12px; font-size:0.8rem; color:#94a3b8;">
                Max possible = 1.0 for binary classification
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Impurity curve
    st.markdown("---")
    st.markdown('<div class="section-head">📉 Impurity vs. Class Proportion</div>', unsafe_allow_html=True)

    p_range = np.linspace(0.001, 0.999, 200)
    gini_vals = 1 - p_range**2 - (1 - p_range)**2
    entropy_vals = -(p_range * np.log2(p_range) + (1 - p_range) * np.log2(1 - p_range))
    misclass_vals = 1 - np.maximum(p_range, 1 - p_range)

    fig, ax = styled_figure(width=8, height=4)
    ax.plot(p_range, gini_vals, color="#6366f1", linewidth=2.5, label="Gini", zorder=3)
    ax.plot(p_range, entropy_vals, color="#f472b6", linewidth=2.5, label="Entropy", zorder=3)
    ax.plot(p_range, misclass_vals, color="#fbbf24", linewidth=2, linestyle="--",
            label="Misclass. Rate", zorder=3, alpha=0.7)
    ax.set_xlabel("Proportion of Class 1 (p)", color="#94a3b8", fontsize=10)
    ax.set_ylabel("Impurity", color="#94a3b8", fontsize=10)
    ax.set_title("Impurity Measures Comparison", color="#e2e8f0", fontsize=13,
                 fontweight="bold", pad=12)
    ax.legend(fontsize=9, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class="glass-card">
            <div class="metric-label" style="margin-bottom:8px;">FEATURE IMPORTANCE</div>
        </div>
        """, unsafe_allow_html=True)
        fig_imp = plot_feature_importance(X, y, criterion)
        st.pyplot(fig_imp, use_container_width=True)
        plt.close(fig_imp)


# ─── TAB 3: TREE STRUCTURE ──────────────────
with tab3:
    st.markdown('<div class="section-head">🌳 Full Tree Visualization</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explain-block">
        Each <strong>internal node</strong> shows the split condition, sample count, and impurity.
        <strong>Leaf nodes</strong> show the predicted class. Purple = Class 0, Pink = Class 1.
    </div>
    """, unsafe_allow_html=True)

    graph = visualize_tree(tree)
    st.graphviz_chart(graph, use_container_width=True)

    with st.expander("🔢 Tree Statistics", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Depth", actual_depth)
        c2.metric("Decision Nodes", internal_nodes)
        c3.metric("Leaf Nodes", leaf_nodes)
        c4.metric("Total Nodes", internal_nodes + leaf_nodes)


# ─── TAB 4: DECISION BOUNDARY ────────────────
with tab4:
    st.markdown('<div class="section-head">🗺️ Decision Boundary</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explain-block">
        The shaded regions show how the tree partitions the feature space.
        The yellow contour marks the decision boundary. Increase <strong>max depth</strong>
        to see how the boundary becomes more complex (and potentially overfits).
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Rendering decision boundary..."):
        fig_db = plot_decision_boundary(X, y, tree)
        st.pyplot(fig_db, use_container_width=True)
        plt.close(fig_db)

    # Depth comparison
    st.markdown("---")
    st.markdown('<div class="section-head">📐 Depth Comparison</div>', unsafe_allow_html=True)
    depth_cols = st.columns(3)
    for i, d in enumerate([1, 3, 6]):
        with depth_cols[i]:
            t_temp = build_tree(X, y, 0, d, criterion)
            a = accuracy(t_temp, X, y)
            st.markdown(f"**Depth = {d}** — Accuracy: `{a*100:.1f}%`")
            fig_temp = plot_decision_boundary(X, y, t_temp, resolution=100)
            st.pyplot(fig_temp, use_container_width=True)
            plt.close(fig_temp)


# ─── TAB 5: PREDICT & TRACE ──────────────────
with tab5:
    st.markdown('<div class="section-head">🔍 Interactive Prediction</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explain-block">
        Move the sliders to place a query point on the feature space. The tree will
        trace the decision path from root to leaf, showing every condition evaluated.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        x1 = st.slider("Feature X1", float(X[:, 0].min()), float(X[:, 0].max()),
                        float(np.mean(X[:, 0])), step=0.01, key="pred_x1")
    with col2:
        x2 = st.slider("Feature X2", float(X[:, 1].min()), float(X[:, 1].max()),
                        float(np.mean(X[:, 1])), step=0.01, key="pred_x2")

    query = [x1, x2]
    steps = predict_path_steps(tree, query)
    predicted_class = steps[-1][0].split(": ")[-1]

    col_viz, col_path = st.columns([3, 2])

    with col_viz:
        fig_pred = plot_data_styled(X, y, highlight_point=query)
        st.pyplot(fig_pred, use_container_width=True)
        plt.close(fig_pred)

    with col_path:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center; margin-bottom:16px;">
            <div class="metric-label">PREDICTION</div>
            <div class="metric-value" style="font-size:2.5rem;">Class {predicted_class}</div>
        </div>
        """, unsafe_allow_html=True)

        path_html = '<div class="decision-path">'
        for i, (desc, direction) in enumerate(steps):
            if direction == "result":
                path_html += f'<div class="path-step"><span class="path-arrow">🎯</span><span class="path-result">{desc}</span></div>'
            else:
                icon = "⬅️" if direction == "left" else "➡️"
                path_html += f'<div class="path-step"><span class="path-arrow">{icon}</span><span class="path-node">{desc}</span></div>'
        path_html += '</div>'
        st.markdown(path_html, unsafe_allow_html=True)