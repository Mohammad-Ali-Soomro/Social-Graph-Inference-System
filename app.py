"""
Streamlit Dashboard for University Social Graph Inference System.
Visualizes the social network and provides AI-powered friend recommendations.
"""

import os
import pickle
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import matplotlib.pyplot as plt
from pyvis.network import Network
import tempfile

from graph_utils import load_graph, get_graph_stats, get_centrality_measures, get_node_info, detect_communities, get_community_summary
from inference import (
    load_trained_model, 
    load_encoders, 
    recommend_friends,
    get_connection_probability
)
from train_model import prepare_node_features, networkx_to_pyg


# Page configuration
st.set_page_config(
    page_title="University Social Graph Inference",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Color mapping for societies
SOCIETY_COLORS = {
    'Debating': '#FF6B6B',    # Red
    'ACM': '#4ECDC4',          # Teal
    'Music': '#45B7D1',        # Blue
    'Sports': '#96CEB4',       # Green
    'None': '#CCCCCC'          # Gray
}

DEPARTMENT_COLORS = {
    'CS': '#FF6B6B',
    'EE': '#4ECDC4',
    'BBA': '#45B7D1',
    'Psychology': '#96CEB4'
}

# Community colors
COMMUNITY_COLORS = [
    '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFD93D',
    '#C9B1FF', '#FF9F43', '#74B9FF', '#A29BFE', '#FD79A8',
    '#55EFC4', '#FDCB6E', '#E17055', '#00CEC9', '#6C5CE7'
]


@st.cache_data
def load_training_history():
    """Load training history for visualization."""
    history_path = 'models/training_history.pkl'
    if os.path.exists(history_path):
        with open(history_path, 'rb') as f:
            return pickle.load(f)
    return None


@st.cache_data
def load_baseline_results():
    """Load baseline ML comparison results."""
    try:
        from ml_baseline import run_baseline_comparison
        return run_baseline_comparison()
    except Exception as e:
        return None


@st.cache_resource
def load_all_resources():
    """Load and cache all resources (graph, model, encoders)."""
    # Load graph
    graph = load_graph()
    
    # Convert all node IDs to Python int to avoid numpy.int64 issues
    # Create a new graph with proper int node IDs
    import networkx as nx
    G_clean = nx.Graph()
    
    for node in graph.nodes():
        node_int = int(node)
        attrs = graph.nodes[node]
        G_clean.add_node(node_int, **attrs)
    
    for edge in graph.edges():
        G_clean.add_edge(int(edge[0]), int(edge[1]))
    
    # Load model and encoders
    model, checkpoint = load_trained_model()
    encoders = load_encoders()
    
    # Prepare features and data
    node_features, _ = prepare_node_features(G_clean, fit_encoders=False, encoders=encoders)
    data = networkx_to_pyg(G_clean, node_features)
    node_mapping = data.node_mapping
    
    return G_clean, model, data, node_mapping, checkpoint


def create_pyvis_network(graph, highlight_student=None, show_only_neighbors=False, color_by='society'):
    """
    Create a Pyvis network visualization.
    
    Args:
        graph: NetworkX graph
        highlight_student: Student ID to highlight
        show_only_neighbors: If True, only show the highlighted student and neighbors
        color_by: 'society' or 'department'
        
    Returns:
        Pyvis Network object
    """
    # Create Pyvis network
    net = Network(
        height="600px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#333333"
    )
    
    # Physics settings for better visualization
    net.set_options("""
    {
        "physics": {
            "forceAtlas2Based": {
                "gravitationalConstant": -50,
                "centralGravity": 0.01,
                "springLength": 100,
                "springConstant": 0.08
            },
            "maxVelocity": 50,
            "solver": "forceAtlas2Based",
            "timestep": 0.35,
            "stabilization": {
                "enabled": true,
                "iterations": 150
            }
        },
        "nodes": {
            "font": {"size": 12}
        },
        "edges": {
            "color": {"inherit": true},
            "smooth": false
        },
        "interaction": {
            "hover": true,
            "tooltipDelay": 100
        }
    }
    """)
    
    color_map = SOCIETY_COLORS if color_by == 'society' else DEPARTMENT_COLORS
    
    # Determine which nodes to show
    if show_only_neighbors and highlight_student:
        neighbors = [int(n) for n in graph.neighbors(highlight_student)]
        nodes_to_show = set([int(highlight_student)]) | set(neighbors)
    else:
        # Sample nodes for performance (show max 150 nodes)
        all_nodes = [int(n) for n in graph.nodes()]
        if len(all_nodes) > 150:
            import random
            random.seed(42)
            nodes_to_show = set(random.sample(all_nodes, 150))
            if highlight_student:
                nodes_to_show.add(int(highlight_student))
                neighbors = [int(n) for n in graph.neighbors(highlight_student)][:20]
                nodes_to_show.update(neighbors)
        else:
            nodes_to_show = set(all_nodes)
    
    # Add nodes
    for node in nodes_to_show:
        attrs = graph.nodes[node]
        
        # Get color based on attribute
        if color_by == 'society':
            color = color_map.get(attrs.get('society', 'None'), '#CCCCCC')
        else:
            color = color_map.get(attrs.get('dept', 'Unknown'), '#CCCCCC')
        
        # Highlight selected student
        if node == highlight_student:
            size = 30
            border_width = 3
            border_color = '#FFD700'  # Gold border
        else:
            size = 15
            border_width = 1
            border_color = color
        
        # Create tooltip
        title = f"""
        <b>{attrs.get('name', 'Unknown')}</b><br>
        ID: {node}<br>
        Department: {attrs.get('dept', 'Unknown')}<br>
        Batch: {attrs.get('batch', 'Unknown')}<br>
        Society: {attrs.get('society', 'Unknown')}
        """
        
        # Ensure node ID is int for Pyvis
        node_id = int(node)
        
        net.add_node(
            node_id,
            label=str(node_id),
            title=title,
            color=color,
            size=size,
            borderWidth=border_width,
            borderWidthSelected=3
        )
    
    # Add edges (only between visible nodes)
    for edge in graph.edges():
        edge_0 = int(edge[0])
        edge_1 = int(edge[1])
        if edge_0 in nodes_to_show and edge_1 in nodes_to_show:
            # Highlight edges connected to selected student
            if highlight_student and (edge_0 == int(highlight_student) or edge_1 == int(highlight_student)):
                net.add_edge(edge_0, edge_1, color='#FFD700', width=2)
            else:
                net.add_edge(edge_0, edge_1, color='#CCCCCC', width=0.5)
    
    return net


def render_pyvis_network(net):
    """Render Pyvis network in Streamlit."""
    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.html', mode='w', encoding='utf-8') as f:
        net.save_graph(f.name)
        temp_path = f.name
    
    # Read HTML content
    with open(temp_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    
    # Clean up temp file
    os.unlink(temp_path)
    
    # Render in Streamlit
    components.html(html_content, height=620, scrolling=True)


def main():
    """Main application function."""
    
    # Title
    st.title("🎓 University Social Graph Inference")
    st.markdown("*Predict hidden relationships between students using Graph Neural Networks*")
    
    # Load resources
    with st.spinner("Loading resources..."):
        graph, model, data, node_mapping, checkpoint = load_all_resources()
    
    # ==================== SIDEBAR ====================
    st.sidebar.header("📊 Graph Statistics")
    
    # Display graph stats
    stats = get_graph_stats(graph)
    
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Total Nodes", stats['total_nodes'])
    col2.metric("Total Edges", f"{stats['total_edges']:,}")
    
    col3, col4 = st.sidebar.columns(2)
    col3.metric("Avg Degree", stats['average_degree'])
    col4.metric("Density", stats['density'])
    
    st.sidebar.markdown("---")
    
    # Model info
    st.sidebar.header("🧠 Model Info")
    st.sidebar.metric("Test AUC", f"{checkpoint['test_auc']:.4f}")
    st.sidebar.metric("Test Accuracy", f"{checkpoint['test_acc']:.2%}")
    
    st.sidebar.markdown("---")
    
    # Student selection
    st.sidebar.header("👤 Select Student")
    
    # Get all student IDs and names for the dropdown
    student_options = []
    for node in sorted(graph.nodes()):
        name = graph.nodes[node].get('name', 'Unknown')
        student_options.append(f"{node} - {name}")
    
    selected_option = st.sidebar.selectbox(
        "Choose a student:",
        student_options,
        index=0
    )
    
    # Extract student ID from selection
    selected_student_id = int(selected_option.split(" - ")[0])
    
    # Show selected student info
    student_info = get_node_info(graph, selected_student_id)
    
    st.sidebar.markdown("**Selected Student Details:**")
    st.sidebar.markdown(f"- **Name:** {student_info['name']}")
    st.sidebar.markdown(f"- **Department:** {student_info['department']}")
    st.sidebar.markdown(f"- **Batch:** {student_info['batch']}")
    st.sidebar.markdown(f"- **Society:** {student_info['society']}")
    st.sidebar.markdown(f"- **Current Friends:** {student_info['num_connections']}")
    
    # ==================== MAIN AREA ====================
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🌐 Network Visualization", 
        "🤖 AI Recommendations", 
        "📈 Analytics",
        "📊 Training Progress",
        "⚖️ ML Comparison",
        "🏘️ Communities"
    ])
    
    # ==================== TAB 1: Network Visualization ====================
    with tab1:
        st.header("Network Visualization")
        
        # Visualization options
        col1, col2, col3 = st.columns(3)
        
        with col1:
            color_by = st.selectbox(
                "Color nodes by:",
                ["society", "department"],
                format_func=lambda x: x.title()
            )
        
        with col2:
            show_neighbors_only = st.checkbox(
                "Show only selected student's network",
                value=True
            )
        
        with col3:
            st.markdown("**Legend:**")
            if color_by == 'society':
                for society, color in SOCIETY_COLORS.items():
                    st.markdown(f"<span style='color:{color}'>●</span> {society}", unsafe_allow_html=True)
            else:
                for dept, color in DEPARTMENT_COLORS.items():
                    st.markdown(f"<span style='color:{color}'>●</span> {dept}", unsafe_allow_html=True)
        
        # Create and render network
        with st.spinner("Generating network visualization..."):
            net = create_pyvis_network(
                graph, 
                highlight_student=selected_student_id,
                show_only_neighbors=show_neighbors_only,
                color_by=color_by
            )
            render_pyvis_network(net)
        
        st.info("💡 **Tip:** Hover over nodes to see student details. The selected student is highlighted with a gold border.")
    
    # ==================== TAB 2: AI Recommendations ====================
    with tab2:
        st.header("🤖 AI Friend Recommendations")
        st.markdown(f"**Recommendations for:** {student_info['name']} (ID: {selected_student_id})")
        
        # Number of recommendations slider
        top_k = st.slider("Number of recommendations:", min_value=3, max_value=15, value=5)
        
        # Get recommendations
        with st.spinner("Generating AI recommendations..."):
            recommendations = recommend_friends(
                student_id=selected_student_id,
                model=model,
                data=data,
                graph=graph,
                node_mapping=node_mapping,
                top_k=top_k
            )
        
        if recommendations:
            # Display recommendations in a nice format
            st.success(f"Found {len(recommendations)} potential friends!")
            
            # Create columns for cards
            for i, rec in enumerate(recommendations):
                with st.container():
                    col1, col2, col3 = st.columns([3, 2, 1])
                    
                    with col1:
                        st.markdown(f"### {i+1}. {rec['name']}")
                        st.markdown(f"**ID:** {rec['student_id']}")
                    
                    with col2:
                        st.markdown(f"**Department:** {rec['department']}")
                        st.markdown(f"**Batch:** {rec['batch']}")
                        st.markdown(f"**Society:** {rec['society']}")
                    
                    with col3:
                        # Similarity score with progress bar
                        st.metric("Similarity", rec['confidence'])
                        st.progress(rec['similarity_score'])
                    
                    st.markdown("---")
            
            # Also show as a table
            st.subheader("📋 Recommendations Table")
            rec_df = pd.DataFrame(recommendations)
            rec_df.index = rec_df.index + 1
            rec_df = rec_df.rename(columns={
                'student_id': 'Student ID',
                'name': 'Name',
                'department': 'Department',
                'batch': 'Batch',
                'society': 'Society',
                'similarity_score': 'Score',
                'confidence': 'Confidence'
            })
            st.dataframe(rec_df, use_container_width=True)
            
        else:
            st.warning("No recommendations found. This student may already be connected to most similar students.")
    
    # ==================== TAB 3: Analytics ====================
    with tab3:
        st.header("📈 Graph Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🏆 Top 10 Most Connected Students")
            centrality_df = get_centrality_measures(graph, top_n=10)
            centrality_df = centrality_df.rename(columns={
                'student_id': 'ID',
                'name': 'Name',
                'department': 'Dept',
                'batch': 'Batch',
                'society': 'Society',
                'degree_centrality': 'Centrality',
                'connections': 'Connections'
            })
            st.dataframe(centrality_df, use_container_width=True)
        
        with col2:
            st.subheader("📊 Distribution Charts")
            
            # Society distribution
            nodes_df = pd.read_csv('data/nodes.csv')
            
            society_counts = nodes_df['society'].value_counts()
            st.bar_chart(society_counts)
            st.caption("Students per Society")
            
            # Department distribution
            dept_counts = nodes_df['department'].value_counts()
            st.bar_chart(dept_counts)
            st.caption("Students per Department")
        
        # Connection probability checker
        st.subheader("🔗 Connection Probability Checker")
        st.markdown("Check the predicted probability of connection between any two students.")
        
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            student1 = st.selectbox("Student 1:", student_options, key="prob_student1")
            student1_id = int(student1.split(" - ")[0])
        
        with col2:
            student2 = st.selectbox("Student 2:", student_options, index=1, key="prob_student2")
            student2_id = int(student2.split(" - ")[0])
        
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            check_button = st.button("Check Probability", type="primary")
        
        if check_button:
            if student1_id == student2_id:
                st.warning("Please select two different students.")
            else:
                prob = get_connection_probability(
                    student1_id, student2_id, model, data, node_mapping
                )
                
                # Check if already connected
                is_connected = graph.has_edge(student1_id, student2_id)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Connection Probability", f"{prob:.2%}")
                    st.progress(prob)
                with col2:
                    if is_connected:
                        st.success("✅ These students are already connected!")
                    else:
                        if prob > 0.7:
                            st.info("🎯 High probability! These students should connect.")
                        elif prob > 0.5:
                            st.info("📊 Moderate probability of connection.")
                        else:
                            st.info("📉 Low probability of connection.")
    
    # ==================== TAB 4: Training Progress ====================
    with tab4:
        st.header("📊 Training Progress Visualization")
        st.markdown("*Visualize the GNN model's learning progress over training epochs*")
        
        history = load_training_history()
        
        if history:
            # Loss curve
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Training Loss")
                fig1, ax1 = plt.subplots(figsize=(8, 5))
                ax1.plot(history['epoch'], history['loss'], 'b-', linewidth=2)
                ax1.set_xlabel('Epoch', fontsize=12)
                ax1.set_ylabel('Loss (BCE)', fontsize=12)
                ax1.set_title('Training Loss Over Time', fontsize=14)
                ax1.grid(True, alpha=0.3)
                ax1.fill_between(history['epoch'], history['loss'], alpha=0.3)
                st.pyplot(fig1)
                plt.close()
            
            with col2:
                st.subheader("AUC Score Progression")
                fig2, ax2 = plt.subplots(figsize=(8, 5))
                ax2.plot(history['epoch'], history['train_auc'], 'g-', linewidth=2, label='Train AUC')
                ax2.plot(history['epoch'], history['val_auc'], 'r-', linewidth=2, label='Validation AUC')
                ax2.set_xlabel('Epoch', fontsize=12)
                ax2.set_ylabel('AUC Score', fontsize=12)
                ax2.set_title('AUC Score Over Training', fontsize=14)
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                st.pyplot(fig2)
                plt.close()
            
            # Accuracy curves
            col3, col4 = st.columns(2)
            
            with col3:
                st.subheader("Accuracy Progression")
                fig3, ax3 = plt.subplots(figsize=(8, 5))
                ax3.plot(history['epoch'], history['train_acc'], 'b-', linewidth=2, label='Train Accuracy')
                ax3.plot(history['epoch'], history['val_acc'], 'orange', linewidth=2, label='Validation Accuracy')
                ax3.set_xlabel('Epoch', fontsize=12)
                ax3.set_ylabel('Accuracy', fontsize=12)
                ax3.set_title('Accuracy Over Training', fontsize=14)
                ax3.legend()
                ax3.grid(True, alpha=0.3)
                st.pyplot(fig3)
                plt.close()
            
            with col4:
                st.subheader("Training Summary")
                
                # Final metrics
                final_epoch = history['epoch'][-1]
                final_loss = history['loss'][-1]
                final_train_auc = history['train_auc'][-1]
                final_val_auc = history['val_auc'][-1]
                best_val_auc = max(history['val_auc'])
                best_epoch = history['epoch'][history['val_auc'].index(best_val_auc)]
                
                st.metric("Total Epochs", final_epoch)
                st.metric("Final Loss", f"{final_loss:.4f}")
                st.metric("Best Validation AUC", f"{best_val_auc:.4f}", delta=f"@ Epoch {best_epoch}")
                st.metric("Final Train vs Val Gap", f"{(final_train_auc - final_val_auc):.4f}")
                
                if final_train_auc - final_val_auc > 0.1:
                    st.warning("⚠️ Possible overfitting detected (train >> val)")
                else:
                    st.success("✅ Model shows good generalization!")
        else:
            st.warning("⚠️ Training history not found. Please retrain the model to see training progress.")
            st.info("Run `python train_model.py` to train the model and generate training history.")
    
    # ==================== TAB 5: ML Comparison ====================
    with tab5:
        st.header("⚖️ ML Baseline Comparison")
        st.markdown("*Compare GraphSAGE GNN with traditional ML models for link prediction*")
        
        with st.spinner("Running baseline comparison (this may take a moment)..."):
            baseline_results = load_baseline_results()
        
        if baseline_results:
            results_df = baseline_results['results']
            
            # Add GNN results from checkpoint
            gnn_row = pd.DataFrame([{
                'Model': 'GraphSAGE (GNN)',
                'AUC': round(checkpoint['test_auc'], 4),
                'Accuracy': round(checkpoint['test_acc'], 4),
                'True Negatives': '-',
                'False Positives': '-',
                'False Negatives': '-',
                'True Positives': '-'
            }])
            
            comparison_df = pd.concat([results_df, gnn_row], ignore_index=True)
            
            # Display comparison table
            st.subheader("📋 Model Comparison Results")
            st.dataframe(comparison_df[['Model', 'AUC', 'Accuracy']], use_container_width=True)
            
            # Bar chart comparison
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("AUC Score Comparison")
                fig_auc, ax_auc = plt.subplots(figsize=(8, 5))
                models = comparison_df['Model'].tolist()
                aucs = comparison_df['AUC'].tolist()
                colors = ['#4ECDC4', '#FF6B6B', '#45B7D1']
                bars = ax_auc.barh(models, aucs, color=colors)
                ax_auc.set_xlabel('AUC Score', fontsize=12)
                ax_auc.set_title('Model AUC Comparison', fontsize=14)
                ax_auc.set_xlim(0, 1)
                
                # Add value labels
                for bar, val in zip(bars, aucs):
                    ax_auc.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                              f'{val:.4f}', va='center', fontsize=10)
                
                st.pyplot(fig_auc)
                plt.close()
            
            with col2:
                st.subheader("Accuracy Comparison")
                fig_acc, ax_acc = plt.subplots(figsize=(8, 5))
                accs = comparison_df['Accuracy'].tolist()
                bars = ax_acc.barh(models, accs, color=colors)
                ax_acc.set_xlabel('Accuracy', fontsize=12)
                ax_acc.set_title('Model Accuracy Comparison', fontsize=14)
                ax_acc.set_xlim(0, 1)
                
                # Add value labels
                for bar, val in zip(bars, accs):
                    ax_acc.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                              f'{val:.4f}', va='center', fontsize=10)
                
                st.pyplot(fig_acc)
                plt.close()
            
            # Feature importance
            st.subheader("📊 Feature Importance (Random Forest)")
            if 'feature_importance' in baseline_results:
                rf_importance = baseline_results['feature_importance'].get('Random Forest')
                if rf_importance is not None:
                    fig_imp, ax_imp = plt.subplots(figsize=(10, 5))
                    features = rf_importance['Feature'].tolist()
                    importance = rf_importance['Importance'].tolist()
                    
                    bars = ax_imp.barh(features, importance, color='#4ECDC4')
                    ax_imp.set_xlabel('Importance', fontsize=12)
                    ax_imp.set_title('Feature Importance for Link Prediction', fontsize=14)
                    
                    for bar, val in zip(bars, importance):
                        ax_imp.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                                  f'{val:.4f}', va='center', fontsize=9)
                    
                    st.pyplot(fig_imp)
                    plt.close()
            
            # Analysis
            st.subheader("🔍 Analysis")
            
            best_model = comparison_df.loc[comparison_df['AUC'].idxmax(), 'Model']
            best_auc = comparison_df['AUC'].max()
            
            if 'GNN' in best_model:
                st.success(f"🏆 **GraphSAGE GNN** achieves the best performance with AUC of **{best_auc:.4f}**!")
                st.markdown("""
                **Why GNN performs better:**
                - GNNs leverage the **graph structure** to learn node representations
                - Message passing captures **multi-hop relationships**
                - Node embeddings encode **structural information** beyond hand-crafted features
                """)
            else:
                st.info(f"🏆 **{best_model}** achieves the best AUC of **{best_auc:.4f}**")
                st.markdown("""
                **Possible reasons:**
                - The hand-crafted edge features (Jaccard, Adamic-Adar) may be capturing key signals
                - The graph may not have complex structural patterns that GNNs excel at
                - More training data or hyperparameter tuning could improve GNN performance
                """)
        else:
            st.error("Could not run baseline comparison. Please ensure ml_baseline.py exists.")
    
    # ==================== TAB 6: Communities ====================
    with tab6:
        st.header("🏘️ Community Detection")
        st.markdown("*Discover natural clusters in the social network using Louvain algorithm*")
        
        # Detect communities
        with st.spinner("Detecting communities..."):
            community_results = detect_communities(graph)
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Communities Detected", community_results['num_communities'])
        with col2:
            st.metric("Modularity Score", f"{community_results['modularity']:.4f}")
        with col3:
            largest_comm = max(community_results['community_sizes'].values())
            st.metric("Largest Community", f"{largest_comm} students")
        
        st.markdown("---")
        
        # Community summary table
        st.subheader("📋 Community Summary")
        community_df = get_community_summary(graph)
        st.dataframe(community_df, use_container_width=True)
        
        # Community size distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Community Size Distribution")
            sizes = list(community_results['community_sizes'].values())
            comm_ids = [f"C{i}" for i in community_results['community_sizes'].keys()]
            
            fig_sizes, ax_sizes = plt.subplots(figsize=(8, 5))
            colors = [COMMUNITY_COLORS[i % len(COMMUNITY_COLORS)] for i in range(len(sizes))]
            bars = ax_sizes.bar(comm_ids, sizes, color=colors)
            ax_sizes.set_xlabel('Community', fontsize=12)
            ax_sizes.set_ylabel('Number of Students', fontsize=12)
            ax_sizes.set_title('Students per Community', fontsize=14)
            
            for bar, val in zip(bars, sizes):
                ax_sizes.text(bar.get_x() + bar.get_width()/2, val + 1, 
                            str(val), ha='center', va='bottom', fontsize=9)
            
            st.pyplot(fig_sizes)
            plt.close()
        
        with col2:
            st.subheader("Community Network Visualization")
            
            # Create community-colored network
            net_comm = Network(
                height="400px",
                width="100%",
                bgcolor="#ffffff",
                font_color="#333333"
            )
            
            net_comm.set_options("""
            {
                "physics": {
                    "forceAtlas2Based": {
                        "gravitationalConstant": -30,
                        "centralGravity": 0.005,
                        "springLength": 80
                    },
                    "solver": "forceAtlas2Based",
                    "stabilization": {"iterations": 100}
                }
            }
            """)
            
            # Sample nodes for visualization
            import random
            random.seed(42)
            all_nodes = list(graph.nodes())
            sample_nodes = set(random.sample(all_nodes, min(100, len(all_nodes))))
            
            communities = community_results['communities']
            
            for node in sample_nodes:
                node_int = int(node)
                comm_id = communities.get(node, 0)
                color = COMMUNITY_COLORS[comm_id % len(COMMUNITY_COLORS)]
                
                attrs = graph.nodes[node]
                title = f"ID: {node}<br>Community: {comm_id}<br>Dept: {attrs.get('dept')}"
                
                net_comm.add_node(node_int, title=title, color=color, size=10)
            
            for edge in graph.edges():
                e0, e1 = int(edge[0]), int(edge[1])
                if e0 in sample_nodes and e1 in sample_nodes:
                    net_comm.add_edge(e0, e1, color='#CCCCCC', width=0.3)
            
            render_pyvis_network(net_comm)
        
        # Community details expander
        st.subheader("🔍 Community Details")
        
        selected_comm = st.selectbox(
            "Select a community to explore:",
            [f"Community {i}" for i in range(community_results['num_communities'])]
        )
        
        comm_idx = int(selected_comm.split(" ")[1])
        comm_info = community_results['community_info'][comm_idx]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"**Size:** {comm_info['size']} students")
            st.markdown(f"**Dominant Dept:** {comm_info['dominant_dept']}")
        with col2:
            st.markdown(f"**Dominant Batch:** {comm_info['dominant_batch']}")
            st.markdown(f"**Dominant Society:** {comm_info['dominant_society']}")
        with col3:
            st.markdown("**Sample Members:**")
            for member in comm_info['members'][:5]:
                name = graph.nodes[member].get('name', 'Unknown')
                st.markdown(f"- {member}: {name}")
        
        # Modularity explanation
        st.info("""
        **📚 What is Modularity?**
        
        Modularity measures how well the network divides into communities. 
        - **Score > 0.3**: Strong community structure
        - **Score 0.1-0.3**: Moderate community structure  
        - **Score < 0.1**: Weak community structure
        
        The Louvain algorithm optimizes modularity to find natural clusters.
        """)


if __name__ == "__main__":
    main()
