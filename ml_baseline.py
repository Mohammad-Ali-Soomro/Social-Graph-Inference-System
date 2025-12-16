"""
ML Baseline Comparison for Link Prediction.
Compares traditional ML models (Logistic Regression, Random Forest) with GNN.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import pickle
import os

from graph_utils import load_graph


def create_edge_features(graph, node_features_dict, edge_list):
    """
    Create feature vectors for edges using node features.
    
    For each edge (u, v), we concatenate or combine features of u and v.
    
    Args:
        graph: NetworkX graph
        node_features_dict: Dictionary mapping node_id to feature dict
        edge_list: List of (source, target, label) tuples
        
    Returns:
        X: Feature matrix
        y: Labels
    """
    X = []
    y = []
    
    for source, target, label in edge_list:
        # Get node features
        src_feats = node_features_dict.get(source, {})
        tgt_feats = node_features_dict.get(target, {})
        
        # Create edge features
        edge_features = []
        
        # Same department (binary)
        same_dept = 1 if src_feats.get('dept') == tgt_feats.get('dept') else 0
        edge_features.append(same_dept)
        
        # Same batch (binary)
        same_batch = 1 if src_feats.get('batch') == tgt_feats.get('batch') else 0
        edge_features.append(same_batch)
        
        # Same society (binary)
        same_society = 1 if src_feats.get('society') == tgt_feats.get('society') else 0
        edge_features.append(same_society)
        
        # Society is not None (both)
        both_in_society = 1 if (src_feats.get('society') != 'None' and tgt_feats.get('society') != 'None') else 0
        edge_features.append(both_in_society)
        
        # Batch difference (absolute)
        batch_diff = abs(int(src_feats.get('batch', 2022)) - int(tgt_feats.get('batch', 2022)))
        edge_features.append(batch_diff)
        
        # Common neighbors (Jaccard-like)
        src_neighbors = set(graph.neighbors(source))
        tgt_neighbors = set(graph.neighbors(target))
        common = len(src_neighbors & tgt_neighbors)
        total = len(src_neighbors | tgt_neighbors)
        jaccard = common / total if total > 0 else 0
        edge_features.append(jaccard)
        
        # Preferential attachment (product of degrees)
        pref_attach = graph.degree(source) * graph.degree(target)
        edge_features.append(pref_attach)
        
        # Adamic-Adar index (sum of 1/log(degree) for common neighbors)
        adamic_adar = 0
        for neighbor in src_neighbors & tgt_neighbors:
            deg = graph.degree(neighbor)
            if deg > 1:
                adamic_adar += 1 / np.log(deg)
        edge_features.append(adamic_adar)
        
        X.append(edge_features)
        y.append(label)
    
    return np.array(X), np.array(y)


def prepare_baseline_data(graph):
    """
    Prepare training and test data for baseline models.
    
    Args:
        graph: NetworkX graph
        
    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    # Get node features
    node_features_dict = {}
    for node in graph.nodes():
        node_features_dict[node] = graph.nodes[node]
    
    # Get positive edges (existing edges)
    positive_edges = [(u, v, 1) for u, v in graph.edges()]
    
    # Generate negative edges (non-existing edges)
    nodes = list(graph.nodes())
    negative_edges = []
    existing_edges = set(graph.edges())
    
    np.random.seed(42)
    while len(negative_edges) < len(positive_edges):
        u = np.random.choice(nodes)
        v = np.random.choice(nodes)
        if u != v and (u, v) not in existing_edges and (v, u) not in existing_edges:
            negative_edges.append((u, v, 0))
            existing_edges.add((u, v))
    
    # Combine all edges
    all_edges = positive_edges + negative_edges
    np.random.shuffle(all_edges)
    
    # Create features
    X, y = create_edge_features(graph, node_features_dict, all_edges)
    
    # Feature names
    feature_names = [
        'same_department',
        'same_batch', 
        'same_society',
        'both_in_society',
        'batch_difference',
        'jaccard_coefficient',
        'preferential_attachment',
        'adamic_adar_index'
    ]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, feature_names


def train_baseline_models(X_train, y_train):
    """
    Train baseline ML models.
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Dictionary of trained models
    """
    models = {}
    
    # Logistic Regression
    print("   Training Logistic Regression...")
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    models['Logistic Regression'] = lr
    
    # Random Forest
    print("   Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf
    
    return models


def evaluate_models(models, X_test, y_test):
    """
    Evaluate all models and return results.
    
    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test labels
        
    Returns:
        DataFrame with results
    """
    results = []
    
    for name, model in models.items():
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        auc = roc_auc_score(y_test, y_prob)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        results.append({
            'Model': name,
            'AUC': round(auc, 4),
            'Accuracy': round(acc, 4),
            'True Negatives': cm[0, 0],
            'False Positives': cm[0, 1],
            'False Negatives': cm[1, 0],
            'True Positives': cm[1, 1]
        })
    
    return pd.DataFrame(results)


def get_feature_importance(model, feature_names, model_name):
    """
    Get feature importance from model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        model_name: Name of the model
        
    Returns:
        DataFrame with feature importances
    """
    if model_name == 'Logistic Regression':
        importance = np.abs(model.coef_[0])
    elif model_name == 'Random Forest':
        importance = model.feature_importances_
    else:
        return None
    
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })
    df = df.sort_values('Importance', ascending=False)
    df['Importance'] = df['Importance'].round(4)
    
    return df


def run_baseline_comparison():
    """
    Run complete baseline comparison and return results.
    
    Returns:
        Dictionary with all results
    """
    print("🔬 Running ML Baseline Comparison")
    print("=" * 50)
    
    # Load graph
    print("\n⏳ Loading graph...")
    graph = load_graph()
    print(f"   ✓ Loaded: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    
    # Prepare data
    print("\n⏳ Preparing edge features...")
    X_train, X_test, y_train, y_test, feature_names = prepare_baseline_data(graph)
    print(f"   ✓ Training samples: {len(X_train)}")
    print(f"   ✓ Test samples: {len(X_test)}")
    print(f"   ✓ Features: {len(feature_names)}")
    
    # Train models
    print("\n⏳ Training baseline models...")
    models = train_baseline_models(X_train, y_train)
    print("   ✓ Models trained!")
    
    # Evaluate
    print("\n⏳ Evaluating models...")
    results_df = evaluate_models(models, X_test, y_test)
    
    # Get feature importance
    feature_importance = {}
    for name, model in models.items():
        feature_importance[name] = get_feature_importance(model, feature_names, name)
    
    # Save models
    os.makedirs('models', exist_ok=True)
    with open('models/baseline_models.pkl', 'wb') as f:
        pickle.dump(models, f)
    print("\n   ✓ Models saved to models/baseline_models.pkl")
    
    print("\n" + "=" * 50)
    print("📊 BASELINE RESULTS")
    print("=" * 50)
    print(results_df.to_string(index=False))
    
    return {
        'results': results_df,
        'models': models,
        'feature_importance': feature_importance,
        'feature_names': feature_names
    }


if __name__ == "__main__":
    results = run_baseline_comparison()
    
    print("\n\n📈 FEATURE IMPORTANCE (Random Forest)")
    print("-" * 40)
    print(results['feature_importance']['Random Forest'].to_string(index=False))
