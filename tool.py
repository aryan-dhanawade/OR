# -*- coding: utf-8 -*-
"""
Airline Network Optimization Dashboard
Using Graph Theory and Operations Research Concepts
"""

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Airline Network Optimization",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("✈️ Airline Network Optimization Dashboard")
st.markdown("""
This tool applies **Operations Research** concepts and **Graph Theory** to analyze airline networks.
Upload your airline data to find optimal routes, identify hub airports, and analyze network connectivity.
""")

# Sidebar
st.sidebar.header("📊 Configuration")

# File upload
uploaded_file = st.sidebar.file_uploader(
    "Upload Airline Dataset (CSV)",
    type=['csv'],
    help="Upload a CSV file with columns: origin, dest, sched_dep_time, sched_arr_time, dep_time, arr_time, air_time, year, month, day"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'graph' not in st.session_state:
    st.session_state.graph = None

def preprocess_data(df):
    """Preprocess the airline dataset"""
    try:
        # Create time columns
        df['std'] = df.sched_dep_time.astype(str).str.replace('(\d{2}$)', '', regex=True) + ':' + \
                    df.sched_dep_time.astype(str).str.extract('(\d{2}$)', expand=False) + ':00'
        
        df['sta'] = df.sched_arr_time.astype(str).str.replace('(\d{2}$)', '', regex=True) + ':' + \
                    df.sched_arr_time.astype(str).str.extract('(\d{2}$)', expand=False) + ':00'
        
        df['atd'] = df.dep_time.fillna(0).astype(np.int64).astype(str).str.replace('(\d{2}$)', '', regex=True) + ':' + \
                    df.dep_time.fillna(0).astype(np.int64).astype(str).str.extract('(\d{2}$)', expand=False) + ':00'
        
        df['ata'] = df.arr_time.fillna(0).astype(np.int64).astype(str).str.replace('(\d{2}$)', '', regex=True) + ':' + \
                    df.arr_time.fillna(0).astype(np.int64).astype(str).str.extract('(\d{2}$)', expand=False) + ':00'
        
        # Create date column if year, month, day exist
        if all(col in df.columns for col in ['year', 'month', 'day']):
            df['date'] = pd.to_datetime(df[['year', 'month', 'day']])
            df = df.drop(columns=['year', 'month', 'day'])
        
        return df
    except Exception as e:
        st.error(f"Error preprocessing data: {str(e)}")
        return None

def create_graph(df):
    """Create NetworkX graph from airline data"""
    G = nx.from_pandas_edgelist(
        df,
        source='origin',
        target='dest',
        edge_attr=True
    )
    return G

def calculate_network_metrics(G):
    """Calculate various network metrics"""
    metrics = {}
    
    # Basic metrics
    metrics['num_nodes'] = G.number_of_nodes()
    metrics['num_edges'] = G.number_of_edges()
    metrics['density'] = nx.density(G)
    
    # Check if graph is connected
    if nx.is_connected(G):
        metrics['avg_shortest_path'] = nx.average_shortest_path_length(G)
    else:
        metrics['avg_shortest_path'] = "Graph is not connected"
    
    # Degree centrality
    metrics['degree_centrality'] = nx.degree_centrality(G)
    
    # Betweenness centrality (for hub identification)
    metrics['betweenness_centrality'] = nx.betweenness_centrality(G)
    
    # Average degree connectivity
    metrics['avg_degree_connectivity'] = nx.average_degree_connectivity(G)
    
    return metrics

def plot_network_interactive(G, highlight_nodes=None, highlight_edges=None):
    """Create interactive network visualization using Plotly"""
    # Get positions using spring layout
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    
    # Create edge traces
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines'
    )
    
    # Create node traces
    node_x = []
    node_y = []
    node_text = []
    node_size = []
    
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"{node}<br>Degree: {G.degree(node)}")
        node_size.append(20 + G.degree(node) * 5)
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        text=[node for node in G.nodes()],
        textposition="top center",
        hovertext=node_text,
        hoverinfo='text',
        marker=dict(
            showscale=True,
            colorscale='YlOrRd',
            size=node_size,
            color=[G.degree(node) for node in G.nodes()],
            colorbar=dict(
                thickness=15,
                title=dict(
                    text='Node Degree',
                    side='right'
                ),
                xanchor='left'
            ),
            line=dict(width=2, color='white')
        )
    )
    
    # Highlight specific path if provided
    if highlight_edges:
        path_edge_x = []
        path_edge_y = []
        for i in range(len(highlight_edges) - 1):
            x0, y0 = pos[highlight_edges[i]]
            x1, y1 = pos[highlight_edges[i + 1]]
            path_edge_x.extend([x0, x1, None])
            path_edge_y.extend([y0, y1, None])
        
        path_trace = go.Scatter(
            x=path_edge_x, y=path_edge_y,
            line=dict(width=4, color='red'),
            hoverinfo='none',
            mode='lines',
            name='Optimal Path'
        )
        
        fig = go.Figure(data=[edge_trace, node_trace, path_trace])
    else:
        fig = go.Figure(data=[edge_trace, node_trace])
    
    fig.update_layout(
        title='Airline Network Graph',
        showlegend=True,
        hovermode='closest',
        margin=dict(b=0, l=0, r=0, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=600,
        plot_bgcolor='white'
    )
    
    return fig

# Main app logic
if uploaded_file is not None:
    # Load and preprocess data
    if st.session_state.data is None:
        with st.spinner("Loading and preprocessing data..."):
            df = pd.read_csv(uploaded_file)
            df = preprocess_data(df)
            
            if df is not None:
                st.session_state.data = df
                st.session_state.graph = create_graph(df)
                st.success(f"✅ Data loaded successfully! {len(df)} flights, {st.session_state.graph.number_of_nodes()} airports")
    
    df = st.session_state.data
    G = st.session_state.graph
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Network Overview",
        "🗺️ Route Analysis",
        "🏢 Hub Identification",
        "🔍 Path Optimization",
        "💥 Resilience Analysis"
    ])
    
    # TAB 1: Network Overview
    with tab1:
        st.header("Network Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Airports", G.number_of_nodes())
        with col2:
            st.metric("Total Routes", G.number_of_edges())
        with col3:
            st.metric("Network Density", f"{nx.density(G):.4f}")
        with col4:
            avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
            st.metric("Avg Degree", f"{avg_degree:.2f}")
        
        st.subheader("Network Visualization")
        fig = plot_network_interactive(G)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)
    
    # TAB 2: Route Analysis
    with tab2:
        st.header("Route Analysis")
        
        metrics = calculate_network_metrics(G)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Network Connectivity")
            st.write(f"**Average Shortest Path Length:** {metrics['avg_shortest_path']}")
            
            # Degree distribution
            degrees = [G.degree(n) for n in G.nodes()]
            fig_deg = go.Figure(data=[go.Histogram(x=degrees, nbinsx=20)])
            fig_deg.update_layout(
                title="Degree Distribution",
                xaxis_title="Degree",
                yaxis_title="Frequency",
                height=300
            )
            st.plotly_chart(fig_deg, use_container_width=True)
        
        with col2:
            st.subheader("Top 10 Connected Airports")
            degree_df = pd.DataFrame(
                sorted(dict(G.degree()).items(), key=lambda x: x[1], reverse=True)[:10],
                columns=['Airport', 'Number of Connections']
            )
            st.dataframe(degree_df, use_container_width=True, hide_index=True)
            
            # Bar chart
            fig_bar = go.Figure(data=[
                go.Bar(x=degree_df['Airport'], y=degree_df['Number of Connections'])
            ])
            fig_bar.update_layout(
                xaxis_title="Airport",
                yaxis_title="Connections",
                height=300
            )
            st.plotly_chart(fig_bar, use_container_width=True)
    
    # TAB 3: Hub Identification
    with tab3:
        st.header("Hub Airport Identification")
        st.markdown("Using **centrality measures** to identify critical hub airports")
        
        metrics = calculate_network_metrics(G)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Degree Centrality (Top 10)")
            st.markdown("*Measures direct connectivity*")
            degree_cent_df = pd.DataFrame(
                sorted(metrics['degree_centrality'].items(), key=lambda x: x[1], reverse=True)[:10],
                columns=['Airport', 'Degree Centrality']
            )
            degree_cent_df['Degree Centrality'] = degree_cent_df['Degree Centrality'].round(4)
            st.dataframe(degree_cent_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("Betweenness Centrality (Top 10)")
            st.markdown("*Measures importance as a connecting hub*")
            between_cent_df = pd.DataFrame(
                sorted(metrics['betweenness_centrality'].items(), key=lambda x: x[1], reverse=True)[:10],
                columns=['Airport', 'Betweenness Centrality']
            )
            between_cent_df['Betweenness Centrality'] = between_cent_df['Betweenness Centrality'].round(4)
            st.dataframe(between_cent_df, use_container_width=True, hide_index=True)
        
        st.subheader("Hub Comparison")
        
        # Combined visualization
        top_hubs = list(set(
            list(degree_cent_df['Airport'][:5]) + 
            list(between_cent_df['Airport'][:5])
        ))
        
        hub_comparison = pd.DataFrame({
            'Airport': top_hubs,
            'Degree Centrality': [metrics['degree_centrality'].get(h, 0) for h in top_hubs],
            'Betweenness Centrality': [metrics['betweenness_centrality'].get(h, 0) for h in top_hubs]
        })
        
        fig_hub = go.Figure()
        fig_hub.add_trace(go.Bar(
            x=hub_comparison['Airport'],
            y=hub_comparison['Degree Centrality'],
            name='Degree Centrality',
            marker_color='lightblue'
        ))
        fig_hub.add_trace(go.Bar(
            x=hub_comparison['Airport'],
            y=hub_comparison['Betweenness Centrality'],
            name='Betweenness Centrality',
            marker_color='lightcoral'
        ))
        fig_hub.update_layout(
            barmode='group',
            title='Hub Airport Centrality Comparison',
            xaxis_title='Airport',
            yaxis_title='Centrality Score',
            height=400
        )
        st.plotly_chart(fig_hub, use_container_width=True)
    
    # TAB 4: Path Optimization
    with tab4:
        st.header("Shortest Path Analysis (Dijkstra's Algorithm)")
        st.markdown("Find optimal routes between airports using **Operations Research** algorithms")
        
        airports = sorted(list(G.nodes()))
        
        col1, col2 = st.columns(2)
        
        with col1:
            source = st.selectbox("Source Airport", airports, key='source')
        with col2:
            dest = st.selectbox("Destination Airport", airports, index=min(5, len(airports)-1), key='dest')
        
        if source and dest and source != dest:
            st.subheader(f"Route Analysis: {source} → {dest}")
            
            try:
                # Check if path exists
                if nx.has_path(G, source, dest):
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### Unweighted Shortest Path")
                        st.markdown("*Minimizes number of connections*")
                        
                        unweighted_path = nx.dijkstra_path(G, source, dest)
                        st.success(f"**Path:** {' → '.join(unweighted_path)}")
                        st.info(f"**Number of stops:** {len(unweighted_path) - 1}")
                        
                        # Show all simple paths
                        st.markdown("#### All Available Paths")
                        all_paths = list(nx.all_simple_paths(G, source, dest, cutoff=5))
                        for i, path in enumerate(all_paths[:10], 1):
                            st.text(f"{i}. {' → '.join(path)}")
                        if len(all_paths) > 10:
                            st.text(f"... and {len(all_paths) - 10} more paths")
                    
                    with col2:
                        st.markdown("### Weighted Shortest Path")
                        st.markdown("*Minimizes total air time*")
                        
                        # Check if air_time attribute exists
                        if 'air_time' in list(G.edges(data=True))[0][2]:
                            weighted_path = nx.dijkstra_path(G, source, dest, weight='air_time')
                            st.success(f"**Path:** {' → '.join(weighted_path)}")
                            st.info(f"**Number of stops:** {len(weighted_path) - 1}")
                            
                            # Calculate total air time
                            total_time = nx.dijkstra_path_length(G, source, dest, weight='air_time')
                            st.info(f"**Total air time:** {total_time:.0f} minutes")
                        else:
                            st.warning("Air time data not available in dataset")
                            weighted_path = unweighted_path
                    
                    # Visualize the path
                    st.subheader("Path Visualization")
                    fig_path = plot_network_interactive(G, highlight_edges=unweighted_path)
                    st.plotly_chart(fig_path, use_container_width=True)
                    
                else:
                    st.error(f"No path exists between {source} and {dest}")
                    
            except Exception as e:
                st.error(f"Error finding path: {str(e)}")
        else:
            st.info("Please select different source and destination airports")
    
    # TAB 5: Resilience Analysis
    with tab5:
        st.header("Network Resilience Analysis")
        st.markdown("Simulate hub disruptions to measure network robustness")
        
        airports = sorted(list(G.nodes()))
        disrupted_airport = st.selectbox(
            "Select airport to simulate disruption",
            airports,
            help="Remove this airport and analyze impact on network"
        )
        
        if st.button("Simulate Disruption", type="primary"):
            with st.spinner("Analyzing network resilience..."):
                # Create a copy and remove the node
                G_disrupted = G.copy()
                G_disrupted.remove_node(disrupted_airport)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Airports Affected",
                        G.number_of_nodes() - G_disrupted.number_of_nodes(),
                        delta=f"-{((G.number_of_nodes() - G_disrupted.number_of_nodes()) / G.number_of_nodes() * 100):.1f}%"
                    )
                
                with col2:
                    st.metric(
                        "Routes Affected",
                        G.number_of_edges() - G_disrupted.number_of_edges(),
                        delta=f"-{((G.number_of_edges() - G_disrupted.number_of_edges()) / G.number_of_edges() * 100):.1f}%"
                    )
                
                with col3:
                    # Check connectivity
                    num_components_before = nx.number_connected_components(G)
                    num_components_after = nx.number_connected_components(G_disrupted)
                    st.metric(
                        "Connected Components",
                        num_components_after,
                        delta=num_components_after - num_components_before
                    )
                
                st.subheader("Impact Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Original Network")
                    fig_original = plot_network_interactive(G)
                    st.plotly_chart(fig_original, use_container_width=True)
                
                with col2:
                    st.markdown("### After Disruption")
                    fig_disrupted = plot_network_interactive(G_disrupted)
                    st.plotly_chart(fig_disrupted, use_container_width=True)
                
                # Identify isolated airports
                if num_components_after > num_components_before:
                    st.warning("⚠️ Network became disconnected! Some airports are now isolated.")
                    
                    # Find isolated components
                    components = list(nx.connected_components(G_disrupted))
                    if len(components) > 1:
                        st.markdown("**Isolated Airport Groups:**")
                        for i, component in enumerate(components, 1):
                            if len(component) < 10:  # Show only small isolated groups
                                st.text(f"Group {i}: {', '.join(sorted(component))}")

else:
    # Landing page when no file is uploaded
    st.info("👆 Please upload an airline dataset CSV file to begin analysis")
    
    st.markdown("""
    ### 📋 Required CSV Format
    
    Your CSV file should contain the following columns:
    - `origin` - Origin airport code
    - `dest` - Destination airport code
    - `sched_dep_time` - Scheduled departure time
    - `sched_arr_time` - Scheduled arrival time
    - `dep_time` - Actual departure time
    - `arr_time` - Actual arrival time
    - `air_time` - Flight duration in minutes
    - `year`, `month`, `day` - Flight date
    
    ### 🎯 Features
    
    1. **Network Overview** - Visualize the complete airline network and view statistics
    2. **Route Analysis** - Analyze connectivity and degree distribution
    3. **Hub Identification** - Identify critical hub airports using centrality measures
    4. **Path Optimization** - Find optimal routes using Dijkstra's algorithm
    5. **Resilience Analysis** - Simulate hub disruptions and measure impact
    
    ### 📚 Methodology
    
    This tool implements:
    - **Graph Theory** - Airports as nodes, flights as edges
    - **Dijkstra's Algorithm** - Shortest path finding
    - **Centrality Measures** - Hub identification
    - **Network Analysis** - Density, connectivity, resilience
    """)
    
    st.markdown("---")
    st.markdown("*Built with Streamlit, NetworkX, and Plotly for Operations Research Analysis*")