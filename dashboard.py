
import streamlit as st
import pandas as pd
import json
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="NAS LLaVA Dashboard", layout="wide")

st.title("Neural Architecture Search Dashboard")

# 1. Load Data
@st.cache_data
def load_data():
    logs_path = "search_logs.json"
    arch_path = "best_arch.json"
    
    logs = []
    if os.path.exists(logs_path):
        with open(logs_path, 'r') as f:
            for line in f:
                logs.append(json.loads(line))
                
    arch = {}
    if os.path.exists(arch_path):
        with open(arch_path, 'r') as f:
            arch = json.load(f)
            
    return logs, arch

logs, best_arch = load_data()

tabs = st.tabs(["Search Progress", "Pareto Frontier", "Architecture Browser", "Interpretability"])

with tabs[0]:
    st.header("Search Progress")
    if logs:
        df = pd.DataFrame(logs)
        
        # Loss
        st.subheader("Loss Tracking")
        fig, ax = plt.subplots()
        ax.plot(df['epoch'], df['train_loss'], label='Train Loss')
        if 'arch_loss' in df.columns:
            ax.plot(df['epoch'], df['arch_loss'], label='Arch Loss')
        ax.legend()
        st.pyplot(fig)
        
        # Efficiency Metrics
        st.subheader("Efficiency Metrics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Current FLOPs", f"{df.iloc[-1].get('flops', 0)/1e9:.2f} G")
            st.line_chart(df['flops'])
            
        with col2:
            st.metric("Current Latency", f"{df.iloc[-1].get('latency', 0):.2f} ms")
            st.line_chart(df['latency'])
            
        with col3:
            st.metric("Token Count", f"{df.iloc[-1].get('tokens', 0):.0f}")
            st.line_chart(df['tokens'])
            
    else:
        st.warning("No logs found.")

with tabs[1]:
    st.header("Pareto Frontier")
    if logs:
        df = pd.DataFrame(logs)
        # Scatter FLOPs vs Loss (proxy for Accuracy inverse?)
        # For real Pareto, we need Val Accuracy. Assuming 'val_acc' or 'arch_loss' is proxy.
        
        st.scatter_chart(df, x='flops', y='arch_loss')
        st.caption("Lower Loss & Lower FLOPs is better (Bottom Left)")
    else:
        st.warning("No data.")

with tabs[2]:
    st.header("Best Discovered Architecture")
    if best_arch:
        st.json(best_arch)
        
        st.subheader("Visualization")
        # Simple visual
        st.text(f"Patch Size: {best_arch.get('patch_size')}")
        st.text(f"Embed Dim: {best_arch.get('embed_dim')}")
        st.text(f"Depth: {best_arch.get('depth')}")
        
        layers = best_arch.get('layers', [])
        for i, layer in enumerate(layers):
            st.markdown(f"**Layer {i+1}**: {layer}")
            
    else:
        st.warning("Best architecture file not found.")

with tabs[3]:
    st.header("Interpretability")
    st.info("Run 'python interpret_viz.py' to generate artifacts for this tab.")
    # Placeholder for loading saved images
    
    if os.path.exists("gradcam.png"):
        st.image("gradcam.png", caption="Grad-CAM on Search Result")
        
    if os.path.exists("saliency.png"):
        st.image("saliency.png", caption="Saliency Map")
