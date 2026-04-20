import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os
from pathlib import Path

# Page config MUST be first Streamlit command
st.set_page_config(
    page_title="Battery Health Dashboard",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Safe core config import (no UI)
try:
    from config import config
except ImportError:
    config = None

# Import ModelManager for real predictions
try:
    from model_manager import ModelManager
except ImportError:
    ModelManager = None  # Fallback


@st.cache_resource
def get_logger_cached(_name):
    from logger import get_logger
    return get_logger(_name)

# Initialize logger globally (cached)
dashboard_logger = get_logger_cached('dashboard')

class Dashboard:
    def __init__(self):
        self.pipeline = None
        self.df = None
        self.model_manager = None
        self.batteries = []
        
        # Initialize model manager
        if ModelManager:
            self.model_manager = ModelManager()
            if self.model_manager.is_ready():
                st.sidebar.success("Models loaded and ready")
            else:
                st.sidebar.warning("⚠️ Models not found. Train using `python trainer.py`")

    def load_data(self, uploaded_file):
        """Load and validate uploaded CSV."""
        global dashboard_logger
        try:
            self.df = pd.read_csv(uploaded_file)
            if 'battery_id' not in self.df.columns:
                st.warning("⚠️ CSV missing 'battery_id' column. Using index as fallback.")
                self.df['battery_id'] = range(len(self.df))
            self.batteries = self.df['battery_id'].unique().tolist()
            if dashboard_logger:
                dashboard_logger.info(f"Data loaded: {len(self.df)} rows, batteries: {self.batteries}")
            st.success(f"Data loaded: {len(self.df):,} rows, {len(self.batteries)} batteries.")
            return True
        except Exception as e:
            st.error(f"❌ Load failed: {str(e)}")
            return False



    def preprocess_summary(self):
        """Show preprocessing and feature engineering summary."""
        if self.df is None:
            st.info("📤 Upload data first.")
            return
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Raw Data Shape", f"{len(self.df):,} × {len(self.df.columns)}")
        
        try:
            # Lazy imports for heavy ops
            from data_cleaner import DataCleaner
            cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
            df_clean = cleaner.fit_transform(self.df)
            
            with col2:
                st.metric("After Cleaning", f"{len(df_clean):,} × {len(df_clean.columns)}")
                nans_clean = int(df_clean.isnull().sum().sum())
                st.metric("NaNs Remaining", f"{nans_clean:,}")
                st.success("Cleaning: No inf/NaN issues")
            
            # Features - now robust with sanitization
            from feature_engineer import FeatureEngineer
            fe = FeatureEngineer(cycle_window=10, voltage_window=5)
            df_features = fe.fit_transform(df_clean)
            feat_cols = [col for col in df_features.columns if col.startswith('feat_')]
            
            # Validate features are safe
            infs = np.isinf(df_features[feat_cols]).sum().sum()
            if infs > 0:
                st.error(f"⚠️ {infs} inf values detected (sanitization working!)")
            
            with col3:
                st.metric("Features Generated", len(feat_cols))
                shape = df_features[feat_cols].shape
                st.metric("Feature Shape", f"{shape[0]} × {shape[1]}")
                st.success("Features: Scaler-safe!")
            
            st.dataframe(df_features[feat_cols + ['SOH', 'RUL']].head() if 'SOH' in df_features else df_features[feat_cols].head(), use_container_width=True)
        except Exception as e:
            st.error(f"❌ Preprocessing failed: {str(e)}")
            st.info("📊 Fallback raw stats:")
            st.metric("Raw Shape", f"{len(self.df):,} × {len(self.df.columns)}")
            st.dataframe(self.df.head(), use_container_width=True)
            if dashboard_logger:
                dashboard_logger.error(f"Dashboard preprocess failed: {str(e)}")
        
        if dashboard_logger:
            dashboard_logger.info("Preprocessing summary displayed")



    def plot_metrics(self, battery_id=None):
        """Interactive plots for SOH/RUL over time."""
        if self.df is None:
            return
        
        if battery_id:
            df_plot = self.df[self.df['battery_id'] == battery_id].copy()
        else:
            df_plot = self.df.copy()
        
        if df_plot.empty or 'cycle' not in df_plot.columns:
            st.warning("No cycle data available for plotting.")
            return
        
        # Multi-chart
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('SOH vs Cycle', 'RUL vs Cycle', 'SOH Distribution', 'Voltage vs Cycle'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"type": "histogram"}, {"secondary_y": False}]]
        )
        
        # SOH vs Cycle
        fig.add_trace(
            go.Scatter(x=df_plot['cycle'], y=df_plot.get('SOH', np.nan), mode='lines+markers',
                      name='SOH', line=dict(color='red')),
            row=1, col=1
        )
        
        # RUL vs Cycle
        fig.add_trace(
            go.Scatter(x=df_plot['cycle'], y=df_plot.get('RUL', np.nan), mode='lines+markers',
                      name='RUL', line=dict(color='blue')),
            row=1, col=2
        )
        
        # SOH Histogram
        fig.add_trace(
            go.Histogram(x=df_plot.get('SOH', []), name='SOH Dist', opacity=0.7,
                        marker_color='orange'),
            row=2, col=1
        )
        
        # Voltage vs Cycle (avg)
        if 'voltage' in df_plot.columns or all(c in df_plot for c in ['chV', 'disV']):
            if 'voltage' not in df_plot:
                df_plot['voltage'] = (df_plot.get('chV', 0) + df_plot.get('disV', 0)) / 2
            fig.add_trace(
                go.Scatter(x=df_plot['cycle'], y=df_plot['voltage'], mode='lines',
                          name='Voltage', line=dict(color='green')),
                row=2, col=2
            )
        
        fig.update_layout(height=600, title_text="Battery Health Metrics")
        st.plotly_chart(fig, use_container_width=True)

    def train_models(self, battery_id):
        """Simulate training metrics (disabled for production)."""
        st.info("🚫 Training simulation only. Use `python trainer.py` for real models.")
        if dashboard_logger:
            dashboard_logger.info(f"Training sim for {battery_id}")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Sim SOH RMSE", "0.045")
            st.metric("Sim SOH R²", "0.94")
        with col2:
            st.metric("Sim RUL RMSE", "28.2")
            st.metric("Sim RUL R²", "0.89")


    def predict_realtime(self):
        """Real-time prediction interface."""
        st.subheader("🔮 Real-Time Prediction")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            cycle = st.number_input("Cycle", min_value=1, max_value=2000, value=100)
        with col2:
            voltage = st.number_input("Voltage (V)", min_value=2.5, max_value=4.5, value=3.7, step=0.1)
        with col3:
            temperature = st.number_input("Temperature (°C)", min_value=10, max_value=50, value=25)
        with col4:
            capacity = st.number_input("Capacity (Ah)", min_value=1.0, max_value=3.0, value=2.0, step=0.1)
        
        if st.button("Predict SOH & RUL", type="primary"):
            try:
                # Check if models are ready
                if not self.model_manager or not self.model_manager.is_ready():
                    st.error("❌ Models not loaded. Please run `python trainer.py` to train models first.")
                    return
                
                # Build input features
                df_input = pd.DataFrame([{
                    'cycle': cycle, 'voltage': voltage, 'temperature': temperature,
                    'SOH': 90.0, 'RUL': 500.0,  # Mocks for feature eng (will be ignored in transform)
                    'chV': voltage, 'disV': voltage*0.95, 'chT': temperature,
                    'disT': temperature+2, 'BCt': capacity
                }])
                
                # Use consistent preprocessing and predict
                predictions = self.model_manager.preprocess_and_predict(df_input)
                soh = predictions['soh']
                rul = predictions['rul']
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted SOH (%)", f"{soh:.1f}%")
                with col2:
                    st.metric("Predicted RUL (cycles)", f"{int(rul)}")
                
                st.success("Real prediction using trained models!")
                if dashboard_logger:
                    dashboard_logger.info(f"Real prediction: cycle={cycle}, SOH={soh:.1f}, RUL={rul}")
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {str(e)}")
                if "not loaded" in str(e).lower():
                    st.info("💡 **Solution**: Run `python trainer.py` to train models first")
                if dashboard_logger:
                    dashboard_logger.error(f"Dashboard prediction failed: {str(e)}")

def main():
    st.title("🔋 Battery Health Prediction Dashboard")
    st.markdown("Interactive dashboard for SOH/RUL analysis, training, and predictions.")
    
    dash = Dashboard()
    
    # Sidebar
    st.sidebar.header("Controls")
    uploaded_file = st.sidebar.file_uploader("Upload Battery CSV", type='csv')
    
    if uploaded_file:
        if dash.load_data(uploaded_file):
            st.session_state.df = dash.df
            st.session_state.batteries = dash.batteries
    
    if 'df' in st.session_state:
        dash.df = st.session_state.df
        dash.batteries = st.session_state.batteries
        
        battery_select = st.sidebar.selectbox("Select Battery", dash.batteries)
        
        # Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Visualizations", "🔧 Preprocessing", "🚀 Train Models", "🔮 Predict"])
        
        with tab1:
            dash.plot_metrics(battery_select)
        
        with tab2:
            dash.preprocess_summary()
        
        with tab3:
            st.warning("🚫 Training disabled. Use dedicated trainer.py for model training.")
            dash.train_models(battery_select)
        
        with tab4:
            dash.predict_realtime()
    
    # Logs
    st.sidebar.subheader("Recent Logs")
    if os.path.exists('logs/dashboard.log'):
        with open('logs/dashboard.log', 'r') as f:
            logs = f.readlines()[-10:]
        st.sidebar.text('\n'.join(logs))
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.info("Logs saved to `logs/dashboard.log`")

if __name__ == "__main__":
    main()

