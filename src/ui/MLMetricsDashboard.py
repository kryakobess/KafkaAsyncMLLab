import threading
import time
from typing import List, Dict, Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.listeners.MLMetricsListener import MLMetricsListener


class MLMetricsDashboard:
    def __init__(self):
        self.setup_page_config()
        self.initialize_session_state()

    def setup_page_config(self):
        st.set_page_config(
            page_title="ML Classification Metrics Dashboard",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )

    def initialize_session_state(self):
        if 'listener_initialized' not in st.session_state:
            st.session_state['listener_initialized'] = False
            st.session_state['listener'] = None
            st.session_state['last_update'] = time.time()

    def init_listener(self):
        if not st.session_state['listener_initialized']:
            try:
                self.listener = MLMetricsListener()

                st.session_state['listener'] = self.listener
                st.session_state['listener_initialized'] = True

                thread = threading.Thread(target=self.listener.listen, daemon=True)
                thread.start()

                print("MLMetricsListener initialized successfully")

            except Exception as e:
                st.error(f"Failed to initialize Kafka listener: {e}")
                print(f"Error initializing listener: {e}")

    def get_metrics_history(self) -> List[Dict[str, Any]]:
        if 'listener' in st.session_state and st.session_state['listener'] is not None:
            return st.session_state['listener'].get_metrics_history()
        return []

    def get_latest_metrics(self) -> Dict[str, Any]:
        if 'listener' in st.session_state and st.session_state['listener'] is not None:
            return st.session_state['listener'].get_latest_metrics()
        return {}

    def clear_history(self):
        if st.session_state['listener']:
            st.session_state['listener'].clear_history()

    def render_sidebar(self):
        with st.sidebar:
            st.title("📊 ML Classification Dashboard")
            st.markdown("---")

            st.subheader("Connection Status")

            if st.session_state.listener_initialized:
                history = self.get_metrics_history()
                st.success("✅ Connected to Kafka")

                st.metric("Messages", len(history))
            else:
                st.warning("⏳ Initializing connection...")

            st.markdown("---")

            st.subheader("Display Settings")

            max_points = st.slider(
                "Max points on charts",
                min_value=10,
                max_value=100,
                value=50,
                step=10
            )

            refresh_interval = st.slider(
                "Refresh interval (seconds)",
                min_value=1,
                max_value=30,
                value=5,
                step=1
            )

            auto_refresh = st.checkbox("Auto refresh", value=True)

            st.markdown("---")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 Refresh Now"):
                    st.rerun()

            with col2:
                if st.button("🗑️ Clear History"):
                    self.clear_history()
                    st.rerun()

            st.markdown("---")

            st.subheader("Model Info")
            latest = self.get_latest_metrics()
            if latest and 'timestamp' in latest:
                st.write(f"Last training: {latest['timestamp']}")
            else:
                st.write("No data yet")

            return max_points, auto_refresh, refresh_interval

    def render_metrics_cards(self, metrics_data: dict):
        if not metrics_data:
            st.info("Waiting for metrics data...")
            return

        train_metrics = metrics_data.get('train_metrics', {}).get('metrics', {})
        test_metrics = metrics_data.get('test_metrics', {}).get('metrics', {})

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            acc_test = test_metrics.get('accuracy', 0)
            acc_train = train_metrics.get('accuracy', 0)
            st.metric(
                "Accuracy (Test)",
                f"{acc_test:.3f}",
                delta=f"{acc_test - acc_train:.3f}",
                delta_color="inverse"
            )

        with col2:
            f1_test = test_metrics.get('f1', 0)
            f1_train = train_metrics.get('f1', 0)
            st.metric(
                "F1-Score (Test)",
                f"{f1_test:.3f}",
                delta=f"{f1_test - f1_train:.3f}",
                delta_color="inverse"
            )

        with col3:
            precision_test = test_metrics.get('precision', 0)
            precision_train = train_metrics.get('precision', 0)
            st.metric(
                "Precision (Test)",
                f"{precision_test:.3f}",
                delta=f"{precision_test - precision_train:.3f}",
                delta_color="inverse"
            )

        with col4:
            recall_test = test_metrics.get('recall', 0)
            recall_train = train_metrics.get('recall', 0)
            st.metric(
                "Recall (Test)",
                f"{recall_test:.3f}",
                delta=f"{recall_test - recall_train:.3f}",
                delta_color="inverse"
            )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            mcc_test = test_metrics.get('mcc', 0)
            mcc_train = train_metrics.get('mcc', 0)
            st.metric(
                "MCC (Test)",
                f"{mcc_test:.3f}",
                delta=f"{mcc_test - mcc_train:.3f}",
                delta_color="inverse"
            )

        with col2:
            spec_test = test_metrics.get('specificity', 0)
            spec_train = train_metrics.get('specificity', 0)
            st.metric(
                "Specificity (Test)",
                f"{spec_test:.3f}",
                delta=f"{spec_test - spec_train:.3f}",
                delta_color="inverse"
            )

        with col3:
            kappa_test = test_metrics.get('kappa', 0)
            kappa_train = train_metrics.get('kappa', 0)
            st.metric(
                "Cohen's Kappa (Test)",
                f"{kappa_test:.3f}",
                delta=f"{kappa_test - kappa_train:.3f}",
                delta_color="inverse"
            )

        with col4:
            bal_acc_test = test_metrics.get('balanced_accuracy', 0)
            bal_acc_train = train_metrics.get('balanced_accuracy', 0)
            st.metric(
                "Balanced Acc (Test)",
                f"{bal_acc_test:.3f}",
                delta=f"{bal_acc_test - bal_acc_train:.3f}",
                delta_color="inverse"
            )

    def render_confusion_matrix(self, metrics_data: dict):
        if not metrics_data:
            return

        test_cm = metrics_data.get('test_metrics', {}).get('confusion_matrix', {})
        train_cm = metrics_data.get('train_metrics', {}).get('confusion_matrix', {})

        if test_cm:
            col1, col2 = st.columns(2)

            with col1:
                cm_matrix = test_cm.get('matrix', [[0, 0], [0, 0]])
                fig_cm = self._create_confusion_matrix_plot(
                    cm_matrix,
                    "Test Confusion Matrix",
                    test_cm.get('tp', 0),
                    test_cm.get('fp', 0),
                    test_cm.get('fn', 0),
                    test_cm.get('tn', 0)
                )
                st.plotly_chart(fig_cm, use_container_width=True)

            with col2:
                if train_cm:
                    cm_matrix = train_cm.get('matrix', [[0, 0], [0, 0]])
                    fig_cm = self._create_confusion_matrix_plot(
                        cm_matrix,
                        "Train Confusion Matrix",
                        train_cm.get('tp', 0),
                        train_cm.get('fp', 0),
                        train_cm.get('fn', 0),
                        train_cm.get('tn', 0)
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

    def _create_confusion_matrix_plot(self, matrix, title, tp, fp, fn, tn):
        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=['Predicted Negative', 'Predicted Positive'],
            y=['Actual Negative', 'Actual Positive'],
            text=[[f'TN: {tn}', f'FP: {fp}'], [f'FN: {fn}', f'TP: {tp}']],
            texttemplate="%{text}<br>%{z}",
            textfont={"size": 14},
            hoverongaps=False,
            colorscale='Blues'
        ))

        fig.update_layout(
            title=title,
            xaxis_title="Predicted Label",
            yaxis_title="Actual Label",
            width=400,
            height=400
        )

        return fig

    def render_metrics_comparison(self, history: list, max_points: int):
        if not history or len(history) < 2:
            st.info("Need at least 2 data points for comparison charts")
            return

        display_history = history[-max_points:] if len(history) > max_points else history

        df_list = []
        for i, msg in enumerate(display_history):
            if 'train_metrics' in msg and 'test_metrics' in msg:
                row = {
                    'index': i,
                    'timestamp': msg.get('timestamp', f'Training {i + 1}'),
                    'train_accuracy': msg['train_metrics']['metrics']['accuracy'],
                    'test_accuracy': msg['test_metrics']['metrics']['accuracy'],
                    'train_f1': msg['train_metrics']['metrics']['f1'],
                    'test_f1': msg['test_metrics']['metrics']['f1'],
                    'train_precision': msg['train_metrics']['metrics']['precision'],
                    'test_precision': msg['test_metrics']['metrics']['precision'],
                    'train_recall': msg['train_metrics']['metrics']['recall'],
                    'test_recall': msg['test_metrics']['metrics']['recall'],
                }
                df_list.append(row)

        if not df_list:
            return

        df = pd.DataFrame(df_list)

        col1, col2 = st.columns(2)

        with col1:
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(
                x=df['index'],
                y=df['train_accuracy'],
                mode='lines+markers',
                name='Train Accuracy',
                line=dict(color='blue')
            ))
            fig_acc.add_trace(go.Scatter(
                x=df['index'],
                y=df['test_accuracy'],
                mode='lines+markers',
                name='Test Accuracy',
                line=dict(color='red')
            ))
            fig_acc.add_trace(go.Scatter(
                x=df['index'],
                y=df['train_f1'],
                mode='lines+markers',
                name='Train F1',
                line=dict(color='lightblue', dash='dash')
            ))
            fig_acc.add_trace(go.Scatter(
                x=df['index'],
                y=df['test_f1'],
                mode='lines+markers',
                name='Test F1',
                line=dict(color='lightcoral', dash='dash')
            ))
            fig_acc.update_layout(
                title='Accuracy & F1-Score Over Time',
                xaxis_title='Training Iteration',
                yaxis_title='Score',
                hovermode='x unified',
                yaxis_range=[0, 1]
            )
            st.plotly_chart(fig_acc, use_container_width=True)

        with col2:
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(
                x=df['index'],
                y=df['train_precision'],
                mode='lines+markers',
                name='Train Precision',
                line=dict(color='green')
            ))
            fig_pr.add_trace(go.Scatter(
                x=df['index'],
                y=df['test_precision'],
                mode='lines+markers',
                name='Test Precision',
                line=dict(color='darkgreen')
            ))
            fig_pr.add_trace(go.Scatter(
                x=df['index'],
                y=df['train_recall'],
                mode='lines+markers',
                name='Train Recall',
                line=dict(color='orange', dash='dash')
            ))
            fig_pr.add_trace(go.Scatter(
                x=df['index'],
                y=df['test_recall'],
                mode='lines+markers',
                name='Test Recall',
                line=dict(color='darkorange', dash='dash')
            ))
            fig_pr.update_layout(
                title='Precision & Recall Over Time',
                xaxis_title='Training Iteration',
                yaxis_title='Score',
                hovermode='x unified',
                yaxis_range=[0, 1]
            )
            st.plotly_chart(fig_pr, use_container_width=True)

    def render_classification_stats(self, metrics_data: dict):
        if not metrics_data:
            return

        test_counts = metrics_data.get('test_metrics', {}).get('counts', {})
        train_counts = metrics_data.get('train_metrics', {}).get('counts', {})
        test_info = metrics_data.get('test_metrics', {}).get('data_info', {})

        if test_counts:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Test Data Statistics")

                perf_metrics = pd.DataFrame({
                    'Metric': ['True Positives', 'True Negatives', 'False Positives', 'False Negatives',
                               'Total Samples', 'Correct Predictions', 'Error Rate'],
                    'Value': [
                        test_counts.get('true_positives', 0),
                        test_counts.get('true_negatives', 0),
                        test_counts.get('false_positives', 0),
                        test_counts.get('false_negatives', 0),
                        test_counts.get('total', 0),
                        test_counts.get('correct', 0),
                        f"{1 - metrics_data.get('test_metrics', {}).get('metrics', {}).get('accuracy', 0):.3f}"
                    ]
                })
                st.table(perf_metrics)

            with col2:
                if train_counts:
                    st.subheader("Train Data Statistics")
                    train_perf = pd.DataFrame({
                        'Metric': ['True Positives', 'True Negatives', 'False Positives', 'False Negatives',
                                   'Total Samples', 'Correct Predictions', 'Error Rate'],
                        'Value': [
                            train_counts.get('true_positives', 0),
                            train_counts.get('true_negatives', 0),
                            train_counts.get('false_positives', 0),
                            train_counts.get('false_negatives', 0),
                            train_counts.get('total', 0),
                            train_counts.get('correct', 0),
                            f"{1 - metrics_data.get('train_metrics', {}).get('metrics', {}).get('accuracy', 0):.3f}"
                        ]
                    })
                    st.table(train_perf)

        if test_info:
            st.subheader("Class Distribution")
            dist_col1, dist_col2 = st.columns(2)

            with dist_col1:
                class_dist = test_info.get('class_distribution', {})
                dist_df = pd.DataFrame({
                    'Class': ['Negative', 'Positive'],
                    'Count': [class_dist.get('negative', 0), class_dist.get('positive', 0)]
                })

                fig_dist = px.pie(
                    dist_df,
                    values='Count',
                    names='Class',
                    title='Test Set Class Distribution',
                    color_discrete_sequence=['lightblue', 'orange']
                )
                st.plotly_chart(fig_dist, use_container_width=True)

    def render_raw_data(self, metrics_data: dict, history: list):
        with st.expander("View Raw Data"):
            tab1, tab2 = st.tabs(["Latest Metrics", "History"])

            with tab1:
                if metrics_data:
                    st.json(metrics_data)
                else:
                    st.info("No data yet")

            with tab2:
                if history:
                    st.json(history[-10:])
                else:
                    st.info("No history yet")

    def run(self):
        if ('listener' in st.session_state and st.session_state['listener'] is not None):
            print("Listener history:", st.session_state['listener'].get_metrics_history())
        self.init_listener()

        max_points, auto_refresh, refresh_interval = self.render_sidebar()

        st.title("📈 ML Classification Performance Dashboard")

        latest_metrics = self.get_latest_metrics()
        history = self.get_metrics_history()

        if latest_metrics:
            self.render_metrics_cards(latest_metrics)

            st.markdown("---")

            self.render_confusion_matrix(latest_metrics)

            st.markdown("---")

            self.render_metrics_comparison(history, max_points)

            st.markdown("---")

            self.render_classification_stats(latest_metrics)

            st.markdown("---")

            st.markdown("---")

            self.render_raw_data(latest_metrics, history)

        else:
            st.info("⏳ Waiting for classification metrics data from Kafka...")

            with st.spinner("Listening for messages..."):
                placeholder = st.empty()
                placeholder.info(f"Messages received: {len(history)}")

        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()