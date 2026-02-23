import threading
import time
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.listeners.MLMetricsListener import MLMetricsListener


class MLMetricsDashboard:
    """
    Дашборд для отображения метрик модели машинного обучения
    """

    def __init__(self):
        self.setup_page_config()
        self.initialize_session_state()

    def setup_page_config(self):
        """
        Настройка конфигурации страницы
        """
        st.set_page_config(
            page_title="ML Model Metrics Dashboard",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )

    def initialize_session_state(self):
        """
        Инициализация состояния сессии Streamlit
        """
        # Инициализируем слушателя только один раз в сессии
        if 'listener_initialized' not in st.session_state:
            st.session_state['listener_initialized'] = False
            st.session_state['listener'] = None
            st.session_state['last_update'] = time.time()

    def init_listener(self):
        """
        Инициализация слушателя Kafka (только один раз)
        """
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
        """
        Очистить историю метрик
        """
        if st.session_state['listener']:
            st.session_state['listener'].clear_history()

    def render_sidebar(self):
        """
        Отрисовка боковой панели
        """
        with st.sidebar:
            st.title("📊 ML Metrics Dashboard")
            st.markdown("---")

            # Статус подключения
            st.subheader("Connection Status")

            # Проверяем статус слушателя
            if st.session_state.listener_initialized:
                history = self.get_metrics_history()
                st.success("✅ Connected to Kafka")

                # Отображаем статистику
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Messages", len(history))
                with col2:
                    if history:
                        time_since_last = time.time() - st.session_state.last_update
                        st.metric("Last update", f"{time_since_last:.1f}s ago")
            else:
                st.warning("⏳ Initializing connection...")

            st.markdown("---")

            # Настройки отображения
            st.subheader("Display Settings")

            # Количество отображаемых точек на графиках
            max_points = st.slider(
                "Max points on charts",
                min_value=10,
                max_value=100,
                value=50,
                step=10
            )

            # Интервал автообновления
            refresh_interval = st.slider(
                "Refresh interval (seconds)",
                min_value=1,
                max_value=30,
                value=5,
                step=1
            )

            # Автообновление
            auto_refresh = st.checkbox("Auto refresh", value=True)

            st.markdown("---")

            # Кнопки управления
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 Refresh Now"):
                    st.rerun()

            with col2:
                if st.button("🗑️ Clear History"):
                    self.clear_history()
                    st.rerun()

            st.markdown("---")

            # Информация о модели
            st.subheader("Model Info")
            latest = self.get_latest_metrics()
            if latest and 'timestamp' in latest:
                st.write(f"Last training: {latest['timestamp']}")
            else:
                st.write("No data yet")

            return max_points, auto_refresh, refresh_interval

    def render_metrics_cards(self, metrics_data: dict):
        """
        Отрисовка карточек с основными метриками
        """
        if not metrics_data:
            st.info("Waiting for metrics data...")
            return

        train_metrics = metrics_data.get('train_metrics', {}).get('metrics', {})
        test_metrics = metrics_data.get('test_metrics', {}).get('metrics', {})

        # Создаем колонки для метрик
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            r2_test = test_metrics.get('r2', 0)
            r2_train = train_metrics.get('r2', 0)
            st.metric(
                "R² Score (Test)",
                f"{r2_test:.3f}",
                delta=f"{r2_test - r2_train:.3f}",
                delta_color="inverse"
            )

        with col2:
            rmse_test = test_metrics.get('rmse', 0)
            rmse_train = train_metrics.get('rmse', 0)
            st.metric(
                "RMSE (Test)",
                f"{rmse_test:.1f}",
                delta=f"{rmse_test - rmse_train:.1f}",
                delta_color="inverse"
            )

        with col3:
            mae_test = test_metrics.get('mae', 0)
            mae_train = train_metrics.get('mae', 0)
            st.metric(
                "MAE (Test)",
                f"{mae_test:.1f}",
                delta=f"{mae_test - mae_train:.1f}",
                delta_color="inverse"
            )

        with col4:
            mape_test = test_metrics.get('mape_percent', 0)
            mape_train = train_metrics.get('mape_percent', 0)
            st.metric(
                "MAPE (Test)",
                f"{mape_test:.1f}%",
                delta=f"{mape_test - mape_train:.1f}%",
                delta_color="inverse"
            )

    def render_metrics_comparison(self, history: list, max_points: int):
        """
        Отрисовка графиков сравнения метрик
        """
        if not history or len(history) < 2:
            st.info("Need at least 2 data points for comparison charts")
            return

        # Ограничиваем количество точек для отображения
        display_history = history[-max_points:] if len(history) > max_points else history

        # Создаем DataFrame из истории
        df_list = []
        for i, msg in enumerate(display_history):
            if 'train_metrics' in msg and 'test_metrics' in msg:
                row = {
                    'index': i,
                    'timestamp': msg.get('timestamp', f'Training {i + 1}'),
                    'train_r2': msg['train_metrics']['metrics']['r2'],
                    'test_r2': msg['test_metrics']['metrics']['r2'],
                    'train_rmse': msg['train_metrics']['metrics']['rmse'],
                    'test_rmse': msg['test_metrics']['metrics']['rmse'],
                    'train_mae': msg['train_metrics']['metrics']['mae'],
                    'test_mae': msg['test_metrics']['metrics']['mae'],
                }
                df_list.append(row)

        if not df_list:
            return

        df = pd.DataFrame(df_list)

        # Создаем два графика
        col1, col2 = st.columns(2)

        with col1:
            # График R²
            fig_r2 = go.Figure()
            fig_r2.add_trace(go.Scatter(
                x=df['index'],
                y=df['train_r2'],
                mode='lines+markers',
                name='Train R²',
                line=dict(color='blue')
            ))
            fig_r2.add_trace(go.Scatter(
                x=df['index'],
                y=df['test_r2'],
                mode='lines+markers',
                name='Test R²',
                line=dict(color='red')
            ))
            fig_r2.update_layout(
                title='R² Score Over Time',
                xaxis_title='Training Iteration',
                yaxis_title='R² Score',
                hovermode='x unified'
            )
            st.plotly_chart(fig_r2, width='content')

        with col2:
            # График RMSE
            fig_rmse = go.Figure()
            fig_rmse.add_trace(go.Scatter(
                x=df['index'],
                y=df['train_rmse'],
                mode='lines+markers',
                name='Train RMSE',
                line=dict(color='blue')
            ))
            fig_rmse.add_trace(go.Scatter(
                x=df['index'],
                y=df['test_rmse'],
                mode='lines+markers',
                name='Test RMSE',
                line=dict(color='red')
            ))
            fig_rmse.update_layout(
                title='RMSE Over Time',
                xaxis_title='Training Iteration',
                yaxis_title='RMSE',
                hovermode='x unified'
            )
            st.plotly_chart(fig_rmse, width='content')

    def render_error_distribution(self, metrics_data: dict):
        """
        Отрисовка распределения ошибок
        """
        if not metrics_data:
            return

        test_metrics = metrics_data.get('test_metrics', {})
        error_quantiles = test_metrics.get('error_quantiles', {})
        data_info = test_metrics.get('data_info', {})

        if error_quantiles and data_info:
            col1, col2 = st.columns(2)

            with col1:
                # Боксплот ошибок
                quantiles = ['q10', 'q25', 'q50', 'q75', 'q90', 'q95', 'q99']
                values = [error_quantiles.get(q, 0) for q in quantiles]

                fig_box = go.Figure()
                fig_box.add_trace(go.Box(
                    y=values,
                    name='Error Distribution',
                    boxmean='sd'
                ))
                fig_box.update_layout(
                    title='Error Quantiles Distribution',
                    yaxis_title='Absolute Error'
                )
                st.plotly_chart(fig_box, width='content')

            with col2:
                # Информация о данных
                st.subheader("Test Data Information")
                metrics_df = pd.DataFrame({
                    'Metric': ['Sample Size', 'Mean', 'Std', 'Min', 'Max'],
                    'Value': [
                        data_info.get('n_samples', 0),
                        f"{data_info.get('y_mean', 0):.2f}",
                        f"{data_info.get('y_std', 0):.2f}",
                        f"{data_info.get('y_min', 0):.2f}",
                        f"{data_info.get('y_max', 0):.2f}"
                    ]
                })
                st.table(metrics_df)

    def render_feature_importance(self, metrics_data: dict):
        """
        Отрисовка важности признаков
        """
        if not metrics_data:
            return

        feature_names = metrics_data.get('feature_names', [])
        coef = metrics_data.get('coef', [])

        if feature_names and coef is not None and len(feature_names) == len(coef):
            # Создаем DataFrame с важностью признаков
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': np.abs(coef)
            }).sort_values('importance', ascending=True)

            # Горизонтальная барплот
            fig = px.bar(
                feature_importance,
                x='importance',
                y='feature',
                orientation='h',
                title='Feature Importance (Absolute Coefficients)',
                labels={'importance': 'Absolute Coefficient', 'feature': 'Feature'}
            )
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, width='content')

    def render_raw_data(self, metrics_data: dict, history: list):
        """
        Отрисовка сырых данных
        """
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
        """
        Запуск дашборда
        """
        # Инициализация слушателя (только один раз)
        if ('listener' in st.session_state and st.session_state['listener'] is not None):
            print("Listener history:", st.session_state['listener'].get_metrics_history())
        self.init_listener()

        # Отрисовка боковой панели
        max_points, auto_refresh, refresh_interval = self.render_sidebar()

        # Основной контент
        st.title("📈 ML Model Performance Dashboard")

        # Получаем данные из состояния сессии
        latest_metrics = self.get_latest_metrics()
        history = self.get_metrics_history()

        # Отрисовка компонентов дашборда
        if latest_metrics:
            # Карточки с метриками
            self.render_metrics_cards(latest_metrics)

            st.markdown("---")

            # Графики сравнения
            self.render_metrics_comparison(history, max_points)

            st.markdown("---")

            # Распределение ошибок и важность признаков
            col1, col2 = st.columns([1, 1])

            with col1:
                self.render_error_distribution(latest_metrics)

            with col2:
                self.render_feature_importance(latest_metrics)

            st.markdown("---")

            # Сырые данные
            self.render_raw_data(latest_metrics, history)

        else:
            st.info("⏳ Waiting for metrics data from Kafka...")

            # Показываем анимацию ожидания
            with st.spinner("Listening for messages..."):
                # Пустой контейнер для будущих данных
                placeholder = st.empty()
                placeholder.info(f"Messages received: {len(history)}")

        # Автообновление
        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()


# Точка входа
if __name__ == "__main__":
    dashboard = MLMetricsDashboard()
    dashboard.run()