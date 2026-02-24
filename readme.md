## Локальный запуск
- Для успешной работы следующих шагов нужно находиться **в корневой папке проекта**
0. Загрузить необходимые зависимости: `pip install -r requirements.txt`
1. Запустить kafka кластер через `docker-compose-local.yml`
2. Запустить backend (отправка данных/препроцессинг/обучение/отправка метрик) через `PYTHONPATH=$(pwd) python /src/main.py`
3. Запустить дашборд на localhost:8501 с помощью следующей команды из корня проекта: `PYTHONPATH=$(pwd) streamlit run src/ui/run_dashboard.py`

## Запуск в контейнере
Для запуска приложения через контейнер запустите `docker-compose-container.yml`