setup:
	poetry install && \
	poetry lock

load-data:
	poetry run python3 src/data/data_loader.py