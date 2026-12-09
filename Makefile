.PHONY: up down test eval lint

up:
	docker compose up -d --build

down:
	docker compose down -v

test:
	pytest

eval:
	python3 scripts/run_eval.py

lint:
	ruff check app tests scripts
