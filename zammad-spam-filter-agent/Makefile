SHELL := /usr/bin/env bash

.PHONY: test up down logs build once dry-run

test:
	python3 -m unittest discover -s tests -v

build:
	docker compose build

up:
	docker compose up -d --build

once:
	python3 zammad_spam_filter_agent.py --once

dry-run:
	python3 zammad_spam_filter_agent.py --once --dry-run

logs:
	docker compose logs -f agent

down:
	docker compose down
