SHELL := /usr/bin/env bash
MODEL ?= llama3.1:8b

.PHONY: check pull-image up pull run test ps logs down

check:
	./scripts/check-host.sh

pull-image:
	docker compose pull ollama

up: check pull-image
	docker compose up -d ollama

pull:
	docker compose exec ollama ollama pull $(MODEL)

run: up pull
	./scripts/smoke-test.sh $(MODEL)

test:
	./scripts/smoke-test.sh $(MODEL)

ps:
	docker compose ps
	docker compose exec ollama ollama ps

logs:
	docker compose logs -f ollama

down:
	docker compose down
