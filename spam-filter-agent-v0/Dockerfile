FROM python:3.12-slim

WORKDIR /app
COPY spam_filter_agent.py /app/spam_filter_agent.py
RUN useradd --create-home --uid 10001 agent
USER agent
ENTRYPOINT ["python", "/app/spam_filter_agent.py"]
CMD ["--env-file", "/run/config/.env"]
