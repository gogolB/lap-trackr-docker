FROM python:3.12-slim-bookworm

WORKDIR /opt/dispatcher

COPY requirements.txt .
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir -r requirements.txt

COPY app/ app/

ENV PYTHONUNBUFFERED=1

CMD ["python3", "-m", "app.worker"]
