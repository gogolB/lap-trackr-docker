FROM python:3.12-slim-bookworm

# libhidapi-libusb0 backs the `streamdeck` package's HID transport (via
# libusb, so only /dev/bus/usb access is needed -- no hidraw nodes);
# fonts-dejavu-core provides the bold face the key renderer uses.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libhidapi-libusb0 \
        libusb-1.0-0 \
        fonts-dejavu-core && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/streamdeck

COPY requirements.txt .
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir -r requirements.txt

COPY app/ app/

ENV PYTHONUNBUFFERED=1

CMD ["python3", "-m", "app.main"]
