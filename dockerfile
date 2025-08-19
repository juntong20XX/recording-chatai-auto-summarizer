FROM python:3.13-alpine

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Add a new user
# RUN adduser -D -u 1001 appuser \
#     && mkdir -p /home/appuser \
#     && chown -R appuser:appuser /home/appuser

# Set working directory
RUN mkdir -p /var/app && chmod 777 /var/app
WORKDIR /var/app

# Copy file
COPY nextcloud-asr.py .

CMD ["python", "nextcloud-asr.py", "-c", "/var/app/config/config.toml"]
