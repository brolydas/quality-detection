FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN python -m pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir . \
    && python scripts/bootstrap.py
EXPOSE 8000
CMD ["python", "-m", "fiber_quality.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
