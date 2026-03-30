# StudyAI Production Docker Image
FROM python:3.11-slim as builder

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml requirements.txt ./
COPY src/ ./src/
COPY config/ ./config/
COPY styles/ ./styles/
COPY dataset.example.json ./

# Install Python dependencies
RUN pip install --no-cache-dir -e .

# Runtime stage
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Create non-root user
RUN useradd -m -u 1000 studyai

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application files from builder
COPY --from=builder /app /app

# Create necessary directories with proper ownership
RUN mkdir -p output logs cache temp && chown -R studyai:studyai /app

# Switch to non-root user
USER studyai

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV STUDYAI__LOGGING__LEVEL=INFO

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD studyai validate-config || exit 1

# Default command
CMD ["studyai", "--help"]