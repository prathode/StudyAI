# StudyAI

> Production-grade multi-agent system for exam preparation using LLMs

StudyAI transforms lecture transcripts and slides into comprehensive, exam-focused study notes using multiple LLM providers with intelligent routing, rate limiting, and cost optimization.

## Features

- **Multi-Provider Support**: OpenAI, Google Gemini, Anthropic Claude, DeepSeek, Qwen, OpenRouter
- **Intelligent Model Routing**: Automatically selects the best model for each task (heavy vs light)
- **Rate Limiting & Circuit Breakers**: Handles API limits gracefully with automatic fallback
- **Smart Caching**: Reduces costs by caching identical requests
- **Modular Agents**: Extraction, explanation, exam generation, importance ranking, pattern analysis
- **Cost Tracking**: Monitor token usage and costs per run
- **Resilient Processing**: Checkpoint/resume, error recovery, parallel processing
- **Multiple Output Formats**: Markdown, PDF, JSON with professional styling
- **Production Ready**: Comprehensive logging, monitoring, testing, and CLI interface

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/studyai.git
cd studyai

# Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Unix/MacOS:
source venv/bin/activate

# Install dependencies
pip install -e .[dev]

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

### Configuration

1. Copy `config/default.yaml` to `config/local.yaml` (optional for overrides)
2. Set environment variables in `.env`:
   ```env
   OPENAI_API_KEY=your_key_here
   GOOGLE_API_KEY=your_key_here
   ANTHROPIC_API_KEY=your_key_here
   # Add others as needed
   ```

### Prepare Your Dataset

Create a `dataset.json` file with the following structure:

```json
[
  {
    "title": "Introduction to Machine Learning",
    "lecture_num": 1,
    "slides_path": "path/to/slides1.pdf",
    "transcript": "Full transcript text here..."
  },
  {
    "title": "Neural Networks",
    "lecture_num": 2,
    "slides_paths": ["slides2a.pdf", "slides2b.pdf"],
    "transcript_text": "Full transcript text here..."
  }
]
```

### Run Processing

```bash
# Process all lectures
studyai process --input dataset.json --output ./notes

# Process with specific configuration
studyai process --input dataset.json --config config/local.yaml --parallel 2

# Generate PDFs from existing notes
studyai pdf --input ./notes --output ./pdfs

# Show processing metrics
studyai metrics

# Test provider connectivity
studyai test-providers
```

## Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                     CLI Interface                          │
├─────────────────────────────────────────────────────────────┤
│                 Orchestrator / Pipeline                    │
├──────────┬──────────┬──────────┬──────────┬───────────────┤
│  Agent 1 │  Agent 2 │  Agent 3 │  Agent 4 │   Agent N     │
├──────────┴──────────┴──────────┴──────────┴───────────────┤
│           LLM Router & Model Bank (Multi-Provider)        │
├──────────┬──────────┬──────────┬──────────┬───────────────┤
│ Provider │ Provider │ Provider │ Provider │    Cache      │
│  OpenAI  │  Google  │OpenRouter│ DeepSeek │   (Redis)     │
├──────────┴──────────┴──────────┴──────────┴───────────────┤
│         Rate Limiter & Circuit Breaker                    │
├─────────────────────────────────────────────────────────────┤
│              Monitoring & Logging                         │
└─────────────────────────────────────────────────────────────┘
```

### Agent Pipeline

1. **Extraction Agent**: Extracts key concepts from slides and transcript
2. **Explanation Agent**: Explains concepts clearly for exam prep
3. **Exam Generation Agent**: Creates practice questions
4. **Importance Ranking Agent**: Ranks topics by exam priority
5. **Pattern Analysis Agent**: Identifies recurring exam patterns
6. **Final Aggregation Agent**: Combines all lectures into final notes

### Model Routing Strategy

- **Heavy Models** (GPT-4o, Claude, Gemini Pro): Extraction, Final Aggregation, Pattern Analysis
- **Light Models** (GPT-4o-mini, Gemini Flash): Explanation, Exam Generation, Importance Ranking

Automatic fallback to alternative providers if rate limits are hit or provider is unavailable.

## Configuration

StudyAI uses a layered configuration system:

1. `config/default.yaml` - Default settings (committed to repo)
2. `config/local.yaml` - Local overrides (gitignored, optional)
3. Environment variables - Highest priority
4. CLI arguments - Override everything

### Key Configuration Options

```yaml
providers:
  openai:
    enabled: true
    models:
      - name: "gpt-4o"
        type: "heavy"
        tasks: ["extraction", "final_aggregation"]
  google:
    enabled: true
    models:
      - name: "gemini-2.5-pro-preview-03-25"
        type: "heavy"
        tasks: ["extraction", "final_aggregation"]

routing:
  strategy: "smart"  # "smart", "cost_optimized", "speed_optimized"
  fallback_enabled: true
  max_retries: 3

processing:
  lecture_parallelism: 2
  timeout: 300
  cache_ttl: 3600

logging:
  level: "INFO"
  format: "json"
```

See `config/default.yaml` for all available options.

## Cost Optimization

StudyAI includes several cost-saving features:

1. **Smart Routing**: Uses expensive heavy models only where necessary
2. **Response Caching**: Identical requests are cached (configurable TTL)
3. **Token Optimization**: Efficient prompt engineering
4. **Provider Selection**: Choose cost-effective models based on strategy
5. **Cost Tracking**: Detailed metrics per run

Example cost comparison for 10 lectures:

| Strategy | Estimated Cost |
|----------|---------------|
| All GPT-4o | ~$15-20 |
| Smart Routing (heavy+light) | ~$3-5 |
| Cost Optimized | ~$1-2 |

## Development

### Setup Development Environment

```bash
# Install dev dependencies
pip install -e .[dev,docs]

# Pre-commit hooks
pre-commit install

# Run tests
pytest

# Run with coverage
pytest --cov=studyai --cov-report=html

# Lint
ruff src/
black --check src/
mypy src/
```

### Project Structure

```
studyai/
├── src/studyai/
│   ├── __init__.py
│   ├── config/          # Configuration management
│   ├── llm/             # LLM provider abstraction
│   │   ├── provider.py
│   │   ├── router.py
│   │   ├── rate_limiter.py
│   │   ├── cache.py
│   │   └── providers/   # Provider implementations
│   ├── agents/          # Agent implementations
│   ├── pipeline/        # Orchestration
│   ├── data/            # Data loading/validation
│   ├── output/          # Markdown/PDF generation
│   ├── utils/           # Logging, retry, helpers
│   └── cli.py           # CLI entry point
├── config/              # Configuration files
├── tests/               # Test suite
├── docs/                # Documentation
├── scripts/             # Utility scripts
├── pyproject.toml       # Project metadata
├── requirements.txt     # Dependencies
└── README.md
```

## Docker Deployment

```bash
# Build image
docker build -t studyai:latest .

# Run with docker-compose (includes Redis)
docker-compose up -d

# Execute inside container
docker-compose exec studyai studyai process --input /data/dataset.json
```

## Monitoring & Observability

StudyAI provides comprehensive metrics:

- Token usage per provider/model
- Cost breakdown
- Request latency
- Success/failure rates
- Cache hit rates
- Rate limit status

Metrics are logged in JSON format and can be exported to monitoring systems.

## Troubleshooting

### Rate Limits

If you hit rate limits:
1. Reduce `processing.lecture_parallelism` in config
2. Enable more providers for distribution
3. Use lighter models where possible
4. Check `logs/studyai.log` for detailed metrics

### Provider Issues

Test connectivity:
```bash
studyai test-providers
```

This checks all configured providers and shows available models.

### Cache Issues

Clear cache:
```bash
studyai clear-cache
```

Or disable caching in config for debugging.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

See `DEVELOPMENT.md` for detailed development guidelines.

## License

MIT License - see LICENSE file for details.

## Acknowledgments

Inspired by the need for efficient exam preparation tools. Built with modern Python and best practices.
