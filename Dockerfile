# Use Rocker's tidyverse image as a solid base
FROM rocker/tidyverse:4.4.1

# Security Metadata
LABEL maintainer="prajwal-jogi"
LABEL version="2.0.0"
LABEL description="R Telecom Churn Statistical Modeling - Hardened Data Science Container"
LABEL security.hardened="true"

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-venv \
    libpython3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install required R packages for modeling and ensemble
RUN R -e "install.packages(c('caret', 'randomForest', 'glmnet', 'class', 'rpart', 'rpart.plot', 'e1071', 'gbm', 'xgboost', 'nnet', 'pROC', 'keras', 'tensorflow', 'keras3', 'gridExtra'), repos='http://cran.rstudio.com/')"

WORKDIR /app

# Create unprivileged system user for sandboxed R execution
RUN useradd -m -u 1000 ruser && chown -R ruser:ruser /app

# Copy the source code and artifacts with non-root ownership
COPY --chown=ruser:ruser . /app

# Switch to non-root user
USER ruser

# Container runtime healthcheck verifying R runtime
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD Rscript -e "quit(status=0)" || exit 1

# Default command to run the meta model ensemble
CMD ["Rscript", "src/meta_model_ensemble.R"]