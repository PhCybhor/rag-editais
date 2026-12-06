FROM ollama/ollama:latest

COPY docker/bonsai-entrypoint.sh /bonsai-entrypoint.sh
RUN sed -i 's/\r$//' /bonsai-entrypoint.sh && chmod +x /bonsai-entrypoint.sh

ENTRYPOINT ["/bin/sh", "/bonsai-entrypoint.sh"]
EXPOSE 11434
