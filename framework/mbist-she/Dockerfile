# Container for batch use in a design flow: docker build -t mbist-she . && docker run --rm -v $PWD:/w mbist-she estimate /w/design.json --json
FROM python:3.11-slim
WORKDIR /opt/mbist-she
COPY . .
RUN pip install --no-cache-dir . && mbist-she --version
ENTRYPOINT ["mbist-she"]
