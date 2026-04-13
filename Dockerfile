# ----------------------------
# 1. Base Image
# ----------------------------
FROM python:3.10-slim

# ----------------------------
# 2. Set Working Directory
# ----------------------------
WORKDIR /app

# ----------------------------
# 3. Copy Files
# ----------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# ----------------------------
# 4. Default Command
# ----------------------------
CMD ["python", "train.py"]
