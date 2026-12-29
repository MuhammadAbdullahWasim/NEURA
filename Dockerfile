# CPU image of the NEURA web app, both models. Works locally and as a Hugging Face Docker Space.
#
#   docker build -t neura .
#   docker run -p 7860:7860 -e NEURA_ADMIN_PASSWORD=change-me neura
#
# On a laptop CPU the 3D U-Net takes about 2 minutes per scan and nnU-Net about
# 1 minute (its 8 large tiles beat the 3D U-Net's 196 small ones). A free
# Hugging Face Space has fewer cores, so expect a few minutes each.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NEURA_HOST=0.0.0.0 \
    NEURA_PORT=7860 \
    NEURA_MODELS=baseline,nnunet \
    NEURA_THEME=studio

RUN useradd -m -u 1000 neura
WORKDIR /home/neura/app

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir nibabel==5.1.0 SimpleITK==2.3.1 numpy==1.26.4 scipy==1.11.4 \
      scikit-image==0.22.0 pandas==2.1.4 matplotlib==3.8.2 flask==3.0.0 \
      flask-sqlalchemy==3.1.1 werkzeug==3.0.1 sqlalchemy==2.0.23 \
 && pip install --no-cache-dir nnunetv2==2.5.2

COPY --chown=neura:neura . .

# Weights come from the GitHub release; demo cases are optional (see README)
ARG NEURA_WEIGHTS_URL=
RUN if [ -n "$NEURA_WEIGHTS_URL" ]; then NEURA_WEIGHTS_URL="$NEURA_WEIGHTS_URL" python scripts/download_weights.py; \
    else python scripts/download_weights.py || echo "Weights not downloaded; mount them at /home/neura/app/checkpoints"; fi \
 && chown -R neura:neura /home/neura/app

USER neura
EXPOSE 7860
CMD ["python", "run.py", "--no-browser"]
