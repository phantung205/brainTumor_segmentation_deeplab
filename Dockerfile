FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /BrainTumor


RUN pip install scikit-learn tensorboard
RUN pip install numpy pillow tqdm torchmetrics
RUN pip install flask

COPY src ./src
COPY deploys ./deploys
COPY services ./services
COPY routes ./routes
COPY templates ./templates
COPY app.py ./app.py
COPY static/css ./static/css

EXPOSE 5000

CMD ["python", "app.py"]