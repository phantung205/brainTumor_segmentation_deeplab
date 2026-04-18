FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /BrainTumor

COPY Requirements.txt ./Requirements.txt

RUN pip install -r Requirements.txt


COPY src ./src

CMD ["python","-m","src.train"]