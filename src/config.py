import  os

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#data root
data_dir = os.path.join(base_dir,"data")
#data path raw
data_raw = os.path.join(data_dir,"raw")
path_raw_data = os.path.join(data_raw,"archive")
#data path preprocessed
data_preprocessed = os.path.join(data_dir,"preprocessed")

splits = ["train","val"]
ratio = 0.8
batch_size = 4
image_size = 512
learning_rate = 1e-3
momentum = 0.9
num_epoch = 100
classes = ["background","tumor"]

tensorboard = os.path.join(base_dir,"tensorboard")
model = os.path.join(base_dir,"trained_models")

path_best_model = os.path.join(model,"best_cnn.pt")

dir_uploads = os.path.join(base_dir,"uploads")
dir_results = os.path.join(base_dir,"results")