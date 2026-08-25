from flask import Blueprint,request,render_template,send_from_directory
from services import load_model_service,validation_service,inference_service,save_file_service
from src import config

#load model
model,device = load_model_service.load_model_service(config.path_best_model)

#upload result
dir_uploads = config.dir_uploads
dir_results = config.dir_results


bp_predict = Blueprint("predict_image",__name__)

@bp_predict.route("/")
def home():
    return render_template("index.html",output_name=None,error=None)


@bp_predict.route("/predict",methods=["POST"])
def predict():
    try:
        # nhập ảnh bên form trả về
        image = request.files["image"]

        # validation
        validation_service.validate_image(image)

        # save image upload
        input_path,timestamp,name = save_file_service.save_image_upload(image)

        # predict
        image_result  = inference_service.predict_image(input_path,model,device)

        # save image result
        output_name = save_file_service.save_image_result(image_result,timestamp,name)

        return render_template("index.html",output_name=output_name,error=None)

    except Exception as e:
        return render_template("index.html",output_name=None,error=str(e))


@bp_predict.route("/result/<path:filename>")
def result_image(filename):
    return send_from_directory(dir_results,filename)



